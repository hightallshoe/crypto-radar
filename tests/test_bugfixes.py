"""Regression tests for the 6 bugfixes in plotter, collector, analyzer, db, and run_radar."""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analyzer
import batch_analyze
import plotter
from collector import Collector, SymbolState
from db import MarketDB
from run_radar import update_tracking


class TestPlotterDepthLadder(unittest.TestCase):
    def test_bid_cumulative_depth_increases_away_from_best_bid(self):
        # bids are best-first (descending price)
        bids = [[100.0, 10.0], [99.5, 20.0], [99.0, 30.0]]
        asks = [[100.5, 5.0], [101.0, 15.0], [101.5, 25.0]]
        bp, bv = plotter._depth_ladder(bids, n_depth=20, reverse=True)
        ap, av = plotter._depth_ladder(asks, n_depth=20, reverse=False)

        # prices ascending left-to-right; bid-1 (100.0) has smallest cum size (10),
        # bid-2 (99.5) has 10+20=30, bid-3 (99.0) has largest cum size (60).
        self.assertEqual(bp, [99.0, 99.5, 100.0])
        self.assertEqual(bv.tolist(), [60.0, 30.0, 10.0])
        self.assertEqual(ap, [100.5, 101.0, 101.5])
        self.assertEqual(av.tolist(), [5.0, 20.0, 45.0])

    def test_plot_diagnostic_handles_empty_klines_and_renders(self):
        out = "/tmp/test_plotter_bugfix.png"
        if os.path.exists(out):
            os.unlink(out)
        bids = [[100.0 - i * 0.5, 5.0 + i] for i in range(20)]
        asks = [[100.5 + i * 0.5, 4.0 + i] for i in range(20)]
        path = plotter.plot_diagnostic("BTCUSDT", [], bids, asks, out_path=out)
        self.assertTrue(os.path.exists(path))
        self.assertGreater(os.path.getsize(path), 5_000)


class TestCollectorWarmupAndOrder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.db = MarketDB(self.tmp.name)

    def tearDown(self):
        self.db.close()
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(self.tmp.name + suffix)
            except OSError:
                pass

    def test_db_warmup_loads_recent_klines(self):
        now_ms = int(time.time() // 60 * 60 * 1000)
        for i in range(70):
            ts = now_ms - (70 - i) * 60_000
            self.db.save_kline("BTCUSDT", {
                "ts": ts, "open": 100.0 + i, "high": 101.0 + i,
                "low": 99.0 + i, "close": 100.5 + i, "volume": 10.0,
            })

        async def _check():
            return Collector({"symbols": ["BTCUSDT"], "collector": {"kline_window": 120}}, db=self.db)

        coll = asyncio.run(_check())
        ks = list(coll.states["BTCUSDT"].klines)
        self.assertEqual(len(ks), 70)
        self.assertTrue(all(ks[i]["ts"] < ks[i + 1]["ts"] for i in range(len(ks) - 1)))

    def test_out_of_order_ingest_keeps_sorted(self):
        st = SymbolState("BTCUSDT", kline_window=5)
        st.ingest_kline({"ts": 3000, "open": 1, "high": 1, "low": 1, "close": 3, "volume": 1})
        st.ingest_kline({"ts": 1000, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1})
        st.ingest_kline({"ts": 2000, "open": 1, "high": 1, "low": 1, "close": 2, "volume": 1})
        self.assertEqual([k["ts"] for k in st.klines], [1000, 2000, 3000])


class TestAnalyzerFixes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.db = MarketDB(self.tmp.name)

    def tearDown(self):
        self.db.close()
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(self.tmp.name + suffix)
            except OSError:
                pass

    def test_extract_json_ignores_noise_braces_and_trailing_braces(self):
        raw = 'Thinking {note} first. {"direction": "LONG", "meta": {"a": 1}, "confidence": 8} trailing {x}'
        obj = analyzer.extract_json(raw)
        self.assertEqual(obj["direction"], "LONG")
        self.assertEqual(obj["confidence"], 8)
        self.assertEqual(obj["meta"], {"a": 1})

    def test_parse_confidence_variants(self):
        self.assertEqual(analyzer._parse_confidence("8"), 8)
        self.assertEqual(analyzer._parse_confidence("8/10"), 8)
        self.assertEqual(analyzer._parse_confidence(7.6), 8)
        self.assertIsNone(analyzer._parse_confidence(True))

    def test_push_failure_and_timeout_keep_ai_json_and_notified_zero(self):
        sid = self.db.insert_signal("BTCUSDT", int(time.time()), ["obi"], {"obi": 0.8}, price_at_signal=50000.0)
        cfg = {
            "analyzer": {"dry_run": False, "model": "local/qwen", "run_budget_seconds": 30},
            "telegram": {"min_confidence": 7, "target": "telegram"},
        }
        feat = {"symbol": "BTCUSDT", "ts": int(time.time()), "trigger_types": ["obi"], "features": {"obi": 0.8}}
        verdict_raw = json.dumps({
            "direction": "long",
            "confidence": "8",
            "trigger_summary": "test",
            "entry_zone": "50000",
            "invalidation_stop": "49500",
            "trap_risk": "low",
        })

        async def fake_ask(*args, **kwargs):
            return verdict_raw, None

        def fail_run(*args, **kwargs):
            return subprocess.CompletedProcess(args[0], 1, "", "send failed")

        with patch.object(analyzer, "ask_hermes", side_effect=fake_ask), \
             patch.object(analyzer.subprocess, "run", side_effect=fail_run):
            asyncio.run(analyzer.analyze_and_dispatch(feat, None, cfg, db=self.db, signal_id=sid))

        row = self.db._conn.execute(
            "SELECT ai_json, direction, confidence, notified FROM signals WHERE id=?", (sid,)
        ).fetchone()
        self.assertIsNotNone(row[0])
        self.assertEqual(row[1], "LONG")
        self.assertEqual(row[2], 8)
        self.assertEqual(row[3], 0)

        def timeout_run(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], 60)

        with patch.object(analyzer, "ask_hermes", side_effect=fake_ask), \
             patch.object(analyzer.subprocess, "run", side_effect=timeout_run):
            asyncio.run(analyzer.analyze_and_dispatch(feat, None, cfg, db=self.db, signal_id=sid))

        row2 = self.db._conn.execute(
            "SELECT ai_json, direction, confidence, notified FROM signals WHERE id=?", (sid,)
        ).fetchone()
        self.assertIsNotNone(row2[0])
        self.assertEqual(row2[3], 0)

    def test_ask_hermes_passes_model_and_reasoning_effort(self):
        captured = []

        def fake_run(cmd, **kwargs):
            captured.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "{}", "")

        with patch.object(analyzer.subprocess, "run", side_effect=fake_run):
            raw, err = asyncio.run(
                analyzer.ask_hermes("hi", chart_path=None, model="local/muse",
                                    run_budget=180, reasoning_effort="low")
            )
            self.assertIsNone(err)
            self.assertEqual(raw, "{}")
            asyncio.run(
                analyzer.ask_hermes("hi", chart_path=None, model="local/muse",
                                    run_budget=180, reasoning_effort=None)
            )

        self.assertEqual(len(captured), 2)
        self.assertIn("-m", captured[0])
        self.assertEqual(captured[0][captured[0].index("-m") + 1], "local/muse")
        self.assertIn("--reasoning", captured[0])
        self.assertEqual(captured[0][captured[0].index("--reasoning") + 1], "low")
        self.assertNotIn("--reasoning", captured[1])

    def test_ask_direct_sends_multimodal_payload_and_respects_reasoning(self):
        captured = []

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({
                    "choices": [{"message": {"content": '{"direction": "LONG", "confidence": 7}'}}]
                }).encode("utf-8")

        class _FakeOpener:
            def open(self, req, timeout=None):
                captured.append((req, timeout))
                return _FakeResp()

        tmp_img = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp_img.write(b"\x89PNG\r\n\x1a\nfake")
        tmp_img.close()
        try:
            with patch.object(analyzer.urllib.request, "build_opener", return_value=_FakeOpener()):
                raw1, err1 = asyncio.run(
                    analyzer.ask_direct("hello", chart_path=tmp_img.name,
                                        model="local/qwen", run_budget=90,
                                        reasoning_effort="low",
                                        base_url="http://127.0.0.1:8000/v1",
                                        api_key="local")
                )
                raw2, err2 = asyncio.run(
                    analyzer.ask_direct("hello", chart_path=None,
                                        model="local/qwen", run_budget=90,
                                        reasoning_effort=None,
                                        base_url="http://127.0.0.1:8000/v1",
                                        api_key="local")
                )
        finally:
            os.unlink(tmp_img.name)

        self.assertIsNone(err1)
        self.assertIsNone(err2)
        self.assertIn("LONG", raw1)

        req1, timeout1 = captured[0]
        self.assertTrue(req1.full_url.endswith("/chat/completions"))
        self.assertEqual(req1.get_header("Authorization"), "Bearer local")
        self.assertEqual(timeout1, 90.0)
        body1 = json.loads(req1.data.decode("utf-8"))
        self.assertEqual(body1["model"], "local/qwen")
        self.assertEqual(body1["reasoning_effort"], "low")
        self.assertIsInstance(body1["messages"][0]["content"], list)
        self.assertEqual(body1["messages"][0]["content"][1]["type"], "image_url")
        self.assertTrue(
            body1["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
        )

        req2, _ = captured[1]
        body2 = json.loads(req2.data.decode("utf-8"))
        self.assertNotIn("reasoning_effort", body2)
        self.assertEqual(body2["messages"][0]["content"], "hello")

        # analyze_and_dispatch routes to ask_direct when backend == "direct"
        dispatched = []

        async def fake_direct(*args, **kwargs):
            dispatched.append(kwargs)
            return json.dumps({
                "direction": "NEUTRAL", "confidence": 4,
                "trigger_summary": "ok", "entry_zone": "n/a",
                "invalidation_stop": "n/a", "trap_risk": "low",
            }), None

        cfg = {
            "analyzer": {
                "dry_run": True,
                "backend": "direct",
                "base_url": "http://127.0.0.1:8000/v1",
                "api_key": "local",
                "model": "local/qwen",
                "run_budget_seconds": 60,
            }
        }
        feat = {"symbol": "BTCUSDT", "ts": int(time.time()), "trigger_types": ["obi"], "features": {"obi": 0.7}}
        with patch.object(analyzer, "ask_direct", side_effect=fake_direct):
            asyncio.run(analyzer.analyze_and_dispatch(feat, None, cfg))
        self.assertEqual(len(dispatched), 1)
        self.assertEqual(dispatched[0]["model"], "local/qwen")
        self.assertEqual(dispatched[0]["base_url"], "http://127.0.0.1:8000/v1")

    def test_raise_on_error_leaves_signal_null_on_backend_failure(self):
        sid = self.db.insert_signal(
            "BTCUSDT", int(time.time()), ["obi"], {"obi": 0.8}, price_at_signal=50000.0
        )
        cfg = {
            "analyzer": {
                "dry_run": True,
                "backend": "direct",
                "base_url": "http://127.0.0.1:8000/v1",
                "api_key": "local",
                "model": "local/qwen",
                "run_budget_seconds": 30,
            }
        }
        feat = {
            "symbol": "BTCUSDT",
            "ts": int(time.time()),
            "trigger_types": ["obi"],
            "features": {"obi": 0.8},
        }

        async def fail_direct(*args, **kwargs):
            return None, "direct api error: Connection refused"

        with patch.object(analyzer, "ask_direct", side_effect=fail_direct):
            with self.assertRaises(RuntimeError):
                asyncio.run(
                    analyzer.analyze_and_dispatch(
                        feat, None, cfg, db=self.db, signal_id=sid, raise_on_error=True
                    )
                )

        row = self.db._conn.execute(
            "SELECT ai_json, direction, confidence FROM signals WHERE id=?", (sid,)
        ).fetchone()
        self.assertEqual(row, (None, None, None))

    def test_batch_aborts_after_consecutive_backend_failures(self):
        now_ts = int(time.time())
        for i in range(5):
            self.db.insert_signal(
                "BTCUSDT", now_ts + i, ["obi"], {"obi": 0.8}, price_at_signal=50000.0 + i
            )

        calls = 0

        async def fail_analyze(*args, **kwargs):
            nonlocal calls
            calls += 1
            raise RuntimeError("AI backend error: Connection refused")

        args = type("Args", (), {
            "config": os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml"
            ),
            "db": self.tmp.name,
            "limit": None,
            "max_hours": None,
        })()

        with patch.object(batch_analyze, "analyze_and_dispatch", side_effect=fail_analyze):
            asyncio.run(batch_analyze.main_async(args))

        self.assertEqual(calls, 3)
        null_count = self.db._conn.execute(
            "SELECT COUNT(*) FROM signals WHERE confidence IS NULL"
        ).fetchone()[0]
        self.assertEqual(null_count, 5)

    def test_load_config_merges_local_override_and_env(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = os.path.join(tmpdir, "config.yaml")
            local_path = os.path.join(tmpdir, "config.local.yaml")
            with open(base_path, "w", encoding="utf-8") as f:
                f.write("symbols:\n  - BTCUSDT\ntelegram:\n  min_confidence: 7\n  target: telegram\nanalyzer:\n  dry_run: true\n  model: local/qwen\n")
            with open(local_path, "w", encoding="utf-8") as f:
                f.write("telegram:\n  target: telegram:123:456\nanalyzer:\n  dry_run: false\n")

            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("RADAR_TELEGRAM_TARGET", None)
                cfg = analyzer.load_config(base_path)
            self.assertEqual(cfg["telegram"]["target"], "telegram:123:456")
            self.assertEqual(cfg["telegram"]["min_confidence"], 7)
            self.assertFalse(cfg["analyzer"]["dry_run"])
            self.assertEqual(cfg["analyzer"]["model"], "local/qwen")

            with patch.dict(os.environ, {"RADAR_TELEGRAM_TARGET": "telegram:999:1"}, clear=False):
                cfg_env = analyzer.load_config(base_path)
            self.assertEqual(cfg_env["telegram"]["target"], "telegram:999:1")


class TestTrackingRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.db = MarketDB(self.tmp.name)

    def tearDown(self):
        self.db.close()
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(self.tmp.name + suffix)
            except OSError:
                pass

    def test_backfills_both_1h_and_4h_from_historical_klines_after_pause(self):
        ts = int(time.time()) - (5 * 3600)
        sid = self.db.insert_signal("BTCUSDT", ts, ["mad_z"], {"mad_z": 4.0}, price_at_signal=100.0)
        self.db.save_kline("BTCUSDT", {
            "ts": (ts + 3600) * 1000, "open": 102, "high": 103, "low": 101, "close": 105.0, "volume": 10,
        })
        self.db.save_kline("BTCUSDT", {
            "ts": (ts + 4 * 3600) * 1000, "open": 108, "high": 111, "low": 107, "close": 110.0, "volume": 10,
        })
        async def _run():
            coll = Collector({"symbols": ["BTCUSDT"]})
            await update_tracking(self.db, coll)

        asyncio.run(_run())
        row = self.db._conn.execute(
            "SELECT price_1h, change_1h, price_4h, change_4h FROM signals WHERE id=?", (sid,)
        ).fetchone()
        self.assertEqual(row[0], 105.0)
        self.assertAlmostEqual(row[1], 5.0)
        self.assertEqual(row[2], 110.0)
        self.assertAlmostEqual(row[3], 10.0)


if __name__ == "__main__":
    unittest.main()
