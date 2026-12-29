"""Unit tests for the read-only evaluation harness (evaluate.py)."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evaluate
from db import MarketDB


class TestEvaluateHarness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.db = MarketDB(self.tmp.name)
        self.t0 = 1_797_000_000

        # Create 30 hours (1800 mins) of synthetic 1m bars for BTCUSDT
        price = 100.0
        for i in range(1800):
            ts_ms = (self.t0 + i * 60) * 1000
            step = 0.02 if (i // 60) % 2 == 0 else -0.01
            o = price
            c = max(1.0, price + step)
            h = max(o, c) + 0.1
            l = min(o, c) - 0.1
            self.db.save_kline("BTCUSDT", {
                "ts": ts_ms, "open": o, "high": h, "low": l, "close": c, "volume": 10.0
            })
            price = c

        # Insert synthetic signals across H1 and H2
        for idx in range(24):
            ts = self.t0 + (idx + 2) * 3600
            obi = 0.85 if idx % 2 == 0 else -0.85
            direction = "LONG" if obi > 0 else ("SHORT" if idx % 4 == 1 else "NEUTRAL")
            conf = 7 if idx % 6 == 0 else (5 if direction != "NEUTRAL" else 4)
            trap = "medium" if direction != "NEUTRAL" else "high: divergence"
            self.db.insert_signal(
                "BTCUSDT",
                ts,
                ["obi"],
                {"obi": obi, "mad_z": 0.5 if obi > 0 else -0.5, "funding_rate": 0.0001 * (1 if obi > 0 else -1)},
                ai_json=json.dumps({"direction": direction, "confidence": conf, "trap_risk": trap}),
                direction=direction,
                confidence=conf,
                price_at_signal=100.0,
                notified=1 if conf >= 7 else 0,
            )

    def tearDown(self):
        self.db.close()
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(self.tmp.name + suffix)
            except OSError:
                pass

    def test_kline_at_and_sim_sl_tp(self):
        kline_ts = {"BTCUSDT": [1000 * 60 * i for i in range(1, 10)]}
        klines = {
            "BTCUSDT": [
                (1000 * 60 * 1, 100.0, 100.2, 99.8, 100.0, 1.0),
                (1000 * 60 * 2, 100.0, 101.2, 99.9, 101.0, 1.0),  # hits +1% TP
                (1000 * 60 * 3, 101.0, 101.5, 99.0, 99.2, 1.0),   # hits -0.5% SL later
            ]
        }
        hit = evaluate.kline_at(kline_ts, klines, "BTCUSDT", 120)
        self.assertIsNotNone(hit)
        self.assertEqual(hit[4], 101.0)
        # TP hit first on bar 2
        pnl_tp = evaluate.sim_sl_tp(kline_ts, klines, "BTCUSDT", 60, 180, 100.0, "LONG", 0.5, 1.0)
        self.assertAlmostEqual(pnl_tp, 1.0)
        # Both SL and TP hit on bar 2 (low 99.9 hits -0.05% SL, high 101.2 hits +1.0% TP) -> conservative SL
        pnl_both = evaluate.sim_sl_tp(kline_ts, klines, "BTCUSDT", 60, 180, 100.0, "LONG", 0.05, 1.0)
        self.assertAlmostEqual(pnl_both, -0.05)
        # Timeout close when neither SL nor TP hit
        pnl_timeout = evaluate.sim_sl_tp(kline_ts, klines, "BTCUSDT", 60, 180, 100.0, "LONG", 5.0, 5.0)
        self.assertAlmostEqual(pnl_timeout, -0.8)

    def test_run_evaluation_and_report(self):
        res = evaluate.run_evaluation(
            self.tmp.name, since_ts=self.t0, post_fix_ts=self.t0, fee_bps=10.0
        )
        self.assertEqual(res["overview"]["total_signals"], 24)
        self.assertEqual(res["overview"]["eval_ai_signals"], 24)
        self.assertIn("1h", res["horizons_eval"])
        self.assertIn("4h", res["horizons_eval"])
        self.assertEqual(res["agreement"]["obi_agree_pct"], 100.0)
        self.assertIn("past_15m", res["obi_vs_trend"])
        self.assertIn("logreg_with_vlm", res["walk_forward"])
        text = evaluate.format_text_report(res)
        self.assertIn("=== crypto-radar evaluation report ===", text)
        self.assertIn("VLM agrees with sign(OBI)", text)
        self.assertIn("Walk-forward H1 -> H2", text)


if __name__ == "__main__":
    unittest.main()
