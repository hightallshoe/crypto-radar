"""End-to-end dry-run test: synthetic anomaly -> plotter -> analyzer (real
local Hermes call, dry_run=True) -> JSON parse + briefing format check."""
import asyncio
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analyzer import analyze_and_dispatch, extract_json, format_briefing, load_config
from plotter import plot_diagnostic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHART = "/tmp/test_radar_e2e.png"


def synthetic_klines(n=60, base=100.0):
    ks = []
    p = base
    for i in range(n):
        o = p
        c = p * (1.004 if i == n - 1 else 1.0002)
        ks.append({"ts": 1_700_000_000_000 + i * 60_000,
                   "open": o, "high": max(o, c) * 1.001,
                   "low": min(o, c) * 0.999, "close": c,
                   "volume": 5.0 + (i % 7)})
        p = c
    # last bar: volume breakout
    ks[-1]["volume"] = 60.0
    return ks


def synthetic_feature():
    return {
        "symbol": "BTCUSDT",
        "ts": 1_700_000_060_000 // 1000,
        "trigger_types": ["mad_z", "obi", "vol_funding"],
        "features": {
            "mad_z": 4.82,
            "obi": 0.71,
            "volume_1m": 60.0,
            "volume_median_60": 8.4,
            "funding_rate": 0.00082,
        },
        "returns": [0.0001, -0.0002, 0.0003, 0.0, 0.0001, -0.0001,
                    0.0002, 0.0001, -0.0002, 0.0048],
    }


class TestExtractJson(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(extract_json('{"direction": "LONG"}'), {"direction": "LONG"})

    def test_fenced(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})

    def test_prose_wrapped(self):
        self.assertEqual(extract_json('Sure! {"a": 1} hope this helps'), {"a": 1})

    def test_garbage(self):
        self.assertIsNone(extract_json("no json here"))
        self.assertIsNone(extract_json(None))


class TestBriefingFormat(unittest.TestCase):
    def test_fields_present(self):
        text = format_briefing("BTCUSDT", synthetic_feature(),
                               {"direction": "LONG", "confidence": 8,
                                "trigger_summary": "s", "entry_zone": "z",
                                "invalidation_stop": "st", "trap_risk": "low"},
                               CHART)
        for key in ("[crypto-radar] BTCUSDT", "direction : LONG",
                    "confidence: 8/10", "entry zone", "stop", "trap risk",
                    "mad_z=4.82", "obi=0.71"):
            self.assertIn(key, text)


class TestE2EDryRun(unittest.TestCase):
    """Real call to local Hermes. Skipped only if hermes CLI is missing."""

    @classmethod
    def setUpClass(cls):
        if os.system("command -v hermes >/dev/null 2>&1") != 0:
            raise unittest.SkipTest("hermes CLI not available")

    def test_analyze_dry_run(self):
        ks = synthetic_klines()
        bids = [[100 - i * 0.5, 20.0 - i] for i in range(20)]
        asks = [[100.5 + i * 0.5, 3.0] for i in range(20)]
        feat = synthetic_feature()
        path = plot_diagnostic("BTCUSDT", ks, bids, asks, feat["features"],
                               out_path=CHART)
        self.assertTrue(os.path.exists(path))
        self.assertGreater(os.path.getsize(path), 10_000)

        cfg = load_config(os.path.join(ROOT, "config.yaml"))
        cfg.setdefault("analyzer", {})["dry_run"] = True  # force dry run

        verdict = asyncio.run(analyze_and_dispatch(feat, path, cfg))
        self.assertIsNotNone(verdict)
        required = {"direction", "confidence", "trigger_summary",
                    "entry_zone", "invalidation_stop", "trap_risk"}
        self.assertTrue(required.issubset(verdict.keys()),
                        f"missing keys in {verdict}")
        self.assertIn(str(verdict["direction"]).upper(),
                      {"LONG", "SHORT", "NEUTRAL"})
        conf = verdict["confidence"]
        self.assertIsInstance(conf, (int, float))
        self.assertGreaterEqual(conf, 1)
        self.assertLessEqual(conf, 10)
        # dry run must not have pushed; briefing printed instead


if __name__ == "__main__":
    unittest.main()
