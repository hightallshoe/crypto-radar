"""Unit tests for detector.py — silent normal market, MAD-Z spike, OBI,
volume+funding, cooldown interception, empty-book zero-division guard."""
import math
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detector import Detector, robust_mad_zscore, order_book_imbalance, volume_spike

CFG = {
    "thresholds": {"mad_z": 3.5, "obi": 0.65,
                   "volume_median_mult": 3.0, "funding_rate": 0.0005},
    "cooldown_seconds": 900,
}


def calm_closes(n=80, base=100.0, jitter=0.0005, seed=1):
    import random
    rnd = random.Random(seed)
    out, p = [], base
    for _ in range(n):
        p *= 1 + rnd.uniform(-jitter, jitter)
        out.append(p)
    return out


def calm_state(n=80, **kw):
    closes = calm_closes(n, **kw)
    vols = [10.0 + (i % 5) for i in range(n)]
    return {
        "closes": closes,
        "volumes": vols,
        "bids": [[100 - i * 0.1, 5.0] for i in range(10)],
        "asks": [[100 + i * 0.1, 5.0] for i in range(10)],
        "funding": 0.0001,
    }


class TestRobustZ(unittest.TestCase):
    def test_calm_market_silent(self):
        z, rets = robust_mad_zscore(calm_closes())
        self.assertIsNotNone(z)
        self.assertLess(abs(z), 3.5)

    def test_spike_triggers_mad_z(self):
        closes = calm_closes()
        closes[-1] = closes[-2] * 1.02  # +2% pin in one minute
        z, _ = robust_mad_zscore(closes)
        self.assertIsNotNone(z)
        self.assertGreaterEqual(abs(z), 3.5)

    def test_insufficient_data_returns_none(self):
        z, rets = robust_mad_zscore([100.0] * 10)
        self.assertIsNone(z)
        self.assertEqual(rets, [])

    def test_nan_guard(self):
        closes = calm_closes()
        closes[5] = float("nan")
        closes[-1] = float("inf")
        z, _ = robust_mad_zscore(closes)
        # must not raise; result is None or finite
        self.assertTrue(z is None or math.isfinite(z))


class TestOBI(unittest.TestCase):
    def test_balanced_book_silent(self):
        obi = order_book_imbalance([[100, 5]] * 5, [[99.9, 5]] * 5)
        self.assertIsNotNone(obi)
        self.assertLess(abs(obi), 0.65)

    def test_big_bid_wall_triggers(self):
        bids = [[100, 50.0]] + [[99.9, 1.0]] * 4
        asks = [[100.1, 1.0]] * 5
        obi = order_book_imbalance(bids, asks)
        self.assertGreaterEqual(abs(obi), 0.65)

    def test_empty_book_no_zero_division(self):
        self.assertIsNone(order_book_imbalance([], []))
        self.assertIsNone(order_book_imbalance(None, None))
        self.assertIsNone(order_book_imbalance([[100, 0]], [[101, 0]]))


class TestVolumeFunding(unittest.TestCase):
    def test_spike_with_funding(self):
        vols = [10.0] * 59 + [40.0]
        ok, cur, med = volume_spike(vols, 0.0008)
        self.assertTrue(ok)

    def test_spike_without_funding_silent(self):
        vols = [10.0] * 59 + [40.0]
        ok, _, _ = volume_spike(vols, 0.0001)
        self.assertFalse(ok)

    def test_nan_funding_safe(self):
        ok, _, _ = volume_spike([10.0] * 60, float("nan"))
        self.assertFalse(ok)


class TestDetectorCooldown(unittest.TestCase):
    def test_full_pipeline_silent_then_spike_then_cooldown(self):
        det = Detector(CFG)
        now = 1_000_000
        # calm -> no trigger
        self.assertIsNone(det.check("BTCUSDT", calm_state(), now=now))

        # pin spike -> trigger
        st = calm_state()
        st["closes"][-1] = st["closes"][-2] * 1.03
        feat = det.check("BTCUSDT", st, now=now + 1)
        self.assertIsNotNone(feat)
        self.assertIn("mad_z", feat["trigger_types"])
        det.mark_triggered("BTCUSDT", now + 1)

        # same anomaly again within cooldown -> intercepted
        self.assertIsNone(det.check("BTCUSDT", st, now=now + 60))

        # force_trigger bypasses cooldown
        feat2 = det.check("BTCUSDT", st, force_trigger=True, now=now + 60)
        self.assertIsNotNone(feat2)

        # after cooldown expires -> triggers again
        feat3 = det.check("BTCUSDT", st, now=now + 1 + CFG["cooldown_seconds"] + 1)
        self.assertIsNotNone(feat3)

    def test_empty_book_state_does_not_raise(self):
        det = Detector(CFG)
        st = calm_state()
        st["bids"], st["asks"] = [], []
        st["closes"][-1] = st["closes"][-2] * 1.03
        feat = det.check("BTCUSDT", st, now=1)
        # mad_z may still fire but no exception, obi absent
        if feat:
            self.assertNotIn("obi", feat["features"])

    def test_volume_funding_path(self):
        det = Detector(CFG)
        st = calm_state()
        st["volumes"] = [10.0] * 79 + [45.0]
        st["funding"] = 0.0009
        feat = det.check("BTCUSDT", st, now=1)
        self.assertIsNotNone(feat)
        self.assertIn("vol_funding", feat["trigger_types"])


if __name__ == "__main__":
    unittest.main()
