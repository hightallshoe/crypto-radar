"""Regression tests for the funding_rate loss bug.

1) Bybit V5 tickers channel sends a snapshot then sparse deltas; delta
   messages omit fields like fundingRate. Collector must merge per-field
   (dict.update) so snapshot values survive.
2) Detector.check must always include "funding_rate" in the features dict
   (previously only present when the vol_funding trigger fired).
"""
import asyncio
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collector import Collector
from detector import Detector

CFG = {"symbols": ["BTCUSDT"], "thresholds": {"obi": 0.65,
                                              "funding_rate": 0.0005}}


def ticker_msg(data, mtype="snapshot"):
    return {"topic": "tickers.BTCUSDT", "type": mtype, "data": data}


class TestTickerMerge(unittest.TestCase):
    def setUp(self):
        # Prior tests may have closed the thread's event loop via
        # asyncio.run(); Collector() creates an asyncio.Event which needs
        # a live loop on Python 3.9.
        try:
            asyncio.get_event_loop()
        except RuntimeError:
            asyncio.set_event_loop(asyncio.new_event_loop())
        self.coll = Collector(CFG)
        self.state = self.coll.states["BTCUSDT"]

    def test_snapshot_then_delta_keeps_funding(self):
        # snapshot carries fundingRate + lastPrice
        self.coll._handle(ticker_msg({"fundingRate": "0.0001",
                                      "lastPrice": "100.5"}))
        self.assertEqual(self.state.funding, 0.0001)
        self.assertEqual(self.state.last_price, 100.5)
        # delta carries only lastPrice — fundingRate must NOT be lost
        self.coll._handle(ticker_msg({"lastPrice": "100.6"}, mtype="delta"),
                          )
        self.assertEqual(self.state.funding, 0.0001)
        self.assertEqual(self.state.last_price, 100.6)
        self.assertEqual(self.state.ticker["fundingRate"], "0.0001")

    def test_delta_updates_funding(self):
        self.coll._handle(ticker_msg({"fundingRate": "0.0001"}))
        self.coll._handle(ticker_msg({"fundingRate": "0.0002"}, mtype="delta"))
        self.assertEqual(self.state.funding, 0.0002)

    def test_none_values_do_not_overwrite(self):
        self.coll._handle(ticker_msg({"fundingRate": "0.0001",
                                      "lastPrice": None}))
        self.coll._handle(ticker_msg({"fundingRate": None}, mtype="delta"))
        self.assertEqual(self.state.funding, 0.0001)

    def test_snapshot_exposes_merged_ticker(self):
        self.coll._handle(ticker_msg({"fundingRate": "0.0001"}))
        snap = self.state.snapshot()
        self.assertEqual(snap["ticker"]["fundingRate"], "0.0001")
        self.assertEqual(snap["funding"], 0.0001)


class TestDetectorAlwaysReportsFunding(unittest.TestCase):
    def setUp(self):
        self.det = Detector(CFG)

    def _obi_state(self, funding):
        # strong bid imbalance -> obi trigger without needing klines
        return {"closes": [], "volumes": [],
                "bids": [[100.0 - i, 10.0] for i in range(5)],
                "asks": [[100.5 + i, 1.0] for i in range(5)],
                "funding": funding}

    def test_funding_rate_present_on_obi_trigger(self):
        out = self.det.check("BTCUSDT", self._obi_state(0.0008),
                             force_trigger=True)
        self.assertIsNotNone(out)
        self.assertIn("obi", out["trigger_types"])
        self.assertIn("funding_rate", out["features"])
        self.assertEqual(out["features"]["funding_rate"], 0.0008)

    def test_funding_rate_key_present_even_when_none(self):
        out = self.det.check("BTCUSDT", self._obi_state(None),
                             force_trigger=True)
        self.assertIsNotNone(out)
        self.assertIn("funding_rate", out["features"])
        self.assertIsNone(out["features"]["funding_rate"])

    def test_vol_funding_trigger_still_reports_funding(self):
        vols = [10.0] * 70 + [100.0]  # last bar 10x median
        state = {"closes": [], "volumes": vols,
                 "bids": [[100.0, 1.0]], "asks": [[100.5, 1.0]],
                 "funding": "0.0009"}  # string -> must be cleaned to float
        out = self.det.check("BTCUSDT", state, force_trigger=True)
        self.assertIsNotNone(out)
        self.assertIn("vol_funding", out["trigger_types"])
        self.assertEqual(out["features"]["funding_rate"], 0.0009)


if __name__ == "__main__":
    unittest.main()