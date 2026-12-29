"""Unit tests for MarketDB signal tracking (1h/4h price columns).

Regression cover for the column-name bug: callers passed "1h"/"4h" while
db.py appended another "h", producing "no such column: price_1hh".
"""
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db import MarketDB


class TestTracking(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.db = MarketDB(self.tmp.name)
        self.ts = int(time.time())
        self.sid = self.db.insert_signal("BTCUSDT", self.ts, ["obi"],
                                         {"obi": 0.7}, price_at_signal=100.0)

    def tearDown(self):
        self.db.close()
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(self.tmp.name + suffix)
            except OSError:
                pass

    def test_missing_initially(self):
        self.assertTrue(self.db.tracking_missing(self.sid, "1"))
        self.assertTrue(self.db.tracking_missing(self.sid, "4"))
        # legacy "1h"/"4h" style must also work (no price_1hh column)
        self.assertTrue(self.db.tracking_missing(self.sid, "1h"))
        self.assertTrue(self.db.tracking_missing(self.sid, "4h"))

    def test_update_1h_both_styles(self):
        for horizon in ("1", "1h"):
            db2 = MarketDB(self.tmp.name)
            db2.update_tracking(self.sid, horizon, 105.0, 100.0)
            row = db2._conn.execute(
                "SELECT price_1h, change_1h FROM signals WHERE id=?",
                (self.sid,)).fetchone()
            db2.close()
            self.assertEqual(row[0], 105.0)
            self.assertAlmostEqual(row[1], 5.0)
            db = MarketDB(self.tmp.name)
            self.assertFalse(db.tracking_missing(self.sid, "1"))
            db.close()

    def test_update_4h(self):
        self.db.update_tracking(self.sid, "4", 110.0, 100.0)
        row = self.db._conn.execute(
            "SELECT price_4h, change_4h FROM signals WHERE id=?",
            (self.sid,)).fetchone()
        self.assertEqual(row[0], 110.0)
        self.assertAlmostEqual(row[1], 10.0)
        self.assertFalse(self.db.tracking_missing(self.sid, "4"))
        # 1h still missing
        self.assertTrue(self.db.tracking_missing(self.sid, "1"))

    def test_untracked_signals_lists_pending(self):
        rows = self.db.untracked_signals()
        self.assertIn(self.sid, [r[0] for r in rows])
        self.db.update_tracking(self.sid, "1", 101.0, 100.0)
        self.db.update_tracking(self.sid, "4", 102.0, 100.0)
        rows = self.db.untracked_signals()
        self.assertNotIn(self.sid, [r[0] for r in rows])

    def test_norm_horizon(self):
        self.assertEqual(MarketDB._norm_horizon("1h"), "1")
        self.assertEqual(MarketDB._norm_horizon("4"), "4")
        self.assertEqual(MarketDB._norm_horizon(1), "1")


if __name__ == "__main__":
    unittest.main()