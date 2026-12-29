"""SQLite persistence for crypto-radar (WAL mode)."""
import json
import os
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS klines_1m (
    symbol   TEXT NOT NULL,
    ts       INTEGER NOT NULL,          -- candle open time, epoch ms
    open     REAL NOT NULL,
    high     REAL NOT NULL,
    low      REAL NOT NULL,
    close    REAL NOT NULL,
    volume   REAL NOT NULL,
    PRIMARY KEY (symbol, ts)
);

CREATE TABLE IF NOT EXISTS signals (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol          TEXT NOT NULL,
    ts              INTEGER NOT NULL,     -- trigger time, epoch seconds
    trigger_types   TEXT NOT NULL,        -- json list, e.g. ["mad_z","obi"]
    features        TEXT NOT NULL,        -- json feature dict
    chart_path      TEXT,
    ai_json         TEXT,                 -- raw AI verdict JSON (or null)
    direction       TEXT,
    confidence      INTEGER,
    notified        INTEGER DEFAULT 0,
    -- price tracking fields (filled later by update_tracking)
    price_at_signal REAL,
    price_1h        REAL,
    price_4h        REAL,
    change_1h       REAL,
    change_4h       REAL
);

CREATE INDEX IF NOT EXISTS idx_signals_symbol_ts ON signals (symbol, ts);
CREATE INDEX IF NOT EXISTS idx_klines_symbol_ts ON klines_1m (symbol, ts);
"""


class MarketDB:
    def __init__(self, path):
        self.path = path
        d = os.path.dirname(os.path.abspath(path))
        if d:
            os.makedirs(d, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    # ---- klines -------------------------------------------------------
    def save_kline(self, symbol, k):
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO klines_1m VALUES (?,?,?,?,?,?,?)",
                (symbol, int(k["ts"]), float(k["open"]), float(k["high"]),
                 float(k["low"]), float(k["close"]), float(k["volume"])),
            )
            self._conn.commit()

    def latest_price(self, symbol):
        with self._lock:
            row = self._conn.execute(
                "SELECT close FROM klines_1m WHERE symbol=? ORDER BY ts DESC LIMIT 1",
                (symbol,)).fetchone()
        return row[0] if row else None

    def recent_klines(self, symbol, limit=120, min_ts_ms=None):
        """Return up to `limit` latest 1m klines sorted oldest-first."""
        with self._lock:
            if min_ts_ms is not None:
                rows = self._conn.execute(
                    """SELECT ts, open, high, low, close, volume
                       FROM klines_1m WHERE symbol=? AND ts>=?
                       ORDER BY ts DESC LIMIT ?""",
                    (symbol, int(min_ts_ms), int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """SELECT ts, open, high, low, close, volume
                       FROM klines_1m WHERE symbol=?
                       ORDER BY ts DESC LIMIT ?""",
                    (symbol, int(limit)),
                ).fetchall()
        return [
            {
                "ts": r[0],
                "open": r[1],
                "high": r[2],
                "low": r[3],
                "close": r[4],
                "volume": r[5],
                "confirmed": True,
            }
            for r in reversed(rows)
        ]

    def price_at(self, symbol, target_ts_sec, tolerance_sec=300):
        """Return close price of the kline closest to target_ts_sec within +/- tolerance."""
        target_ms = int(target_ts_sec * 1000)
        tol_ms = int(tolerance_sec * 1000)
        with self._lock:
            row = self._conn.execute(
                """SELECT close FROM klines_1m
                   WHERE symbol=? AND ts BETWEEN ? AND ?
                   ORDER BY ABS(ts - ?) ASC LIMIT 1""",
                (symbol, target_ms - tol_ms, target_ms + tol_ms, target_ms),
            ).fetchone()
        return row[0] if row else None

    # ---- signals ------------------------------------------------------
    def insert_signal(self, symbol, ts, trigger_types, features, chart_path=None,
                      ai_json=None, direction=None, confidence=None,
                      price_at_signal=None, notified=0):
        with self._lock:
            cur = self._conn.execute(
                """INSERT INTO signals
                   (symbol, ts, trigger_types, features, chart_path, ai_json,
                    direction, confidence, notified, price_at_signal)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (symbol, int(ts), json.dumps(trigger_types),
                 json.dumps(features, ensure_ascii=False), chart_path,
                 ai_json, direction, confidence, int(notified),
                 price_at_signal),
            )
            self._conn.commit()
            return cur.lastrowid

    def update_signal_ai(self, signal_id, ai_json, direction, confidence, notified):
        with self._lock:
            self._conn.execute(
                "UPDATE signals SET ai_json=?, direction=?, confidence=?, notified=? WHERE id=?",
                (ai_json, direction, confidence, int(notified), signal_id))
            self._conn.commit()

    def last_signal_ts(self, symbol):
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(ts) FROM signals WHERE symbol=?", (symbol,)).fetchone()
        return row[0] if row and row[0] is not None else None

    @staticmethod
    def _norm_horizon(horizon):
        """Accept '1' or '1h' — columns are named price_1h/price_4h."""
        h = str(horizon)
        h = h[:-1] if h.endswith("h") else h
        if h not in ("1", "4"):
            raise ValueError(f"unsupported tracking horizon: {horizon!r}")
        return h

    def tracking_missing(self, signal_id, horizon):
        horizon = self._norm_horizon(horizon)
        with self._lock:
            row = self._conn.execute(
                f"SELECT price_{horizon}h FROM signals WHERE id=?",
                (signal_id,)).fetchone()
        return bool(row) and row[0] is None

    def untracked_signals(self, max_age_sec=24 * 3600):
        """Signals whose 1h/4h tracking is still missing and not too old."""
        cutoff = int(time.time()) - max_age_sec
        with self._lock:
            rows = self._conn.execute(
                """SELECT id, symbol, ts, price_at_signal FROM signals
                   WHERE (price_1h IS NULL OR price_4h IS NULL) AND ts > ?""",
                (cutoff,)).fetchall()
        return rows

    def update_tracking(self, signal_id, horizon, price, base_price):
        horizon = self._norm_horizon(horizon)
        col_p = f"price_{horizon}h"
        col_c = f"change_{horizon}h"
        change = None
        if base_price:
            change = (price - base_price) / base_price * 100.0
        with self._lock:
            self._conn.execute(
                f"UPDATE signals SET {col_p}=?, {col_c}=? WHERE id=?",
                (price, change, signal_id))
            self._conn.commit()

    # ---- batch backfill helpers (read-only; used by batch_analyze.py) ----
    def pending_signals(self, limit=None):
        """Signals not yet AI-analyzed (confidence IS NULL), oldest first.

        Returns rows of (id, symbol, ts, trigger_types_json, features_json, chart_path).
        """
        with self._lock:
            q = ("SELECT id, symbol, ts, trigger_types, features, chart_path "
                 "FROM signals WHERE confidence IS NULL ORDER BY id")
            params = ()
            if limit:
                q += " LIMIT ?"
                params = (int(limit),)
            return self._conn.execute(q, params).fetchall()

    def returns_before(self, symbol, ts_sec, n=10):
        """Last n 1m returns ending at the kline at/before ts_sec (epoch seconds).

        Reconstructs the `returns` field the live detector packs into the feature
        dict, so batch analysis sends the model the same shape it saw in real time.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT close FROM klines_1m WHERE symbol=? AND ts<=? "
                "ORDER BY ts DESC LIMIT ?",
                (symbol, int(ts_sec * 1000), n + 1)).fetchall()
        closes = [r[0] for r in reversed(rows)]
        if len(closes) < 2:
            return []
        rets = [closes[i + 1] / closes[i] - 1.0 for i in range(len(closes) - 1)]
        return [round(r, 6) for r in rets[-n:]]

    def close(self):
        with self._lock:
            self._conn.commit()
            self._conn.close()
