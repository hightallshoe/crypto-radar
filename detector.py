"""Pure-numbers anomaly detector for crypto-radar.

Signals (all guarded against zero-division and NaN):
  1) mad_z  : robust Z-score of 1m returns over a rolling MAD window,
              |mad_z| >= threshold triggers.
  2) obi    : top-5 order book imbalance (V_bid - V_ask)/(V_bid + V_ask),
              |obi| >= threshold triggers.
  3) vol_funding: 1m volume >= N x median(last 60 bars) AND
              |funding rate| >= threshold.

Per-symbol cooldown prevents duplicate triggers; --force-trigger bypasses it.
"""
import math
import time
from collections import deque

import numpy as np

EPS = 1e-12


def _clean(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def _median(arr):
    arr = np.asarray([v for v in arr if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return None
    return float(np.median(arr))


def robust_mad_zscore(closes, window=60):
    """Robust Z-score of the latest 1m return using rolling MAD.

    Returns (z, returns_array) or (None, []) when data is insufficient.
    """
    closes = [c for c in (_clean(x) for x in closes) if c is not None and c > 0]
    if len(closes) < window + 1:
        return None, []
    arr = np.asarray(closes[-(window + 1):], dtype=float)
    rets = arr[1:] / arr[:-1] - 1.0
    if rets.size < 10:
        return None, []
    med = float(np.median(rets))
    mad = float(np.median(np.abs(rets - med)))
    last = float(rets[-1])
    if mad * 1.4826 < EPS:
        # degenerate dispersion: fall back to max-abs deviation guard
        scale = float(np.max(np.abs(rets - med)))
        if scale < EPS:
            return 0.0, rets.tolist()
        z = (last - med) / (scale * 1.4826)
    else:
        z = (last - med) / (mad * 1.4826)
    if not np.isfinite(z):
        return None, rets.tolist()
    return float(z), rets.tolist()


def order_book_imbalance(bids, asks, depth=5):
    """Top-N book imbalance. bids/asks: list of (price, size). None on empty/invalid."""
    def vol(levels):
        total = 0.0
        for lv in (levels or [])[:depth]:
            if not lv or len(lv) < 2:
                continue
            p, s = _clean(lv[0]), _clean(lv[1])
            if p is None or s is None or p <= 0 or s <= 0:
                continue
            total += s
        return total

    vb, va = vol(bids), vol(asks)
    denom = vb + va
    if denom < EPS:
        return None
    return (vb - va) / denom


def volume_spike(volumes, funding_rate, median_mult=3.0, funding_thr=0.0005,
                 median_window=60):
    """Volume >= median_mult x median(last median_window bars) AND |funding| >= thr."""
    vols = [v for v in (_clean(x) for x in volumes) if v is not None and v >= 0]
    fr = _clean(funding_rate)
    if fr is None or abs(fr) < funding_thr:
        return False, None, None
    if len(vols) < 10:
        return False, None, None
    med = _median(vols[-median_window - 1:-1])  # median excludes the current bar
    if med is None or med < EPS:
        return False, None, med
    cur = vols[-1]
    return bool(cur >= median_mult * med), cur, med


class Detector:
    """Stateful per-symbol detector with cooldown."""

    def __init__(self, cfg, db=None):
        th = cfg.get("thresholds", {})
        self.mad_z_thr = float(th.get("mad_z", 3.5))
        self.obi_thr = float(th.get("obi", 0.65))
        self.vol_mult = float(th.get("volume_median_mult", 3.0))
        self.funding_thr = float(th.get("funding_rate", 0.0005))
        self.cooldown = float(cfg.get("cooldown_seconds", 900))
        self.db = db
        self._last_trigger = {}  # symbol -> epoch seconds (in-memory cache)

    def _cooldown_ok(self, symbol, now=None, force=False):
        if force:
            return True
        now = now if now is not None else time.time()
        last = self._last_trigger.get(symbol)
        if last is None and self.db is not None:
            last = self.db.last_signal_ts(symbol)
            if last is not None:
                self._last_trigger[symbol] = float(last)
        if last is not None and (now - float(last)) < self.cooldown:
            return False
        return True

    def mark_triggered(self, symbol, ts=None):
        self._last_trigger[symbol] = ts if ts is not None else time.time()

    def check(self, symbol, state, force_trigger=False, now=None):
        """state: dict with keys closes(list), volumes(list), bids, asks, funding.

        Returns None (no signal) or dict of triggered features.
        """
        now = now if now is not None else time.time()
        if not self._cooldown_ok(symbol, now=now, force=force_trigger):
            return None

        features, triggers = {}, []

        z, rets = robust_mad_zscore(state.get("closes", []))
        if z is not None:
            features["mad_z"] = round(z, 4)
            if abs(z) >= self.mad_z_thr:
                triggers.append("mad_z")

        obi = order_book_imbalance(state.get("bids"), state.get("asks"))
        if obi is not None:
            features["obi"] = round(obi, 4)
            if abs(obi) >= self.obi_thr:
                triggers.append("obi")

        # funding_rate is always reported (None until the tickers snapshot
        # arrives) so downstream features/DB never miss the field.
        fr = _clean(state.get("funding"))
        features["funding_rate"] = fr

        spike, cur_vol, med_vol = volume_spike(
            state.get("volumes", []), fr,
            median_mult=self.vol_mult, funding_thr=self.funding_thr)
        if cur_vol is not None:
            features["volume_1m"] = cur_vol
            features["volume_median_60"] = med_vol
        if spike:
            triggers.append("vol_funding")

        if not triggers:
            return None
        return {
            "symbol": symbol,
            "ts": int(now),
            "trigger_types": triggers,
            "features": features,
            "returns": [round(r, 6) for r in rets[-10:]],
        }
