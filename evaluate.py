"""Reproducible offline evaluation harness for crypto-radar.

Reads `data/market.db` strictly read-only (`mode=ro`), reconstructs exact
forward returns from `klines_1m`, and evaluates:
  1. Dataset overview, market drift, and funding-rate distribution
  2. Multi-horizon directional returns (5m/15m/30m/1h/2h/4h) & 1h->4h reversal
  3. VLM confidence calibration and live notified-alert breakdown
  4. Stratifications by symbol, trigger type, trap_risk, and |OBI| bucket
  5. 2x2 attribution: VLM filter vs 1-line pure-math baselines & unconditional momentum
  6. Non-overlapping 1h trade simulation & fixed SL/TP grid
  7. Chronological walk-forward validation (H1 -> H2) for rules & L2 logistic regression

Usage:
  .venv/bin/python evaluate.py --db data/market.db
  .venv/bin/python evaluate.py --db data/market.db --since-ts 0 --fee-bps 10
  .venv/bin/python evaluate.py --db data/market.db --json-out /tmp/eval.json
"""
import argparse
import bisect
import datetime as dt
import json
import math
import sqlite3
from collections import Counter, defaultdict

import numpy as np

DEFAULT_POST_FIX_TS = 1796828000     # Dec 10, 2026 (post bid-depth & tracking fixes)
DEFAULT_FROZEN_TS = 1796884893       # Dec 10, 2026 19:41 +1300 (prompt freeze point)
HORIZONS = [("5m", 300), ("15m", 900), ("30m", 1800), ("1h", 3600), ("2h", 7200), ("4h", 14400)]
SL_TP_GRID = [(0.3, 0.6), (0.5, 1.0), (0.5, 1.5), (1.0, 2.0)]


def kline_at(kline_ts, klines, sym, target_sec, tol_sec=300):
    """Return the 1m kline tuple closest to target_sec within +/- tol_sec."""
    ts_list = kline_ts.get(sym)
    if not ts_list:
        return None
    t_ms = int(target_sec * 1000)
    idx = bisect.bisect_left(ts_list, t_ms)
    best = None
    best_d = int(tol_sec * 1000) + 1
    for j in (idx - 1, idx):
        if 0 <= j < len(ts_list):
            d = abs(ts_list[j] - t_ms)
            if d < best_d:
                best_d = d
                best = klines[sym][j]
    return best


def sim_sl_tp(kline_ts, klines, sym, start_sec, horizon_sec, base, direction, sl_pct, tp_pct):
    """Simulate a fixed percentage stop-loss / take-profit trade on 1m bars.

    If both SL and TP are hit inside the same 1m bar, conservatively assumes SL first.
    """
    ts_list = kline_ts.get(sym)
    if not ts_list or not base:
        return None
    i0 = bisect.bisect_right(ts_list, int(start_sec * 1000))
    i1 = bisect.bisect_right(ts_list, int((start_sec + horizon_sec) * 1000))
    if i1 <= i0:
        return None
    seg = klines[sym][i0:i1]
    for _, _, h, l, _, _ in seg:
        if direction == "LONG":
            hit_sl = (l - base) / base * 100.0 <= -sl_pct
            hit_tp = (h - base) / base * 100.0 >= tp_pct
        else:
            hit_sl = (base - h) / base * 100.0 <= -sl_pct
            hit_tp = (base - l) / base * 100.0 >= tp_pct
        if hit_sl and hit_tp:
            return -float(sl_pct)
        if hit_sl:
            return -float(sl_pct)
        if hit_tp:
            return float(tp_pct)
    last_close = seg[-1][4]
    if direction == "LONG":
        return (last_close - base) / base * 100.0
    return (base - last_close) / base * 100.0


def _bucket_trap(raw):
    text = str(raw or "").strip().lower()
    if text.startswith("high"):
        return "high"
    if text.startswith("medium"):
        return "medium"
    if text.startswith("low"):
        return "low"
    return "unknown"


def _stats_from_values(values, days=None, fee_bps=10.0):
    if not values:
        return {
            "n": 0, "wins": 0, "wr": 0.0, "mean": 0.0, "median": 0.0,
            "std": 0.0, "t_naive": 0.0, "z_wr": 0.0, "pf": 0.0,
            "net_mean": 0.0, "cum": 0.0, "net_cum": 0.0,
            "t_daily": 0.0, "pos_days": 0, "total_days": 0,
        }
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    wins = int(np.sum(arr > 0))
    wr = wins / n * 100.0
    mean = float(np.mean(arr))
    median = float(np.median(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    t_naive = mean / (std / math.sqrt(n)) if (n > 1 and std > 0) else 0.0
    z_wr = (wins - 0.5 * n) / (0.5 * math.sqrt(n)) if n > 0 else 0.0
    pos_sum = float(np.sum(arr[arr > 0]))
    neg_sum = float(-np.sum(arr[arr < 0]))
    pf = (pos_sum / neg_sum) if neg_sum > 0 else (float("inf") if pos_sum > 0 else 0.0)
    fee_pct = fee_bps / 100.0
    t_daily, pos_days, total_days = 0.0, 0, 0
    if days is not None:
        by_day = defaultdict(list)
        for v, d in zip(values, days):
            by_day[d].append(v)
        total_days = len(by_day)
        day_means = np.asarray([np.mean(vs) for vs in by_day.values()], dtype=float)
        pos_days = int(np.sum(day_means > 0))
        if total_days > 1:
            d_std = float(np.std(day_means, ddof=1))
            if d_std > 0:
                t_daily = float(np.mean(day_means)) / (d_std / math.sqrt(total_days))
    return {
        "n": n,
        "wins": wins,
        "wr": wr,
        "mean": mean,
        "median": median,
        "std": std,
        "t_naive": t_naive,
        "z_wr": z_wr,
        "pf": pf,
        "net_mean": mean - fee_pct,
        "cum": float(np.sum(arr)),
        "net_cum": float(np.sum(arr - fee_pct)),
        "t_daily": t_daily,
        "pos_days": pos_days,
        "total_days": total_days,
    }


def _eval_rule(items, dir_fn, horizon="1h", fee_bps=10.0, non_overlapping_sec=None):
    vals, days = [], []
    last_end = {}
    for x in items:
        d = dir_fn(x)
        r = x["rets"].get(horizon)
        if d not in ("LONG", "SHORT") or r is None:
            continue
        if non_overlapping_sec is not None and x["ts"] < last_end.get(x["sym"], 0):
            continue
        if non_overlapping_sec is not None:
            last_end[x["sym"]] = x["ts"] + non_overlapping_sec
        vals.append(r if d == "LONG" else -r)
        days.append(x["day"])
    return _stats_from_values(vals, days=days, fee_bps=fee_bps)


def _obi_dir(x):
    obi = x.get("obi")
    if obi is None or obi == 0:
        return None
    return "LONG" if obi > 0 else "SHORT"


def _mad_dir(x):
    z = x.get("mad_z")
    if z is None or z == 0:
        return None
    return "LONG" if z > 0 else "SHORT"


def _flip(d):
    if d == "LONG":
        return "SHORT"
    if d == "SHORT":
        return "LONG"
    return None


def _fit_eval_logreg(items, mid_ts, use_vlm=False, fee_bps=10.0):
    X_tr, y_tr, X_te, r_te, d_te = [], [], [], [], []
    last_end = {}
    for x in items:
        if "obi" not in x["tt"] or x["rets"].get("1h") is None:
            continue
        if any(x.get(k) is None for k in ("obi", "past_15m", "past_60m", "fr", "mad_z")):
            continue
        if x["ts"] < last_end.get(x["sym"], 0):
            continue
        last_end[x["sym"]] = x["ts"] + 3600
        sgn = 1.0 if x["obi"] > 0 else -1.0
        fv = [
            abs(x["obi"]),
            x["past_15m"] * sgn,
            x["past_60m"] * sgn,
            x["fr"] * sgn * 1e4,
            x["mad_z"] * sgn,
        ]
        if use_vlm:
            fv.extend([1.0 if x["dir"] in ("LONG", "SHORT") else 0.0, float(x["conf"] or 0)])
        ret = x["rets"]["1h"] * sgn
        if x["ts"] < mid_ts:
            X_tr.append(fv)
            y_tr.append(1.0 if ret > 0 else 0.0)
        else:
            X_te.append(fv)
            r_te.append(ret)
            d_te.append(x["day"])

    if len(X_tr) < 10 or len(X_te) < 5:
        return {"stats": _stats_from_values([], fee_bps=fee_bps), "weights": [], "n_train": len(X_tr), "n_test": len(X_te)}

    X_tr_a = np.asarray(X_tr, dtype=float)
    y_tr_a = np.asarray(y_tr, dtype=float)
    X_te_a = np.asarray(X_te, dtype=float)
    r_te_a = np.asarray(r_te, dtype=float)
    mu = X_tr_a.mean(axis=0)
    sd = X_tr_a.std(axis=0) + 1e-8
    Xtr_s = np.c_[np.ones(len(X_tr_a)), (X_tr_a - mu) / sd]
    Xte_s = np.c_[np.ones(len(X_te_a)), (X_te_a - mu) / sd]

    w = np.zeros(Xtr_s.shape[1], dtype=float)
    for _ in range(500):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xtr_s @ w, -20.0, 20.0)))
        grad = (Xtr_s.T @ (p - y_tr_a)) / len(y_tr_a) + 0.1 * np.r_[0.0, w[1:]]
        w -= 0.2 * grad

    p_te = 1.0 / (1.0 + np.exp(-np.clip(Xte_s @ w, -20.0, 20.0)))
    thr = np.percentile(p_te, 70)
    sel_vals = [float(r) for r, p in zip(r_te_a, p_te) if p >= thr]
    sel_days = [d for d, p in zip(d_te, p_te) if p >= thr]
    return {
        "stats": _stats_from_values(sel_vals, days=sel_days, fee_bps=fee_bps),
        "weights": [round(float(v), 4) for v in w[1:]],
        "n_train": int(len(X_tr_a)),
        "n_test": int(len(X_te_a)),
    }


def _unconditional_momentum(kline_ts, klines, lookback_min, step_min=15, fee_bps=10.0):
    v1, d1, v4, d4, d14 = [], [], [], [], []
    for sym, ks in klines.items():
        for i in range(lookback_min, len(ks) - 240, step_min):
            t0 = ks[i][0] // 1000
            p_prev = ks[i - lookback_min][4]
            p0 = ks[i][4]
            k1 = kline_at(kline_ts, klines, sym, t0 + 3600)
            k4 = kline_at(kline_ts, klines, sym, t0 + 14400)
            if not (k1 and k4 and p_prev > 0 and p0 > 0):
                continue
            past = p0 / p_prev - 1.0
            if past == 0:
                continue
            sgn = 1.0 if past > 0 else -1.0
            f1 = (k1[4] / p0 - 1.0) * 100.0 * sgn
            f4 = (k4[4] / p0 - 1.0) * 100.0 * sgn
            day = dt.datetime.fromtimestamp(t0).strftime("%Y-%m-%d")
            v1.append(f1)
            d1.append(day)
            v4.append(f4)
            d4.append(day)
            d14.append(f4 - f1)
    return {
        "1h": _stats_from_values(v1, days=d1, fee_bps=fee_bps),
        "4h": _stats_from_values(v4, days=d4, fee_bps=fee_bps),
        "1h_to_4h_delta_mean": float(np.mean(d14)) if d14 else 0.0,
    }


def run_evaluation(db_path, since_ts=DEFAULT_FROZEN_TS, post_fix_ts=DEFAULT_POST_FIX_TS,
                   fee_bps=10.0, split_ts=None):
    """Run full read-only evaluation on SQLite market.db and return a JSON-serializable dict."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = conn.cursor()
    try:
        klines = defaultdict(list)
        kline_ts = defaultdict(list)
        for sym, ts_ms, o, h, l, c, v in cur.execute(
            "SELECT symbol, ts, open, high, low, close, volume FROM klines_1m ORDER BY symbol, ts ASC"
        ):
            klines[sym].append((ts_ms, o, h, l, c, v))
            kline_ts[sym].append(ts_ms)

        rows = cur.execute(
            """SELECT id, symbol, ts, trigger_types, features, chart_path, ai_json,
                      direction, confidence, notified, price_at_signal,
                      price_1h, price_4h, change_1h, change_4h
               FROM signals ORDER BY ts ASC"""
        ).fetchall()
    finally:
        conn.close()

    records = []
    for r in rows:
        sid, sym, ts, tt_s, feat_s, _, ai_s, dir_, conf, notif, p0, _, _, _, _ = r
        feat = json.loads(feat_s)
        tt = tuple(sorted(json.loads(tt_s)))
        ai = json.loads(ai_s) if ai_s else {}
        base = p0
        if base is None:
            k0 = kline_at(kline_ts, klines, sym, ts)
            base = k0[4] if k0 else None
        rets = {}
        for label, sec in HORIZONS:
            k = kline_at(kline_ts, klines, sym, ts + sec)
            rets[label] = ((k[4] - base) / base * 100.0) if (k and base) else None
        kp15 = kline_at(kline_ts, klines, sym, ts - 900)
        kp60 = kline_at(kline_ts, klines, sym, ts - 3600)
        past_15m = ((base - kp15[4]) / kp15[4] * 100.0) if (base and kp15 and kp15[4] > 0) else None
        past_60m = ((base - kp60[4]) / kp60[4] * 100.0) if (base and kp60 and kp60[4] > 0) else None
        records.append({
            "id": sid,
            "sym": sym,
            "ts": ts,
            "day": dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d"),
            "tt": tt,
            "obi": feat.get("obi"),
            "mad_z": feat.get("mad_z"),
            "fr": feat.get("funding_rate"),
            "dir": (dir_ or "").upper() if dir_ else None,
            "conf": conf,
            "notif": notif,
            "base": base,
            "has_ai": ai_s is not None,
            "trap": _bucket_trap(ai.get("trap_risk")),
            "rets": rets,
            "past_15m": past_15m,
            "past_60m": past_60m,
        })

    # Slices
    eval_all = [x for x in records if x["ts"] >= since_ts]
    eval_ai = [x for x in eval_all if x["has_ai"]]
    post_ai = [x for x in records if x["ts"] >= post_fix_ts and x["has_ai"]]

    # Overview
    drift = {}
    kline_counts = {}
    for sym in sorted(klines):
        ks = klines[sym]
        kline_counts[sym] = len(ks)
        if ks and ks[0][4] > 0:
            drift[sym] = {
                "start": ks[0][4],
                "end": ks[-1][4],
                "pct": (ks[-1][4] / ks[0][4] - 1.0) * 100.0,
            }

    frs = [abs(x["fr"]) for x in eval_all if x["fr"] is not None]
    fr_summary = {
        "count": len(frs),
        "median": float(np.median(frs)) if frs else 0.0,
        "p95": float(np.percentile(frs, 95)) if frs else 0.0,
        "p99": float(np.percentile(frs, 99)) if frs else 0.0,
        "max": float(max(frs)) if frs else 0.0,
        "ge_0005": int(sum(1 for f in frs if f >= 0.0005)),
    }

    all_days = sorted({x["day"] for x in records})
    eval_days = sorted({x["day"] for x in eval_all})
    overview = {
        "total_signals": len(records),
        "since_ts": since_ts,
        "post_fix_ts": post_fix_ts,
        "fee_bps": fee_bps,
        "date_start": dt.datetime.fromtimestamp(records[0]["ts"]).strftime("%Y-%m-%d %H:%M") if records else None,
        "date_end": dt.datetime.fromtimestamp(records[-1]["ts"]).strftime("%Y-%m-%d %H:%M") if records else None,
        "total_days": len(all_days),
        "eval_signals": len(eval_all),
        "eval_ai_signals": len(eval_ai),
        "eval_pending_signals": len(eval_all) - len(eval_ai),
        "eval_days": len(eval_days),
        "post_fix_ai_signals": len(post_ai),
        "kline_counts": kline_counts,
        "by_symbol": dict(sorted(Counter(x["sym"] for x in records).items())),
        "by_trigger": {"+".join(k): v for k, v in sorted(Counter(x["tt"] for x in records).items())},
        "market_drift": drift,
        "funding_abs": fr_summary,
    }

    # Multi-horizon directional returns (eval cohort & all data)
    horizons_eval = {h: _eval_rule(eval_ai, lambda x: x["dir"], h, fee_bps) for h, _ in HORIZONS}
    horizons_post = {h: _eval_rule(post_ai, lambda x: x["dir"], h, fee_bps) for h, _ in HORIZONS}

    # 1h -> 4h reversal
    reversal = {}
    for label, pred in [
        ("all_dir", lambda x: x["dir"] in ("LONG", "SHORT")),
        ("conf>=6", lambda x: x["dir"] in ("LONG", "SHORT") and (x["conf"] or 0) >= 6),
        ("conf>=7", lambda x: x["dir"] in ("LONG", "SHORT") and (x["conf"] or 0) >= 7),
    ]:
        r1s, r4s, d14s = [], [], []
        for x in eval_ai:
            if pred(x) and x["rets"]["1h"] is not None and x["rets"]["4h"] is not None:
                sgn = 1.0 if x["dir"] == "LONG" else -1.0
                r1 = x["rets"]["1h"] * sgn
                r4 = x["rets"]["4h"] * sgn
                r1s.append(r1)
                r4s.append(r4)
                d14s.append(r4 - r1)
        reversal[label] = {
            "n": len(d14s),
            "r0_1h": float(np.mean(r1s)) if r1s else 0.0,
            "r0_4h": float(np.mean(r4s)) if r4s else 0.0,
            "delta_1h_4h": _stats_from_values(d14s, fee_bps=0.0),
        }

    # Confidence calibration (eval cohort)
    calibration = {}
    for c in sorted({x["conf"] for x in eval_ai if x["conf"] is not None}):
        sub = [x for x in eval_ai if x["conf"] == c]
        n_dir = sum(1 for x in sub if x["dir"] in ("LONG", "SHORT"))
        n_neu = sum(1 for x in sub if x["dir"] == "NEUTRAL")
        calibration[str(c)] = {
            "total": len(sub),
            "directional": n_dir,
            "neutral": n_neu,
            "1h": _eval_rule(sub, lambda x: x["dir"], "1h", fee_bps),
            "4h": _eval_rule(sub, lambda x: x["dir"], "4h", fee_bps),
        }

    # Live notified signals breakdown across eras
    notifs = [x for x in records if x["notif"] == 1]
    notified_summary = {}
    for lbl, pred in [
        ("all", lambda x: True),
        ("pre_fix", lambda x: x["ts"] < post_fix_ts),
        ("post_fix_pre_freeze", lambda x: post_fix_ts <= x["ts"] < since_ts),
        ("frozen", lambda x: x["ts"] >= since_ts),
    ]:
        sub = [x for x in notifs if pred(x)]
        notified_summary[lbl] = {
            "count": len(sub),
            "1h": _eval_rule(sub, lambda x: x["dir"], "1h", fee_bps),
            "4h": _eval_rule(sub, lambda x: x["dir"], "4h", fee_bps),
        }

    # Stratifications (eval cohort)
    by_symbol = {
        sym: {
            "1h": _eval_rule([x for x in eval_ai if x["sym"] == sym], lambda x: x["dir"], "1h", fee_bps),
            "4h": _eval_rule([x for x in eval_ai if x["sym"] == sym], lambda x: x["dir"], "4h", fee_bps),
        }
        for sym in sorted({x["sym"] for x in eval_ai})
    }
    by_trigger = {
        "+".join(tt): {
            "1h": _eval_rule([x for x in eval_ai if x["tt"] == tt], lambda x: x["dir"], "1h", fee_bps),
            "4h": _eval_rule([x for x in eval_ai if x["tt"] == tt], lambda x: x["dir"], "4h", fee_bps),
        }
        for tt in sorted({x["tt"] for x in eval_ai})
    }
    trap_counts = {
        "all": dict(Counter(x["trap"] for x in eval_ai)),
        "directional": dict(Counter(x["trap"] for x in eval_ai if x["dir"] in ("LONG", "SHORT"))),
        "neutral": dict(Counter(x["trap"] for x in eval_ai if x["dir"] == "NEUTRAL")),
    }
    by_trap = {
        tb: {
            "1h": _eval_rule([x for x in eval_ai if x["trap"] == tb], lambda x: x["dir"], "1h", fee_bps),
            "4h": _eval_rule([x for x in eval_ai if x["trap"] == tb], lambda x: x["dir"], "4h", fee_bps),
        }
        for tb in ("low", "medium", "high")
    }

    # OBI magnitude buckets & VLM agreement (eval cohort)
    obi_ai = [x for x in eval_ai if "obi" in x["tt"] and x["obi"] is not None]
    obi_dir = [x for x in obi_ai if x["dir"] in ("LONG", "SHORT")]
    agree_obi = sum(1 for x in obi_dir if (x["dir"] == "LONG") == (x["obi"] > 0))
    mad_dir = [x for x in eval_ai if "mad_z" in x["tt"] and x["mad_z"] is not None and x["dir"] in ("LONG", "SHORT")]
    agree_mad = sum(1 for x in mad_dir if (x["dir"] == "LONG") == (x["mad_z"] > 0))

    obi_buckets = {}
    for lo, hi in [(0.65, 0.75), (0.75, 0.85), (0.85, 0.95), (0.95, 1.01)]:
        sub = [x for x in obi_ai if lo <= abs(x["obi"]) < hi]
        key = f"[{lo:.2f},{hi:.2f})"
        obi_buckets[key] = {
            "all_follow_1h": _eval_rule(sub, _obi_dir, "1h", fee_bps),
            "vlm_dir_1h": _eval_rule([x for x in sub if x["dir"] in ("LONG", "SHORT")], _obi_dir, "1h", fee_bps),
        }

    # 2x2 Attribution: OBI vs funding & OBI vs past_15m / past_60m
    def fr_align(x):
        if x["fr"] is None or abs(x["fr"]) < 1e-7:
            return "zero"
        return "same" if (x["obi"] * x["fr"] > 0) else "opp"

    obi_vs_funding = {}
    for al in ("same", "opp", "zero"):
        sub = [x for x in obi_ai if fr_align(x) == al]
        obi_vs_funding[al] = {
            "total": len(sub),
            "vlm_dir_count": sum(1 for x in sub if x["dir"] in ("LONG", "SHORT")),
            "all_1h": _eval_rule(sub, _obi_dir, "1h", fee_bps),
            "vlm_dir_1h": _eval_rule([x for x in sub if x["dir"] in ("LONG", "SHORT")], _obi_dir, "1h", fee_bps),
            "vlm_neutral_1h": _eval_rule([x for x in sub if x["dir"] == "NEUTRAL"], _obi_dir, "1h", fee_bps),
        }

    obi_vs_trend = {}
    for lb in ("past_15m", "past_60m"):
        same = [x for x in obi_ai if x[lb] is not None and x["obi"] * x[lb] > 0]
        opp = [x for x in obi_ai if x[lb] is not None and x["obi"] * x[lb] < 0]
        obi_vs_trend[lb] = {
            "same": {
                "total": len(same),
                "vlm_dir_count": sum(1 for x in same if x["dir"] in ("LONG", "SHORT")),
                "all_1h": _eval_rule(same, _obi_dir, "1h", fee_bps),
                "vlm_dir_1h": _eval_rule([x for x in same if x["dir"] in ("LONG", "SHORT")], _obi_dir, "1h", fee_bps),
                "vlm_neutral_1h": _eval_rule([x for x in same if x["dir"] == "NEUTRAL"], _obi_dir, "1h", fee_bps),
            },
            "opp": {
                "total": len(opp),
                "vlm_dir_count": sum(1 for x in opp if x["dir"] in ("LONG", "SHORT")),
                "all_1h": _eval_rule(opp, _obi_dir, "1h", fee_bps),
                "vlm_dir_1h": _eval_rule([x for x in opp if x["dir"] in ("LONG", "SHORT")], _obi_dir, "1h", fee_bps),
                "vlm_neutral_1h": _eval_rule([x for x in opp if x["dir"] == "NEUTRAL"], _obi_dir, "1h", fee_bps),
            },
        }

    # Unconditional baselines & MAD-Z only fade
    mad_only = [x for x in eval_all if x["tt"] == ("mad_z",)]
    mad_only_fade = {
        h: _eval_rule(mad_only, lambda x: _flip(_mad_dir(x)), h, fee_bps)
        for h in ("5m", "15m", "30m", "1h", "4h")
    }
    baselines = {
        "always_long_1h": _eval_rule(eval_ai, lambda x: "LONG", "1h", fee_bps),
        "always_long_4h": _eval_rule(eval_ai, lambda x: "LONG", "4h", fee_bps),
        "obi_follow_1h": _eval_rule(obi_ai, _obi_dir, "1h", fee_bps),
        "obi_follow_4h": _eval_rule(obi_ai, _obi_dir, "4h", fee_bps),
        "mad_only_fade": mad_only_fade,
        "uncond_past_15m": _unconditional_momentum(kline_ts, klines, 15, fee_bps=fee_bps),
        "uncond_past_60m": _unconditional_momentum(kline_ts, klines, 60, fee_bps=fee_bps),
    }

    # Non-overlapping 1h trade simulations
    non_overlap = {
        f"conf>={mc}": _eval_rule(
            [x for x in eval_ai if (x["conf"] or 0) >= mc],
            lambda x: x["dir"], "1h", fee_bps, non_overlapping_sec=3600,
        )
        for mc in (0, 5, 6, 7)
    }

    # Fixed SL/TP grid (non-overlapping per symbol)
    sl_tp = {}
    for h_label, h_sec in (("1h", 3600), ("4h", 14400)):
        for sl, tp in SL_TP_GRID:
            for mc in (0, 7):
                last_end = {}
                pnls = []
                for x in eval_ai:
                    if x["dir"] not in ("LONG", "SHORT") or (x["conf"] or 0) < mc or not x["base"]:
                        continue
                    if x["ts"] < last_end.get(x["sym"], 0):
                        continue
                    pnl = sim_sl_tp(kline_ts, klines, x["sym"], x["ts"], h_sec, x["base"], x["dir"], sl, tp)
                    if pnl is not None:
                        last_end[x["sym"]] = x["ts"] + h_sec
                        pnls.append(pnl)
                key = f"{h_label}_SL{sl:.1f}_TP{tp:.1f}_conf>={mc}"
                sl_tp[key] = _stats_from_values(pnls, fee_bps=fee_bps)

    # Walk-forward split (default: midpoint timestamp of eval_all)
    if split_ts is None:
        if eval_all:
            split_ts = (eval_all[0]["ts"] + eval_all[-1]["ts"]) // 2
        else:
            split_ts = since_ts
    h1_all = [x for x in eval_all if x["ts"] < split_ts]
    h2_all = [x for x in eval_all if x["ts"] >= split_ts]

    wf_rules = {
        "obi_follow_1h": (lambda x: _obi_dir(x) if "obi" in x["tt"] else None, "1h", 3600),
        "obi_plus_funding_same_1h": (
            lambda x: _obi_dir(x) if ("obi" in x["tt"] and x["obi"] and x["fr"] and x["obi"] * x["fr"] > 0) else None,
            "1h", 3600,
        ),
        "obi_plus_past15m_same_1h": (
            lambda x: _obi_dir(x) if ("obi" in x["tt"] and x["obi"] and x["past_15m"] and x["obi"] * x["past_15m"] > 0) else None,
            "1h", 3600,
        ),
        "obi_plus_past60m_same_1h": (
            lambda x: _obi_dir(x) if ("obi" in x["tt"] and x["obi"] and x["past_60m"] and x["obi"] * x["past_60m"] > 0) else None,
            "1h", 3600,
        ),
        "obi_ge_095_past60m_same_1h": (
            lambda x: _obi_dir(x) if ("obi" in x["tt"] and x["obi"] and abs(x["obi"]) >= 0.95 and x["past_60m"] and x["obi"] * x["past_60m"] > 0) else None,
            "1h", 3600,
        ),
        "mad_z_fade_4h": (lambda x: _flip(_mad_dir(x)) if "mad_z" in x["tt"] else None, "4h", 14400),
    }
    walk_forward = {
        "split_ts": split_ts,
        "split_date": dt.datetime.fromtimestamp(split_ts).strftime("%Y-%m-%d %H:%M"),
        "h1_count": len(h1_all),
        "h2_count": len(h2_all),
        "rules": {
            name: {
                "all": _eval_rule(eval_all, fn, h, fee_bps, non_overlapping_sec=h_sec),
                "h1": _eval_rule(h1_all, fn, h, fee_bps, non_overlapping_sec=h_sec),
                "h2": _eval_rule(h2_all, fn, h, fee_bps, non_overlapping_sec=h_sec),
            }
            for name, (fn, h, h_sec) in wf_rules.items()
        },
        "logreg_no_vlm": _fit_eval_logreg(eval_ai, split_ts, use_vlm=False, fee_bps=fee_bps),
        "logreg_with_vlm": _fit_eval_logreg(eval_ai, split_ts, use_vlm=True, fee_bps=fee_bps),
    }

    return {
        "overview": overview,
        "horizons_eval": horizons_eval,
        "horizons_post_fix": horizons_post,
        "reversal_1h_to_4h": reversal,
        "calibration": calibration,
        "notified": notified_summary,
        "by_symbol": by_symbol,
        "by_trigger": by_trigger,
        "trap_counts": trap_counts,
        "by_trap": by_trap,
        "agreement": {
            "obi_directional": len(obi_dir),
            "obi_agree": agree_obi,
            "obi_agree_pct": (agree_obi / len(obi_dir) * 100.0) if obi_dir else 0.0,
            "mad_directional": len(mad_dir),
            "mad_agree": agree_mad,
            "mad_agree_pct": (agree_mad / len(mad_dir) * 100.0) if mad_dir else 0.0,
        },
        "obi_buckets": obi_buckets,
        "obi_vs_funding": obi_vs_funding,
        "obi_vs_trend": obi_vs_trend,
        "baselines": baselines,
        "non_overlapping_1h": non_overlap,
        "sl_tp_grid": sl_tp,
        "walk_forward": walk_forward,
    }


def _fmt_st(label, st):
    return (
        f"{label:32s}: n={st['n']:4d} | WR={st['wr']:5.1f}% | "
        f"mean={st['mean']:+6.3f}% med={st['median']:+6.3f}% | "
        f"t={st['t_naive']:+5.2f} t_day={st['t_daily']:+5.2f} | "
        f"PF={st['pf']:4.2f} | net={st['net_mean']:+6.3f}%"
    )


def format_text_report(res):
    ov = res["overview"]
    fee = ov["fee_bps"]
    lines = [
        "=== crypto-radar evaluation report ===",
        f"range        : {ov['date_start']} -> {ov['date_end']} ({ov['total_days']} days)",
        f"signals      : total={ov['total_signals']}, eval={ov['eval_signals']} "
        f"(AI={ov['eval_ai_signals']}, pending={ov['eval_pending_signals']}, since_ts={ov['since_ts']})",
        f"klines_1m    : {ov['kline_counts']}",
        f"by_symbol    : {ov['by_symbol']}",
        f"by_trigger   : {ov['by_trigger']}",
        f"fee_bps      : {fee:.1f} bps round-trip",
        f"funding |fr| : median={ov['funding_abs']['median']:.6f}, p95={ov['funding_abs']['p95']:.6f}, "
        f"max={ov['funding_abs']['max']:.6f}, >=0.0005: {ov['funding_abs']['ge_0005']}",
        "",
        "--- Market drift (start -> end of klines_1m) ---",
    ]
    for sym, d in ov["market_drift"].items():
        lines.append(f"  {sym:8s}: {d['start']:.2f} -> {d['end']:.2f} ({d['pct']:+.2f}%)")

    lines.extend(["", "--- Eval cohort: VLM directional multi-horizon returns ---"])
    for h, _ in HORIZONS:
        lines.append("  " + _fmt_st(f"VLM dir [{h}]", res["horizons_eval"][h]))

    lines.extend(["", "--- Post-fix cohort: VLM directional multi-horizon returns ---"])
    for h, _ in HORIZONS:
        lines.append("  " + _fmt_st(f"post-fix dir [{h}]", res["horizons_post_fix"][h]))

    lines.extend(["", "--- 1h -> 4h reversal (eval cohort) ---"])
    for k, v in res["reversal_1h_to_4h"].items():
        ds = v["delta_1h_4h"]
        lines.append(
            f"  {k:12s}: n={v['n']:4d} | 0->1h={v['r0_1h']:+.3f}% | "
            f"1h->4h={ds['mean']:+.3f}% (t={ds['t_naive']:+.2f}) | 0->4h={v['r0_4h']:+.3f}%"
        )

    lines.extend(["", "--- Confidence calibration (eval cohort) ---"])
    for c, info in res["calibration"].items():
        s1, s4 = info["1h"], info["4h"]
        lines.append(
            f"  conf={c}: total={info['total']:4d} (DIR={info['directional']:4d}, NEU={info['neutral']:4d}) | "
            f"1h WR={s1['wr']:5.1f}% mean={s1['mean']:+6.3f}% net={s1['net_mean']:+6.3f}% | "
            f"4h WR={s4['wr']:5.1f}% mean={s4['mean']:+6.3f}%"
        )

    lines.extend(["", "--- Live notified alerts (notified=1) ---"])
    for lbl, info in res["notified"].items():
        lines.append(
            f"  {lbl:20s}: count={info['count']:2d} | "
            f"1h n={info['1h']['n']:2d} WR={info['1h']['wr']:5.1f}% mean={info['1h']['mean']:+6.3f}% | "
            f"4h n={info['4h']['n']:2d} WR={info['4h']['wr']:5.1f}% mean={info['4h']['mean']:+6.3f}%"
        )

    ag = res["agreement"]
    lines.extend([
        "",
        "--- 2x2 Attribution: VLM vs pure math (eval cohort) ---",
        f"  VLM agrees with sign(OBI)   : {ag['obi_agree']}/{ag['obi_directional']} ({ag['obi_agree_pct']:.1f}%)",
        f"  VLM agrees with sign(MAD-Z) : {ag['mad_agree']}/{ag['mad_directional']} ({ag['mad_agree_pct']:.1f}%)",
        f"  trap_risk counts (dir)      : {res['trap_counts']['directional']}",
        f"  trap_risk counts (neutral)  : {res['trap_counts']['neutral']}",
    ])
    for lb, grp in res["obi_vs_trend"].items():
        for side in ("same", "opp"):
            info = grp[side]
            rate = (info["vlm_dir_count"] / info["total"] * 100.0) if info["total"] else 0.0
            lines.append(f"  OBI vs {lb} [{side:4s}] (VLM DIR rate {rate:4.1f}%)")
            lines.append("    " + _fmt_st("ALL -> follow OBI [1h]", info["all_1h"]))
            lines.append("    " + _fmt_st("VLM=DIR [1h]", info["vlm_dir_1h"]))
            lines.append("    " + _fmt_st("VLM=NEUTRAL [1h]", info["vlm_neutral_1h"]))

    lines.extend(["", "--- Baselines (eval cohort) ---"])
    lines.append("  " + _fmt_st("always_long [1h]", res["baselines"]["always_long_1h"]))
    lines.append("  " + _fmt_st("obi_follow [1h]", res["baselines"]["obi_follow_1h"]))
    lines.append("  " + _fmt_st("uncond_past_15m [1h]", res["baselines"]["uncond_past_15m"]["1h"]))
    lines.append("  " + _fmt_st("uncond_past_60m [1h]", res["baselines"]["uncond_past_60m"]["1h"]))
    for h, st in res["baselines"]["mad_only_fade"].items():
        lines.append("  " + _fmt_st(f"mad_only_fade [{h}]", st))

    lines.extend(["", "--- Non-overlapping 1h trade simulation (eval cohort) ---"])
    for k, st in res["non_overlapping_1h"].items():
        lines.append("  " + _fmt_st(k, st) + f" | cum={st['cum']:+.2f}% net_cum={st['net_cum']:+.2f}%")

    wf = res["walk_forward"]
    lines.extend([
        "",
        f"--- Walk-forward H1 -> H2 (split {wf['split_date']}, H1={wf['h1_count']}, H2={wf['h2_count']}) ---",
    ])
    for name, d in wf["rules"].items():
        a, h1, h2 = d["all"], d["h1"], d["h2"]
        lines.append(
            f"  {name:28s} | ALL n={a['n']:3d} {a['mean']:+6.3f}% (t={a['t_naive']:+4.2f}) | "
            f"H1 n={h1['n']:3d} {h1['mean']:+6.3f}% | H2 n={h2['n']:3d} {h2['mean']:+6.3f}% (net={h2['net_mean']:+6.3f}%)"
        )
    for k in ("logreg_no_vlm", "logreg_with_vlm"):
        lr = wf[k]
        st = lr["stats"]
        lines.append(
            f"  {k:28s} | OOS top30% n={st['n']:3d} WR={st['wr']:5.1f}% mean={st['mean']:+6.3f}% "
            f"net={st['net_mean']:+6.3f}% | weights={lr['weights']}"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Read-only statistical evaluation for crypto-radar")
    ap.add_argument("--db", default="data/market.db", help="Path to SQLite market.db")
    ap.add_argument("--since-ts", type=int, default=DEFAULT_FROZEN_TS,
                    help="Start epoch seconds for primary eval cohort (default: frozen epoch; 0=all)")
    ap.add_argument("--post-fix-ts", type=int, default=DEFAULT_POST_FIX_TS,
                    help="Start epoch seconds for post-fix cohort")
    ap.add_argument("--fee-bps", type=float, default=10.0,
                    help="Round-trip fee+slippage assumption in bps (default: 10)")
    ap.add_argument("--split-ts", type=int, default=None,
                    help="Optional epoch seconds for walk-forward H1/H2 split")
    ap.add_argument("--json-out", default=None, help="Optional path to write full JSON metrics")
    args = ap.parse_args()

    res = run_evaluation(
        args.db,
        since_ts=args.since_ts,
        post_fix_ts=args.post_fix_ts,
        fee_bps=args.fee_bps,
        split_ts=args.split_ts,
    )
    print(format_text_report(res))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
