"""Batch AI backfill for crypto-radar sampling mode.

During sampling (analyzer.enabled=false) the radar keeps collecting signals +
charts + 1h/4h price tracking but skips real-time AI analysis, so the local
model stays free for other work. This script backfills the AI verdict
(direction/confidence) for every signal that has not been analysed yet
(`confidence IS NULL`) in one serial pass, reusing the exact same
`analyze_and_dispatch` logic as live mode — only with Telegram pushes forced
off, because these are historical signals and the eval compares confidence vs
price outcome offline.

Usage:
  .venv/bin/python batch_analyze.py                      # analyse all pending signals
  .venv/bin/python batch_analyze.py --limit 50           # just the first 50 pending
  .venv/bin/python batch_analyze.py --db data/test.db --limit 2   # test on a copy

Resumable: it only touches signals with confidence IS NULL, so an interrupted
run can simply be re-launched to continue where it left off.
"""
import argparse
import asyncio
import json
import os
import time

from analyzer import analyze_and_dispatch, load_config
from db import MarketDB

MAX_CONSECUTIVE_FAILURES = 3


async def main_async(args):
    cfg = load_config(args.config)
    # Batch mode never pushes to Telegram: these are historical signals and the
    # eval is offline. analyze_and_dispatch reads dry_run from cfg, so force it.
    cfg.setdefault("analyzer", {})["dry_run"] = True

    db_path = args.db or cfg.get("db_path", "data/market.db")
    db = MarketDB(db_path)

    pending = db.pending_signals(limit=args.limit)
    total = len(pending)
    if total == 0:
        print("no pending signals (confidence IS NULL) — nothing to do")
        db.close()
        return

    print(f"batch-analysing {total} pending signal(s) from {os.path.abspath(db_path)}")
    print("(serial pass; one local-model call per signal)\n")

    done = 0
    failed = 0
    consecutive_failures = 0
    t0 = time.time()
    max_hours = args.max_hours
    for idx, (sid, symbol, ts, tt_json, feat_json, chart_path) in enumerate(pending, 1):
        # nightly-window budget: stop cleanly, leave the rest pending for next run
        if max_hours and (time.time() - t0) >= max_hours * 3600:
            remaining = total - (idx - 1)
            print(f"[window] --max-hours {max_hours} reached after {idx - 1} analysed; "
                  f"{remaining} still pending for the next run")
            break
        try:
            feat = {
                "symbol": symbol,
                "ts": ts,
                "trigger_types": json.loads(tt_json),
                "features": json.loads(feat_json),
                # reconstruct the `returns` field the live detector packs in, so
                # the model sees the same feature shape it saw in real time
                "returns": db.returns_before(symbol, ts),
            }
        except (ValueError, TypeError) as e:
            print(f"[{idx}/{total}] id={sid} {symbol}: bad stored JSON, skipping ({e})")
            failed += 1
            continue

        el = time.time() - t0
        eta = (el / idx) * (total - idx)
        print(f"[{idx}/{total}] id={sid} {symbol} ts={ts} "
              f"(elapsed {el/60:.1f}m, ETA {eta/60:.1f}m)")
        try:
            verdict = await analyze_and_dispatch(feat, chart_path, cfg,
                                                 db=db, signal_id=sid,
                                                 raise_on_error=True)
            done += 1
            consecutive_failures = 0
            print(f"    -> direction={(verdict or {}).get('direction')} "
                  f"confidence={(verdict or {}).get('confidence')}")
        except Exception as e:
            # confidence stays NULL for this signal -> retried on next run
            failed += 1
            consecutive_failures += 1
            print(f"    -> FAILED (left NULL, retried on next run): {e}")
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                print(f"[abort] {consecutive_failures} consecutive backend failures "
                      f"(last: {e}); stopping batch early — remaining signals stay NULL for next run")
                break

    print("\n===== batch report =====")
    print(f"analysed : {done}")
    print(f"failed   : {failed} (left confidence NULL, retried on next run)")
    print(f"elapsed  : {(time.time() - t0) / 60:.1f} min")
    db.close()


def main():
    ap = argparse.ArgumentParser(
        description="Batch-backfill AI confidence for sampling-mode signals")
    ap.add_argument("--config",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "config.yaml"))
    ap.add_argument("--db", default=None,
                    help="override db path (e.g. a copy, for testing)")
    ap.add_argument("--limit", type=int, default=None,
                    help="analyse at most N pending signals")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="stop cleanly after this many hours (nightly window); "
                         "remaining signals stay pending for the next run")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()