"""Main entry point for crypto-radar.

Usage:
  .venv/bin/python run_radar.py                  # run forever
  .venv/bin/python run_radar.py --dry-run        # never push to Telegram
  .venv/bin/python run_radar.py --smoke-test 12  # run 12s, report, exit
  .venv/bin/python run_radar.py --force-trigger  # bypass cooldown this run
"""
import argparse
import asyncio
import json
import logging
import os
import time

import yaml

from analyzer import analyze_and_dispatch, load_config
from collector import Collector
from db import MarketDB
from detector import Detector
from plotter import plot_diagnostic

log = logging.getLogger("radar")


async def update_tracking(db, collector):
    """Fill 1h/4h price tracking for pending signals using historical klines or live close."""
    now = time.time()
    for sid, symbol, ts, base in db.untracked_signals():
        age = now - ts
        live_price = None
        st = collector.states.get(symbol)
        if st and st.klines:
            live_price = st.klines[-1]["close"]
        elif db:
            live_price = db.latest_price(symbol)

        for horizon, horizon_sec in (("1", 3600), ("4", 4 * 3600)):
            if age < horizon_sec or not db.tracking_missing(sid, horizon):
                continue
            price = db.price_at(symbol, ts + horizon_sec)
            if price is None and age <= horizon_sec + 600:
                price = live_price
            if price is not None:
                db.update_tracking(sid, horizon, price, base)


async def main_async(args, cfg):
    db = MarketDB(cfg.get("db_path", "data/market.db"))
    # ABSOLUTE path required: Telegram MEDIA: delivery anchors on ~/ or / (extract_media regex) —
    # a relative path like data/charts/x.png fails the anchor and ships as literal text, not an image.
    chart_dir = os.path.join(os.path.dirname(os.path.abspath(cfg.get("db_path", "data/market.db"))), "charts")
    os.makedirs(chart_dir, exist_ok=True)
    detector = Detector(cfg, db=db)
    collector = Collector(cfg, db=db)
    dry_run = args.dry_run or bool(cfg.get("analyzer", {}).get("dry_run", True))
    # Sampling mode: analyzer.enabled=false → keep collecting signals+charts+price
    # tracking, but skip real-time AI analysis (frees the local model for other work).
    # Confidence is backfilled later in one batch pass via batch_analyze.py.
    analyzer_enabled = bool(cfg.get("analyzer", {}).get("enabled", True))
    if args.dry_run:
        cfg.setdefault("analyzer", {})["dry_run"] = True
    if args.smoke_test:
        # cap AI budget so shutdown never waits minutes on an in-flight verdict
        acfg = cfg.setdefault("analyzer", {})
        acfg["run_budget_seconds"] = min(float(acfg.get("run_budget_seconds", 180)), 60)

    stop_event = asyncio.Event()
    smoke = args.smoke_test
    stats = {"signals": 0, "checks": 0}
    tasks = []
    analysis_tasks = set()

    async def _run_analysis(feat, chart, sid):
        try:
            await analyze_and_dispatch(feat, chart, cfg, db=db, signal_id=sid)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("analysis failed (signal_id=%s): %s", sid, e)

    async def detect_loop():
        while not stop_event.is_set():
            stats["checks"] += 1
            for symbol, state in collector.states.items():
                snap = state.snapshot()
                if not snap["closes"]:
                    continue
                feat = detector.check(symbol, snap,
                                      force_trigger=args.force_trigger)
                if feat is None:
                    continue
                stats["signals"] += 1
                ts = int(time.time())
                chart = f"{chart_dir}/radar_{symbol}_{ts}.png"
                try:
                    plot_diagnostic(symbol, list(state.klines), state.bids,
                                    state.asks, feat.get("features", feat),
                                    out_path=chart)
                except Exception as e:
                    log.warning("plot failed: %s", e)
                    chart = None
                price = state.last_price or (snap["closes"][-1] if snap["closes"] else None)
                sid = db.insert_signal(symbol, ts, feat["trigger_types"],
                                       feat["features"], chart_path=chart,
                                       price_at_signal=price)
                detector.mark_triggered(symbol, ts)
                log.info("SIGNAL %s %s", symbol, feat["trigger_types"])
                if analyzer_enabled:
                    task = asyncio.create_task(_run_analysis(feat, chart, sid))
                    analysis_tasks.add(task)
                    task.add_done_callback(analysis_tasks.discard)
                else:
                    # sampling mode: signal + chart + tracking already persisted above;
                    # AI verdict is deferred to batch_analyze.py (model stays free).
                    log.info("sampling mode: AI analysis skipped (signal %s)", sid)
            if smoke:
                elapsed = time.time() - t0
                if elapsed >= smoke:
                    stop_event.set()
                    collector.stop()
                    return
            await asyncio.sleep(2)

    async def track_loop():
        while not stop_event.is_set():
            try:
                await update_tracking(db, collector)
            except Exception as e:
                log.warning("tracking failed: %s", e)
            await asyncio.sleep(60)

    t0 = time.time()
    coll_task = asyncio.ensure_future(collector.run())
    tasks.append(coll_task)
    tasks.append(asyncio.ensure_future(detect_loop()))
    tasks.append(asyncio.ensure_future(track_loop()))

    if smoke:
        await asyncio.sleep(smoke + 1)
        stop_event.set()
        collector.stop()
        # let the websocket close gracefully before cancelling anything
        try:
            await asyncio.wait_for(coll_task, timeout=8)
        except (asyncio.TimeoutError, Exception):
            coll_task.cancel()
        tasks = [t for t in tasks if t is not coll_task]
    else:
        await stop_event.wait()

    all_tasks = list(tasks) + list(analysis_tasks)
    for t in all_tasks:
        t.cancel()
    if smoke and coll_task.cancelled():
        all_tasks.append(coll_task)
    await asyncio.gather(*all_tasks, return_exceptions=True)

    # report
    n_klines = 0
    for symbol, st in collector.states.items():
        n_klines += st.msg_count
    print("\n===== crypto-radar report =====")
    print(f"mode           : {'dry-run' if dry_run else 'LIVE'}"
          f"{'' if not smoke else f', smoke-test {smoke}s'}")
    print(f"runtime        : {time.time() - t0:.1f}s")
    for symbol, st in collector.states.items():
        ks = list(st.klines)
        last = ks[-1] if ks else None
        print(f"  {symbol:8s} msgs={st.msg_count:5d} klines={len(ks):3d} "
              f"last_close={last['close'] if last else 'n/a'} "
              f"funding={st.funding} book_bids={len(st.bids)} book_asks={len(st.asks)}")
    print(f"detector checks: {stats['checks']}")
    print(f"signals fired  : {stats['signals']}")
    print(f"db             : {os.path.abspath(cfg.get('db_path', 'data/market.db'))}")
    db.close()
    return stats


def main():
    ap = argparse.ArgumentParser(description="Event-driven crypto signal radar MVP")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"))
    ap.add_argument("--smoke-test", type=float, metavar="SECONDS",
                    help="run for N seconds then exit with a report")
    ap.add_argument("--dry-run", action="store_true",
                    help="never push to Telegram (print briefings only)")
    ap.add_argument("--force-trigger", action="store_true",
                    help="bypass per-symbol cooldown (for testing)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    try:
        asyncio.run(main_async(args, cfg))
    except KeyboardInterrupt:
        print("interrupted")


if __name__ == "__main__":
    main()
