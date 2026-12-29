"""Bybit V5 public perpetual market-data collector (no API key).

Streams kline.1.<SYM>, orderbook.50.<SYM> and tickers.<SYM> from
wss://stream.bybit.com/v5/public/linear, keeps an in-memory sliding window
(120 x 1m klines, latest 50-level book, funding rate) and reconnects with
exponential backoff + app-level heartbeat.
"""
import asyncio
import json
import logging
import time
import urllib.parse
import urllib.request
from collections import deque

import websockets

log = logging.getLogger("collector")

WS_URL = "wss://stream.bybit.com/v5/public/linear"
REST_KLINE_URL = "https://api.bybit.com/v5/market/kline"


class SymbolState:
    def __init__(self, symbol, kline_window=120):
        self.symbol = symbol
        self.klines = deque(maxlen=kline_window)   # dicts: ts/open/high/low/close/volume
        self._by_ts = {}                            # ts -> kline dict (in deque)
        self.bids = []                              # [[price, size], ...] best first
        self.asks = []
        self.ticker = {}                            # merged ticker fields (snapshot + deltas)
        self.funding = None
        self.last_price = None
        self.msg_count = 0
        self.last_msg_ts = 0.0

    def ingest_kline(self, k):
        ts = int(k["ts"])
        old = self._by_ts.get(ts)
        if old is not None:
            self.klines.remove(old)
        if not self.klines or ts >= self.klines[-1]["ts"]:
            self.klines.append(k)
            self._by_ts[ts] = k
            cutoff = self.klines[0]["ts"]
            for t in list(self._by_ts):
                if t < cutoff:
                    del self._by_ts[t]
        else:
            maxlen = self.klines.maxlen
            merged = sorted([*self.klines, k], key=lambda item: item["ts"])
            if maxlen is not None:
                merged = merged[-maxlen:]
            self.klines.clear()
            self.klines.extend(merged)
            self._by_ts = {int(item["ts"]): item for item in self.klines}

    def snapshot(self):
        ks = list(self.klines)
        return {
            "closes": [k["close"] for k in ks],
            "volumes": [k["volume"] for k in ks],
            "bids": self.bids,
            "asks": self.asks,
            "funding": self.funding,
            "last_price": self.last_price,
            "ticker": dict(self.ticker),
        }


class Collector:
    def __init__(self, cfg, db=None, on_kline=None):
        self.ws_url = cfg.get("collector", {}).get("ws_url", WS_URL)
        self.kline_window = int(cfg.get("collector", {}).get("kline_window", 120))
        self.heartbeat = float(cfg.get("collector", {}).get("heartbeat_seconds", 20))
        self.max_backoff = float(cfg.get("collector", {}).get("reconnect_max_backoff", 60))
        self.symbols = list(cfg.get("symbols", []))
        self.db = db
        self.on_kline = on_kline  # async callable(symbol, kline) for confirmed bars
        self.states = {s: SymbolState(s, self.kline_window) for s in self.symbols}
        self._stop = asyncio.Event()
        self._load_db_klines()

    def _load_db_klines(self):
        """Warm up sliding kline window from SQLite so restarts don't blind mad_z."""
        if self.db is None:
            return
        min_ts_ms = int((time.time() - self.kline_window * 120) * 1000)
        for s, state in self.states.items():
            try:
                rows = self.db.recent_klines(s, limit=self.kline_window,
                                             min_ts_ms=min_ts_ms)
            except Exception as e:
                log.warning("db warmup failed for %s: %s", s, e)
                continue
            for bar in rows:
                state.ingest_kline(bar)
            if rows:
                log.info("warmed %s with %d klines from db", s, len(rows))

    @staticmethod
    def _fetch_rest_klines(symbol, limit):
        qs = urllib.parse.urlencode({
            "category": "linear",
            "symbol": symbol,
            "interval": "1",
            "limit": int(limit),
        })
        req = urllib.request.Request(
            f"{REST_KLINE_URL}?{qs}",
            headers={"User-Agent": "crypto-radar/1.0"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("result", {}).get("list") or []
        bars = []
        # Bybit REST returns newest-first; index 0 is the live forming candle.
        for idx, row in enumerate(reversed(rows)):
            bars.append({
                "ts": int(row[0]),
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5] or 0),
                "confirmed": idx < len(rows) - 1,
            })
        return bars

    async def _backfill_rest(self):
        """Fill any restart gap via Bybit public REST so MAD-Z has contiguous 1m bars."""
        now_ms = int(time.time() * 1000)
        limit = min(max(self.kline_window, 300), 1000)
        loop = asyncio.get_running_loop()
        for s, state in self.states.items():
            last_ts = state.klines[-1]["ts"] if state.klines else 0
            if len(state.klines) >= self.kline_window and (now_ms - last_ts) <= 120_000:
                continue
            try:
                bars = await loop.run_in_executor(None, self._fetch_rest_klines, s, limit)
            except Exception as e:
                log.warning("rest kline backfill failed for %s: %s", s, e)
                continue
            for bar in bars:
                if self.db is not None:
                    self.db.save_kline(s, bar)
                state.ingest_kline(bar)
            if bars:
                log.info("backfilled %s with %d klines from rest", s, len(bars))

    def stop(self):
        self._stop.set()

    # ---- message handling --------------------------------------------
    def _handle(self, msg):
        topic = msg.get("topic", "")
        if not topic:
            return
        parts = topic.split(".")
        if len(parts) < 2:
            return
        kind, symbol = parts[0], parts[-1]  # kline.1.SYM / orderbook.50.SYM / tickers.SYM
        state = self.states.get(symbol)
        if state is None:
            return
        state.msg_count += 1
        state.last_msg_ts = time.time()
        data = msg.get("data")
        if data is None:
            return

        if kind == "kline":
            rows = data if isinstance(data, list) else [data]
            for k in rows:
                try:
                    bar = {
                        "ts": int(k["start"]),
                        "open": float(k["open"]),
                        "high": float(k["high"]),
                        "low": float(k["low"]),
                        "close": float(k["close"]),
                        "volume": float(k.get("volume", 0) or 0),
                        "confirmed": bool(k.get("confirm", False)),
                    }
                except (KeyError, TypeError, ValueError):
                    continue
                state.ingest_kline(bar)
                # persist every bar (unconfirmed included; REPLACE on confirm)
                if self.db is not None:
                    self.db.save_kline(symbol, bar)
                if bar["confirmed"]:
                    if self.on_kline is not None:
                        asyncio.ensure_future(self.on_kline(symbol, bar))

        elif kind == "orderbook":
            mtype = msg.get("type", "snapshot")
            b = data.get("b") or []
            a = data.get("a") or []
            if mtype == "snapshot":
                state.bids = [[float(p), float(s)] for p, s in b if float(s) > 0]
                state.asks = [[float(p), float(s)] for p, s in a if float(s) > 0]
            else:  # delta (book is a dict keyed by float price)
                def apply(levels, book):
                    for lv in levels:
                        p, s = float(lv[0]), float(lv[1])
                        if s == 0:
                            book.pop(p, None)
                        else:
                            book[p] = [p, s]
                    return book
                state.bids = sorted(apply(b, {lv[0]: lv for lv in state.bids}).values(),
                                    key=lambda x: -x[0])
                state.asks = sorted(apply(a, {lv[0]: lv for lv in state.asks}).values(),
                                    key=lambda x: x[0])

        elif kind == "tickers":
            d = data if isinstance(data, dict) else (data[0] if data else {})
            # Bybit V5 sends snapshot first, then sparse deltas containing
            # only changed fields. Merge per-field so values present in the
            # snapshot (e.g. fundingRate) are never lost to a delta that
            # omits them.
            state.ticker.update({k: v for k, v in d.items() if v is not None})
            fr = state.ticker.get("fundingRate")
            if fr is not None:
                try:
                    state.funding = float(fr)
                except (TypeError, ValueError):
                    pass
            lp = state.ticker.get("lastPrice")
            if lp is not None:
                try:
                    state.last_price = float(lp)
                except (TypeError, ValueError):
                    pass

    # ---- connection loop ----------------------------------------------
    async def _run_once(self):
        await self._backfill_rest()
        args = []
        for s in self.symbols:
            args += [f"kline.1.{s}", f"orderbook.50.{s}", f"tickers.{s}"]
        async with websockets.connect(self.ws_url, ping_interval=20,
                                      ping_timeout=20, close_timeout=5) as ws:
            await ws.send(json.dumps({"op": "subscribe", "args": args}))
            log.info("subscribed: %s", args)

            async def heartbeat():
                while not self._stop.is_set():
                    await asyncio.sleep(self.heartbeat)
                    try:
                        await ws.send(json.dumps({"op": "ping"}))
                    except Exception:
                        return

            hb = asyncio.ensure_future(heartbeat())
            try:
                while not self._stop.is_set():
                    recv_task = asyncio.ensure_future(ws.recv())
                    stop_task = asyncio.ensure_future(self._stop.wait())
                    done, pending = await asyncio.wait(
                        {recv_task, stop_task},
                        timeout=self.heartbeat * 3,
                        return_when=asyncio.FIRST_COMPLETED)
                    for t in pending:
                        t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    if self._stop.is_set():
                        break
                    if recv_task not in done:
                        raise ConnectionError("no message within timeout")
                    raw = recv_task.result()
                    try:
                        msg = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    if msg.get("op") == "pong":
                        continue
                    try:
                        self._handle(msg)
                    except Exception as e:
                        # one malformed message must never kill the connection
                        log.warning("bad message (%s): %s | %s",
                                    type(e).__name__, e, str(msg)[:200])
            finally:
                hb.cancel()
                await asyncio.gather(hb, return_exceptions=True)

    async def run(self):
        backoff = 1.0
        while not self._stop.is_set():
            try:
                await self._run_once()
                backoff = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("ws error: %s; reconnecting in %.1fs", e, backoff)
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2, self.max_backoff)
