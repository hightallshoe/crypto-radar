"""Headless matplotlib diagnostic chart for crypto-radar.

960x480 two-panel PNG:
  left : last 60 x 1m candles + VWAP + 20-period Bollinger bands + volume
  right: cumulative depth ladder of top-20 bid/ask levels
All labels in English to avoid missing-glyph issues.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

W, H, DPI = 9.6, 4.8, 100  # -> 960x480 px


def _bollinger(closes, period=20, mult=2.0):
    closes = np.asarray(closes, dtype=float)
    if closes.size < period:
        return None, None, None
    mid = np.full(closes.size, np.nan)
    upper = np.full(closes.size, np.nan)
    lower = np.full(closes.size, np.nan)
    for i in range(period - 1, closes.size):
        seg = closes[i - period + 1:i + 1]
        m = seg.mean()
        sd = seg.std()
        mid[i] = m
        upper[i] = m + mult * sd
        lower[i] = m - mult * sd
    return mid, upper, lower


def _vwap(klines):
    tp = np.array([(k["high"] + k["low"] + k["close"]) / 3.0 for k in klines])
    vol = np.array([max(k["volume"], 0.0) for k in klines])
    denom = vol.sum()
    if denom <= 0:
        return np.full(len(klines), np.nan)
    return np.cumsum(tp * vol) / np.cumsum(vol)


def _depth_ladder(levels, n_depth=20, reverse=False):
    """Build price/cumulative-size arrays for top-N book levels (best-first input)."""
    top = [lv for lv in (levels or [])[:n_depth] if len(lv) >= 2]
    if not top:
        return [], np.array([], dtype=float)
    prices = [lv[0] for lv in top]
    cum_vols = np.cumsum([lv[1] for lv in top])
    if reverse:
        return prices[::-1], cum_vols[::-1]
    return prices, cum_vols


def plot_diagnostic(symbol, klines, bids, asks, features=None, out_path="/tmp/radar_chart.png",
                    n_candles=60, n_depth=20):
    features = features or {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, H), dpi=DPI,
                                   gridspec_kw={"width_ratios": [3, 2]})
    try:
        fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.12, wspace=0.28)

        # ---------------- left: candles + VWAP + Bollinger + volume --------
        ks = klines[-n_candles:]
        x = np.arange(len(ks))
        closes = [k["close"] for k in ks]
        opens = [k["open"] for k in ks]
        highs = [k["high"] for k in ks]
        lows = [k["low"] for k in ks]
        vols = [k["volume"] for k in ks]

        if ks:
            up = np.array(closes) >= np.array(opens)
            colors = np.where(up, "#26a69a", "#ef5350")
            ax1.vlines(x, lows, highs, color=colors, linewidth=0.8)
            ax1.bar(x, np.abs(np.array(closes) - np.array(opens)),
                    bottom=np.minimum(closes, opens), color=colors, width=0.6)

            mid, upper, lower = _bollinger(closes)
            if mid is not None:
                ax1.plot(x, mid, color="#ff9800", linewidth=1.0, label="MA20")
                ax1.fill_between(x, lower, upper, color="#ff9800", alpha=0.12,
                                 label="Bollinger 20/2σ")
            vw = _vwap(ks)
            ax1.plot(x, vw, color="#7e57c2", linewidth=1.4, linestyle="--", label="VWAP")

            # volume on secondary axis, bottom 22% of the panel
            axv = ax1.twinx()
            vmax = max(max(vols), 1e-9)
            axv.bar(x, vols, color=colors, alpha=0.35, width=0.6)
            axv.set_ylim(0, vmax / 0.22)
            axv.set_yticks([])
            axv.spines["right"].set_visible(False)

        last = closes[-1] if closes else float("nan")
        ax1.set_title(f"{symbol} 1m | Last {last:,.2f}", fontsize=11, fontweight="bold")
        ax1.set_xlabel("minute bar", fontsize=8)
        ax1.set_ylabel("price", fontsize=8)
        ax1.grid(alpha=0.25)
        if ks:
            ax1.legend(fontsize=7, loc="upper left")
        ax1.tick_params(labelsize=7)

        # ---------------- right: cumulative depth ladder -------------------
        # Accumulate from best bid outward, then reverse to ascending price so
        # cumulative bid depth grows away from the spread (mirrors ask depth).
        bp, bv = _depth_ladder(bids, n_depth=n_depth, reverse=True)
        ap, av = _depth_ladder(asks, n_depth=n_depth, reverse=False)
        if bp:
            ax2.step(bp, bv, where="mid", color="#26a69a", linewidth=1.6, label="Bid depth")
            ax2.fill_between(bp, bv, step="mid", color="#26a69a", alpha=0.2)
        if ap:
            ax2.step(ap, av, where="mid", color="#ef5350", linewidth=1.6, label="Ask depth")
            ax2.fill_between(ap, av, step="mid", color="#ef5350", alpha=0.2)
        ax2.set_title(f"Order Book Depth (top {n_depth})", fontsize=11, fontweight="bold")
        ax2.set_xlabel("price", fontsize=8)
        ax2.set_ylabel("cumulative size", fontsize=8)
        ax2.grid(alpha=0.25)
        if bp or ap:
            ax2.legend(fontsize=7)
        ax2.tick_params(labelsize=7)
        if not bp and not ap:
            ax2.text(0.5, 0.5, "no book data", transform=ax2.transAxes,
                     ha="center", va="center", color="gray")

        # ---------------- header with key features -------------------------
        mad_z = features.get("mad_z")
        obi = features.get("obi")
        fr = features.get("funding_rate")
        head = (f"Last Price: {last:,.4f}   "
                f"MAD-Z: {('%.2f' % mad_z) if mad_z is not None else 'n/a'}   "
                f"OBI: {('%.3f' % obi) if obi is not None else 'n/a'}   "
                f"Funding Rate: {('%.5f' % fr) if fr is not None else 'n/a'}")
        fig.suptitle(head, fontsize=9, y=0.965)

        fig.savefig(out_path)
    finally:
        plt.close(fig)
    return out_path
