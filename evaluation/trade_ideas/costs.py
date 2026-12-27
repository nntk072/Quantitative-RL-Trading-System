"""Trade cost in points from the tick quotes, not a fixed number per fill.

Bars are bid prices. Longs buy at the ask and sell at the bid; shorts sell at the bid and buy at the ask,
so every trade pays the spread once: a long at entry, a short at exit. Costs per trade:

- entry: the bid's adverse move from the open (capped at ``max_slip``), plus the spread for a long;
- stop or breakeven exit (market): the adverse move from the stop level to the tick that triggers
  it (capped at ``max_slip``), plus the spread for a short;
- day-end exit (market): the bid's adverse move from the last bar's close to the first tick after it
  (capped), plus the spread for a short;
- target exit (limit): no slippage; a short pays the spread at the first tick whose bid reaches the
  target, or at the first tick from that minute on when the minute's ticks never print it.

Net R uses the convention of the outcome stage: (gross R x stop - cost) / (stop + cost / 2).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from numpy.typing import NDArray

MINUTE_NS = 60 * 10**9
KIND = {0: "stop", 1: "breakeven", 2: "day_end", np.nan: "target"}
_KIND_CODE = {"stop": 0, "breakeven": 1, "day_end": 2}


@dataclass(frozen=True)
class TickQuotes:
    """Time-sorted tick quotes: nanosecond UTC stamps with bid and ask."""

    ts: NDArray[Any]
    bid: NDArray[Any]
    ask: NDArray[Any]


def load_tick_quotes(paths: Sequence[Path]) -> TickQuotes:
    """Load bid and ask quotes from tick parquet files, concatenated in file order.

    Args:
        paths: Parquet files with ``ts_ns``, ``bid`` and ``ask`` columns.

    Returns:
        The quotes as one table, in the order the files were given.
    """
    stamps, bids, asks = [], [], []
    for path in paths:
        table = pq.read_table(path, columns=["ts_ns", "bid", "ask"])
        stamps.append(table["ts_ns"].to_numpy())
        bids.append(table["bid"].to_numpy())
        asks.append(table["ask"].to_numpy())
    ts, bid, ask = np.concatenate(stamps), np.concatenate(bids), np.concatenate(asks)
    if not np.all(np.diff(ts) >= 0):
        order = np.argsort(ts, kind="stable")
        ts, bid, ask = ts[order], bid[order], ask[order]
    return TickQuotes(ts=ts, bid=bid, ask=ask)


def tick_costs(
    trades: pd.DataFrame,
    bars: pd.DataFrame,
    quotes: TickQuotes,
    *,
    max_slip: float,
    breakeven_buffer: float,
) -> pd.DataFrame:
    """Cost of every trade with a target, from the tick quotes around its entry and exit.

    ``trades`` is the outcome table (one row per signal, with ``any_level``, ``stop_points``, ``near_exit``,
    ``near_gross``, ``near_won``). Returns one row per priced trade with the cost components and ``net_tick``.
    Trades with no quote near their entry or day-end exit get ``missing == 1`` and are left without a cost.

    Args:
        trades: Outcome table, one row per signal.
        bars: Bars whose bid prices give each trade's open and close.
        quotes: Time-sorted tick quotes.
        max_slip: Largest adverse move in points charged as slippage; a trade whose entry cost exceeds it is refused.
        breakeven_buffer: Points beyond entry where a breakeven stop sits.

    Returns:
        One row per priced trade, with the cost components and net_tick.
    """
    bt = pd.DatetimeIndex(bars.index).tz_convert("UTC").to_numpy(dtype="datetime64[ns]").view("i8")
    op, cl = bars["open"].to_numpy(float), bars["close"].to_numpy(float)
    ts, bid, ask = quotes.ts, quotes.bid, quotes.ask

    r = trades[
        trades.any_level & trades.stop_points.notna() & trades.near_exit.notna()
    ].reset_index(drop=True)
    entry = np.searchsorted(
        bt, pd.DatetimeIndex(r.dec).to_numpy(dtype="datetime64[ns]").view("i8"), side="right"
    )
    side = np.sign(r.direction.to_numpy(float)).astype(int)
    stop_dist = r.stop_points.to_numpy(float)
    gross = r.near_gross.to_numpy(float)
    won = r.near_won.to_numpy(float) == 1
    exit_bar = r.near_exit.to_numpy(int)

    def first_quote(lo_ns: int, hi_ns: int) -> int | None:
        """Index of the first tick in [lo, hi), or None.

        Args:
            lo_ns: Window start in UTC nanoseconds, inclusive.
            hi_ns: Window end in UTC nanoseconds, exclusive.

        Returns:
            Position of that tick, or None when the window holds no tick.
        """
        k = int(np.searchsorted(ts, lo_ns, side="left"))
        return k if k < len(ts) and ts[k] < hi_ns else None

    n = len(r)
    out = {
        k: np.full(n, np.nan)
        for k in (
            "entry_cost",
            "entry_raw",
            "refused",
            "exit_slip",
            "exit_spread",
            "cost",
            "kind",
            "missing",
        )
    }
    for i in range(n):
        a, e, d, s = int(entry[i]), int(exit_bar[i]), side[i], stop_dist[i]
        j0 = first_quote(bt[a], bt[a] + MINUTE_NS)
        if j0 is None:
            out["missing"][i] = 1.0
            continue
        open_a = op[a]
        # Longs buy at the ask (spread + adverse move from the open); shorts sell at the bid (adverse only).
        # entry_cost caps the adverse part; entry_raw is uncapped.
        spread_in = (ask[j0] - bid[j0]) if d > 0 else 0.0
        adverse_in = max(0.0, bid[j0] - open_a) if d > 0 else max(0.0, open_a - bid[j0])
        out["entry_cost"][i] = spread_in + min(max_slip, adverse_in)
        out["entry_raw"][i] = spread_in + adverse_in
        # The cap is a ceiling on what an entry may cost, not a charge: an entry whose spread plus
        # adverse move exceeds it is refused, so the trade is never opened.
        out["refused"][i] = float(spread_in + adverse_in > max_slip)
        if won[i]:
            kind, exit_slip, exit_spread = "target", 0.0, 0.0
            if d < 0:  # the target is read on bid bars, but a short covers at the ask
                k0 = int(np.searchsorted(ts, bt[e], side="left"))
                k1 = int(np.searchsorted(ts, bt[e] + MINUTE_NS, side="left"))
                hit = np.flatnonzero(bid[k0:k1] <= open_a - gross[i] * s + 1e-9)
                # shortcut: a minute whose ticks never print the level takes the next quote's spread
                fill = k0 + int(hit[0]) if len(hit) else min(k0, len(ts) - 1)
                exit_spread = ask[fill] - bid[fill]
        else:
            if np.isclose(gross[i], -1.0, atol=1e-6):
                kind, level = "stop", (open_a - s if d > 0 else open_a + s)
            elif np.isclose(gross[i], breakeven_buffer / s, atol=1e-4):
                kind, level = (
                    "breakeven",
                    (open_a + breakeven_buffer if d > 0 else open_a - breakeven_buffer),
                )
            else:
                kind, level = "day_end", None
            if kind == "day_end":
                j = first_quote(bt[e] + MINUTE_NS, bt[e] + 2 * MINUTE_NS)
                if j is None:
                    out["missing"][i] = 1.0
                    continue
                if d > 0:
                    exit_slip, exit_spread = min(max_slip, max(0.0, cl[e] - bid[j])), 0.0
                else:
                    exit_slip, exit_spread = (
                        min(max_slip, max(0.0, bid[j] - cl[e])),
                        ask[j] - bid[j],
                    )
            else:
                k0 = int(np.searchsorted(ts, bt[e], side="left"))
                k1 = int(np.searchsorted(ts, bt[e] + MINUTE_NS, side="left"))
                if d > 0:
                    hit = np.flatnonzero(bid[k0:k1] <= level)
                    j = k0 + int(hit[0]) if len(hit) else None
                    exit_slip = min(max_slip, max(0.0, level - bid[j])) if j is not None else 0.0
                    exit_spread = 0.0
                else:
                    hit = np.flatnonzero(ask[k0:k1] >= level)
                    j = k0 + int(hit[0]) if len(hit) else None
                    exit_slip = min(max_slip, max(0.0, ask[j] - level)) if j is not None else 0.0
                    exit_spread = (ask[j] - bid[j]) if j is not None else 0.0
            out["kind"][i] = _KIND_CODE[kind]
        out["exit_slip"][i] = exit_slip
        out["exit_spread"][i] = exit_spread
        out["cost"][i] = out["entry_cost"][i] + exit_slip + exit_spread

    res = r[
        [
            "dec",
            "setup_family",
            "source_timeframe",
            "direction",
            "stop_points",
            "near_gross",
            "near_won",
            "near_net",
        ]
    ].copy()
    for k, v in out.items():
        res[k] = v
    res["kind"] = [KIND.get(v, "target") for v in out["kind"]]
    res["year"] = pd.to_datetime(res.dec).dt.year
    res["net_tick"] = (res.near_gross * res.stop_points - res.cost) / (
        res.stop_points + res.cost / 2.0
    )
    return res
