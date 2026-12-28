"""Statistics of the trade-idea report: one-trade-at-a-time simulation, edge ranges, overlap and pause tables.

Inputs are the prepared signal frame (``prepare_signals``): one row per tradeable signal in the signal window
with ``sent`` (M1 bar index after the signal), ``day``, ``year``, ``side`` and the outcome columns of
``evaluation.trade_ideas.outcomes`` with net costs from ``evaluation.trade_ideas.costs``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from evaluation.trade_ideas.settings import TradeIdeaSettings, wall_clock

MINUTE_NS = 60 * 10**9


@dataclass(frozen=True)
class PauseRule:
    """One trading pause: stop entries for a fixed time after any trade, after a loss, or both.

    after_any_minutes is the pause after every trade; after_loss_minutes is the pause after a losing trade.
    """

    label: str
    after_any_minutes: int
    after_loss_minutes: int


def prepare_signals(
    rule: pd.DataFrame, tick_costs: pd.DataFrame, bars: pd.DataFrame, settings: TradeIdeaSettings
) -> pd.DataFrame:
    """Signals a trader could act on: the session's signal window, with a target, costed from the tick quotes.

    Args:
        rule: Rule table of signals with decision times and levels.
        tick_costs: Tick cost table, one row per trade key.
        bars: Bars giving the open, high and low of each bar.
        settings: Trade-idea settings.

    Returns:
        The live signals: costed, not refused, and inside the signal window.

    Raises:
        ValueError: If ``tick_costs`` has more than one row for a trade key.
    """
    bidx = pd.DatetimeIndex(bars.index).tz_convert("UTC")
    bt = bidx.to_numpy(dtype="datetime64[ns]").view("i8")
    op, hi, lo = (bars[c].to_numpy(float) for c in ("open", "high", "low"))
    key = ["dec", "setup_family", "source_timeframe", "direction", "stop_points"]
    if tick_costs.duplicated(key).any():
        raise ValueError("tick costs must have one row per trade key")
    rule = rule.merge(
        tick_costs[key + ["net_tick", "cost", "refused"]],
        on=key,
        how="left",
        validate="many_to_one",
    )
    rule = rule.copy()
    rule["wall"] = wall_clock(pd.DatetimeIndex(rule.dec), settings.wall_clock_tz)
    rule["real_rr"] = rule.near_rr
    # Trades with no quote are left out; entries above the fill cap are refused, not opened.
    rule = rule[rule.net_tick.notna() & rule.refused.fillna(1).eq(0)].copy()
    rule["near_net"] = rule.net_tick
    local = pd.DatetimeIndex(rule.dec).tz_convert(settings.session_tz)
    of_day = np.asarray(local.hour * 60 + local.minute)
    start, end = settings.signal_window
    live: pd.DataFrame = rule[(of_day >= start) & (of_day < end) & rule.any_level.to_numpy()].copy()
    live = live.sort_values("dec", kind="stable")
    live["sent"] = np.searchsorted(
        bt, pd.DatetimeIndex(live.dec).to_numpy(dtype="datetime64[ns]").view("i8"), side="right"
    )
    live["day"] = pd.DatetimeIndex(live.wall).normalize()
    live["year"] = pd.DatetimeIndex(live.wall).year
    live["side"] = np.sign(live.direction.to_numpy(float)).astype(int)
    live["rnd"] = live.rnd_near_gross
    # Maximum unrealized gain in R before exit (best high for a long, lowest low for a short), before cost.
    best_r = np.empty(len(live))
    for n, (a, e, d, stop_points, entry) in enumerate(
        zip(
            live.sent.to_numpy(),
            live.near_exit.to_numpy().astype(int),
            live.side.to_numpy(),
            live.stop_points.to_numpy(float),
            op[live.sent.to_numpy()],
            strict=False,
        )
    ):
        move = hi[a : e + 1].max() - entry if d > 0 else entry - lo[a : e + 1].min()
        best_r[n] = max(move, 0.0) / stop_points
    live["mfe_r"] = best_r
    return live


def simulate(
    sub: pd.DataFrame,
    settings: TradeIdeaSettings,
    *,
    after_any: int,
    after_loss: int,
    cost: str = "near",
) -> NDArray[Any]:
    """Status of each signal: taken, in_trade, pause or day_cap. One open trade at a time; at most N trades a day.

    Args:
        sub: Live signals in time order.
        settings: Trade-idea settings, including the daily trade cap.
        after_any: Pause in minutes after every trade.
        after_loss: Pause in minutes after a losing trade.
        cost: Prefix of the outcome columns to use, such as near.

    Returns:
        Status of each signal: taken, in_trade, pause or day_cap.
    """
    status = np.full(len(sub), "taken", dtype=object)
    open_until, pause_until = -1, -1
    per_day: dict[Any, int] = {}
    sent, exits, net, days = (
        sub.sent.to_numpy(),
        sub[f"{cost}_exit"].to_numpy(),
        sub[f"{cost}_net"].to_numpy(),
        sub.day.to_numpy(),
    )
    for n in range(len(sub)):
        if sent[n] <= open_until:
            status[n] = "in_trade"
        elif sent[n] <= pause_until:
            status[n] = "pause"
        elif per_day.get(days[n], 0) >= settings.max_trades_per_day:
            status[n] = "day_cap"
        else:
            per_day[days[n]] = per_day.get(days[n], 0) + 1
            open_until = int(exits[n])
            pause_until = open_until + max(after_any, after_loss if net[n] < 0 else 0)
    return status


def edge_interval(trades: pd.DataFrame, settings: TradeIdeaSettings) -> tuple[float, float, float]:
    """Mean R per trade before cost minus the random-entry mean, with a 95% day-block bootstrap range.

    Args:
        trades: Trades with gross R, random-entry R and day columns.
        settings: Trade-idea settings with the bootstrap draws and random seed.

    Returns:
        Mean edge in R per trade, with the 2.5% and 97.5% bounds.
    """
    diff = (trades.near_gross - trades.rnd).to_numpy()
    keep = np.isfinite(diff)
    return _day_block_interval(diff[keep], trades.day.to_numpy()[keep], settings)


def net_interval(trades: pd.DataFrame, settings: TradeIdeaSettings) -> tuple[float, float, float]:
    """Mean net R per trade after cost, with a 95% day-block bootstrap range.

    Args:
        trades: Trades with net R and day columns.
        settings: Trade-idea settings with the bootstrap draws and random seed.

    Returns:
        Mean net R per trade, with the 2.5% and 97.5% bounds.
    """
    net = trades.near_net.to_numpy(float)
    keep = np.isfinite(net)
    return _day_block_interval(net[keep], trades.day.to_numpy()[keep], settings)


def _day_block_interval(
    values: NDArray[Any], days: NDArray[Any], settings: TradeIdeaSettings
) -> tuple[float, float, float]:
    """Mean of ``values`` with a 95% range from resampling whole days; NaNs below two days.

    Args:
        values: Values to average, one per trade.
        days: Day label of each value; a day is the resampling block.
        settings: Trade-idea settings with the bootstrap draws and random seed.

    Returns:
        Mean, and the 2.5% and 97.5% bounds of the day-block bootstrap.
    """
    groups = pd.Series(values).groupby(days)
    sums, counts = groups.sum().to_numpy(), groups.count().to_numpy()
    if len(sums) < 2:
        return np.nan, np.nan, np.nan
    pick = np.random.default_rng(settings.random_seed).integers(
        0, len(sums), (settings.bootstrap_draws, len(sums))
    )
    boot = sums[pick].sum(1) / counts[pick].sum(1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def worst_fall(net: NDArray[Any]) -> float:
    """Largest fall from a running peak of the cumulative R, in R.

    Args:
        net: Net R per trade in time order.

    Returns:
        Largest fall in R from a running peak; zero for an empty series.
    """
    equity = np.cumsum(net)
    return (
        float((np.maximum.accumulate(np.maximum(equity, 0)) - equity).max()) if len(equity) else 0.0
    )


def results_by_idea_timeframe(
    live: pd.DataFrame, settings: TradeIdeaSettings
) -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame]]:
    """Each idea on each timeframe, alone, per report year; and the taken trades of each idea and timeframe.

    Args:
        live: Live signals.
        settings: Trade-idea settings with the ideas, timeframes and report years.

    Returns:
        A results table per idea, timeframe and year, and the taken trades keyed by idea and timeframe.
    """
    rows, taken_by = [], {}
    for setup_id in settings.ideas:
        for tf in settings.timeframes:
            sub = live[(live.setup_family == setup_id) & (live.source_timeframe == tf)]
            if not len(sub):
                continue
            status = simulate(
                sub, settings, after_any=settings.pause_minutes_after_trade, after_loss=0
            )
            taken = sub[status == "taken"]
            taken_by[setup_id, tf] = taken
            for year in settings.report_years:
                mine = sub.year.to_numpy() == year
                t = taken[taken.year == year]
                if not mine.sum():
                    continue
                edge, low, high = edge_interval(t, settings)
                _, net_low, net_high = net_interval(t, settings)
                rows.append(
                    {
                        "idea": setup_id,
                        "tf": tf,
                        "year": year,
                        "signals": int(mine.sum()),
                        "in_trade": int((status[mine] == "in_trade").sum()),
                        "pause": int((status[mine] == "pause").sum()),
                        "day_cap": int((status[mine] == "day_cap").sum()),
                        "trades": len(t),
                        "win": (t.near_net > 0).mean(),
                        "target": (t.near_won > 0).mean(),
                        "stop": (t.near_gross == -1).mean(),
                        "close": ((t.near_won == 0) & (t.near_gross != -1)).mean(),
                        "rr": t.real_rr.median(),
                        "gross": t.near_gross.mean(),
                        "rnd": t.rnd.mean(),
                        "edge": edge,
                        "low": low,
                        "high": high,
                        "net": t.near_net.mean(),
                        "net_low": net_low,
                        "net_high": net_high,
                        "total": t.near_net.sum(),
                        "fall": worst_fall(t.near_net.to_numpy()),
                    }
                )
    return pd.DataFrame(rows), taken_by


@dataclass(frozen=True)
class Overlap:
    """How replayed signals overlap across ideas and timeframes.

    The shares are fractions of signals. ``matrix[a][b]`` is the share of idea a's moments that idea b also took.
    """

    signals: int
    moments: int
    shared: float
    other_idea: float
    other_timeframe: float
    opposite: float
    identical: int
    #: Share of the row idea's moments where the column idea also signals.
    matrix: NDArray[Any]


def overlap(live: pd.DataFrame, settings: TradeIdeaSettings) -> Overlap:
    """Measure how replayed signals overlap across ideas and timeframes.

    Args:
        live: Replayed signals with sent, side, setup_family, source_timeframe, stop_points and real_level columns.
        settings: Trade-idea settings, which give the idea order.

    Returns:
        Overlap statistics for these signals.
    """
    key = live[["sent", "side"]].astype(int)
    group = live.groupby([key.sent, key.side], sort=False)
    shared = group.setup_family.transform("size").to_numpy() > 1
    other_idea = group.setup_family.transform("nunique").to_numpy() > 1
    other_tf = (
        live.groupby([key.sent, key.side, live.setup_family], sort=False)
        .source_timeframe.transform("size")
        .to_numpy()
        > 1
    )
    opposite = np.isin(key.sent * 3 - key.side, (key.sent * 3 + key.side).to_numpy())
    identical = int(live.duplicated(["sent", "side", "stop_points", "real_level"]).sum())
    have = {k: set(zip(g.sent, g.side, strict=False)) for k, g in live.groupby("setup_family")}
    ideas = settings.ideas
    matrix = np.array(
        [
            [
                len(have.get(a, set()) & have.get(b, set())) / max(len(have.get(a, set())), 1)
                for b in ideas
            ]
            for a in ideas
        ]
    )
    return Overlap(
        signals=len(live),
        moments=len(group),
        shared=float(shared.mean()),
        other_idea=float(other_idea.mean()),
        other_timeframe=float(other_tf.mean()),
        opposite=float(opposite.mean()),
        identical=identical,
        matrix=matrix,
    )


def pause_table(
    live: pd.DataFrame, settings: TradeIdeaSettings, rules: list[PauseRule]
) -> list[tuple[str, int, int, float, float, float, float]]:
    """Each pause rule over all active signals: trades, win share, R per trade, total R, worst fall.

    Args:
        live: Live signals.
        settings: Trade-idea settings.
        rules: Pause rules to compare.

    Returns:
        One row per rule, with trades, win share, R per trade, total R and worst fall.
    """
    rows = []
    for rule in rules:
        status = simulate(
            live, settings, after_any=rule.after_any_minutes, after_loss=rule.after_loss_minutes
        )
        taken = live[status == "taken"]
        for year in settings.report_years:
            t = taken[taken.year == year]
            rows.append(
                (
                    rule.label,
                    year,
                    len(t),
                    float((t.near_net > 0).mean()),
                    float(t.near_net.mean()),
                    float(t.near_net.sum()),
                    worst_fall(t.near_net.to_numpy()),
                )
            )
    return rows


def after_loss_table(
    live: pd.DataFrame,
    settings: TradeIdeaSettings,
    bar_stamps: NDArray[Any],
    windows_minutes: tuple[int, int],
) -> list[tuple[str, int, int, float, float]]:
    """Trades with no pause, by how soon after the previous trade's exit they were opened (minutes).

    Args:
        live: Live signals.
        settings: Trade-idea settings with the report years.
        bar_stamps: Bar timestamps in UTC nanoseconds, indexed by bar position.
        windows_minutes: Short and long window limits in minutes.

    Returns:
        Rows grouped by how soon after the previous exit each trade was opened.
    """
    free = live[simulate(live, settings, after_any=0, after_loss=0) == "taken"]
    before_loss = free.near_net.shift().to_numpy() < 0
    gap = (
        bar_stamps[free.sent.to_numpy()]
        - bar_stamps[free.near_exit.shift().fillna(0).astype(int).to_numpy()]
    ) / MINUTE_NS
    same_day = free.day.to_numpy() == free.day.shift().to_numpy()
    short, long = windows_minutes
    masks = (
        (f"within {short} min of a losing trade", before_loss & same_day & (gap <= short)),
        (
            f"{short} to {long} min after a losing trade",
            before_loss & same_day & (gap > short) & (gap <= long),
        ),
        ("all other trades", ~(before_loss & same_day & (gap <= long))),
    )
    rows = []
    for label, mask in masks:
        for year in settings.report_years:
            t = free[mask & (free.year == year).to_numpy()]
            rows.append(
                (label, year, len(t), float((t.near_net > 0).mean()), float(t.near_net.mean()))
            )
    return rows


def bootstrap_group_means(
    frame: pd.DataFrame,
    *,
    group_col: str,
    value_col: str,
    n_resamples: int = 4000,
    seed: int = 42,
    level: float = 0.95,
    block: int = 500,
) -> pd.DataFrame:
    """Per-group mean of ``value_col`` with a percentile bootstrap interval.

    Each group's values are resampled with replacement, independently of other
    groups, with a fixed seed. Groups with fewer than two finite values are dropped
    rather than given a degenerate interval. Resampling runs in blocks so memory
    stays bounded for large groups.

    Args:
        frame: Rows with a group label and a numeric value.
        group_col: Column naming each row's group.
        value_col: Numeric column to average (for example net R per trade).
        n_resamples: Bootstrap resamples per group.
        seed: Seed for the resampling generator.
        level: Two-sided confidence level in (0, 1).
        block: Resamples drawn per block.

    Returns:
        Frame with columns ``group``, ``n``, ``mean``, ``lo``, and ``hi``.

    Raises:
        ValueError: If ``level`` is outside (0, 1) or ``n_resamples`` is below one.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be at least 1, got {n_resamples}")
    rng = np.random.default_rng(seed)
    tail = (1.0 - level) / 2.0
    rows: list[dict[str, object]] = []
    for group, series in frame.groupby(group_col, sort=True)[value_col]:
        values = series.to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size < 2:
            continue
        means = np.empty(n_resamples, dtype=float)
        for start in range(0, n_resamples, block):
            size = min(block, n_resamples - start)
            index = rng.integers(0, values.size, size=(size, values.size))
            means[start : start + size] = values[index].mean(axis=1)
        lo, hi = np.quantile(means, [tail, 1.0 - tail])
        rows.append(
            {
                "group": group,
                "n": int(values.size),
                "mean": float(values.mean()),
                "lo": float(lo),
                "hi": float(hi),
            }
        )
    return pd.DataFrame(rows, columns=["group", "n", "mean", "lo", "hi"])


def equity_summary(trades: pd.DataFrame) -> pd.DataFrame:
    """Equity statistics in R of each scope: total, drawdown and time spent below the running peak.

    Trades are ordered by entry time within each scope. Equity is the running sum of net R after cost,
    starting from zero; drawdown is equity minus its running peak, which starts at zero.

    Args:
        trades: Trades with columns ``scope``, ``wall`` (entry time) and ``near_net`` (net R).

    Returns:
        One row per scope with the trade count, win share, total and mean net R, the largest drawdown
        and when it ended, the longest time below a previous peak in days, and the share of trades
        closed while the equity stood below its peak.
    """
    rows = []
    for scope, group in trades.groupby("scope", sort=False):
        t = group.sort_values("wall", kind="stable")
        walls = pd.DatetimeIndex(t.wall)
        net = t.near_net.to_numpy(float)
        equity = np.cumsum(net)
        peak = np.maximum.accumulate(np.r_[0.0, equity])[1:]
        drawdown = equity - peak
        worst = int(np.argmin(drawdown))
        peak_value, peak_time, longest = 0.0, walls[0], 0.0
        for when, value in zip(walls, equity, strict=True):
            if value >= peak_value:
                longest = max(longest, (when - peak_time).total_seconds() / 86400.0)
                peak_value, peak_time = value, when
        if equity[-1] < peak_value:
            longest = max(longest, (walls[-1] - peak_time).total_seconds() / 86400.0)
        rows.append(
            {
                "scope": scope,
                "trades": len(t),
                "win": float((net > 0).mean()),
                "total_R": float(equity[-1]),
                "mean_R": float(net.mean()),
                "max_drawdown_R": float(drawdown[worst]),
                "max_drawdown_end": walls[worst],
                "longest_underwater_days": round(longest, 1),
                "share_below_peak": float((drawdown < 0).mean()),
            }
        )
    return pd.DataFrame(rows)
