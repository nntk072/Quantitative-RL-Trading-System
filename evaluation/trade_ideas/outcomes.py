"""The trade rule on every replayed signal: stop beyond the zone, real-level targets from 1R up.

Stop and targets come from the product's own order functions with the resolved config. Entry is the next
M1 open. If stop and target share a bar the stop counts. A trade still open at the configured day close
exits at that close. Three target choices per signal: nearest, farthest, and best in hindsight (the
farthest level the price did reach; no agent can see it). Each is compared with random entries (same
year, time of day, side, and the same stop and target distances in M15 ATR).

``settings.stop_rule`` picks the stop: ``swing`` (nearest swing beyond the zone, the product's rule),
``zone_edge`` (nearest FVG/IFVG zone edge beyond entry) or ``gap_candle`` (beyond the middle candle of the
matching gap).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from numpy.typing import NDArray
from omegaconf import DictConfig

from evaluation.trade_ideas.settings import TradeIdeaSettings, hhmm, load_m1_bars, wall_clock
from features.context.entry_ideas import setup_zone_bounds, zone_contexts
from features.context.reachability import max_tp_distance
from market_data.loading.market_data_ingestion import run_pipeline
from simulation.environment.market_view import FeatureRow
from simulation.environment.trading_environment_factory import (
    configured_min_sl_points,
    strategy_from_cfg,
)
from trading.orders import (
    manipulation_state,
    pattern_context,
    place_strategy_order,
    stop_buffer,
    stop_menu,
    target_menu,
)

CHOICES = ("near", "far", "best")
GAP_IDEAS = (
    "fvg_retest",
    "ifvg_retest",
    "ifvg_unretested",
    "po3",
)
REPLAY_FILTERS = {"entry_type": "market", "exit_mode": "structural", "status": "filled_resolved"}


def replayed_market_trades(orders: pd.DataFrame, settings: TradeIdeaSettings) -> pd.DataFrame:
    """Resolved structural market orders of the replay, in the report periods, in decision order.

    Args:
        orders: Replay order table.
        settings: Trade-idea settings with the setup families and report periods.

    Returns:
        Resolved market orders in the report periods, in decision order.
    """
    o = orders
    for column, value in REPLAY_FILTERS.items():
        o = o[o[column] == value]
    o = o[o.setup_family.isin(settings.ideas)]
    o = o.dropna(subset=["gross_r", "net_1_r", "stop_points", "planned_rr"]).copy()
    o["dec"] = pd.to_datetime(o.decision_at, utc=True)
    o["wall"] = wall_clock(pd.DatetimeIndex(o.dec), settings.wall_clock_tz)
    o = o[settings.in_any_period(pd.DatetimeIndex(o.wall))]
    return o.sort_values("dec", kind="stable").reset_index(drop=True)


def _beyond_zone(name: str, price: float, zone: tuple[float, float], direction: int) -> bool:
    """A swing or sweep level beyond the zone on the stop side (below a demand zone, above a supply zone).

    Args:
        name: Level name; only swing and sweep levels qualify.
        price: Level price.
        zone: Zone bounds as (low, high).
        direction: +1 for a long setup on a demand zone, -1 for a short on a supply zone.

    Returns:
        True when the level lies on the stop side of the zone.
    """
    return (price <= zone[0] if direction > 0 else price >= zone[1]) and (
        "swing" in name or "sweep" in name
    )


def _outcome_arrays(
    at: NDArray[Any],
    end: NDArray[Any],
    size: NDArray[Any],
    far: list[NDArray[Any]],
    side: NDArray[Any],
    bars_arrays: tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]],
    breakeven: tuple[float, float],
) -> dict[str, NDArray[Any]]:
    """R, target reached and exit bar for the three target choices.

    The initial stop is hit unless favourable excursion first reaches ``breakeven_trigger_r`` stop distances.
    From the bar after that the stop sits at entry plus ``breakeven_buffer`` (the product's breakeven rule), so
    a return to entry exits at +buffer. A target or a stop on the same bar counts as the stop.

    Args:
        at: Entry bar index per trade.
        end: Bar index per trade that bounds the search for its exit.
        size: Stop distance in points per trade.
        far: Target levels per trade, nearest first.
        side: Direction per trade, +1 for long and -1 for short.
        bars_arrays: Open, high, low and close arrays.
        breakeven: Breakeven trigger in R and breakeven buffer in points.

    Returns:
        Arrays of R, target reached and exit bar for each target choice.
    """
    op, hi, lo, cl = bars_arrays
    be_trigger_r, be_buffer = breakeven
    n = len(side)
    out: dict[str, NDArray[Any]] = {
        f"{c}_{k}": np.full(n, np.nan) for c in CHOICES for k in ("rr", "gross", "won", "exit")
    }
    for i in range(n):
        a, b, s, d = int(at[i]), int(end[i]), size[i], side[i]
        if b <= a or a >= len(op) or not np.isfinite(s) or s <= 0.0 or not len(far[i]):
            continue
        entry = op[a]
        n_bars = b - a
        fav = np.maximum.accumulate((hi[a:b] - entry) if d > 0 else (entry - lo[a:b]))
        adverse = (entry - lo[a:b]) if d > 0 else (hi[a:b] - entry)
        first = int(np.argmax(adverse >= s - 1e-9)) if (adverse >= s - 1e-9).any() else n_bars
        trig = n_bars
        if be_trigger_r > 0.0 and (fav >= be_trigger_r * s - 1e-9).any():
            trig = int(np.argmax(fav >= be_trigger_r * s - 1e-9))
        be_first = n_bars
        if trig + 1 < n_bars and (adverse[trig + 1 :] >= -be_buffer - 1e-9).any():
            be_first = trig + 1 + int(np.argmax(adverse[trig + 1 :] >= -be_buffer - 1e-9))
        if first < n_bars and first <= trig:  # the initial stop, before breakeven took over
            stop_bar, missed = first, -1.0
        elif be_first < n_bars:  # back to entry after breakeven: exits at the buffer
            stop_bar, missed = be_first, be_buffer / s
        else:  # no stop: marked at the day-close price
            stop_bar, missed = n_bars, d * (cl[b - 1] - entry) / s
        reach = fav[stop_bar - 1] if stop_bar else 0.0
        got = far[i][far[i] <= reach + 1e-9]
        # In hindsight a trade that reaches no level is the ordinary loss or day-close exit.
        for c, level in (
            ("near", far[i][0]),
            ("far", far[i][-1]),
            ("best", got[-1] if len(got) else far[i][0]),
        ):
            won = level <= reach + 1e-9
            out[f"{c}_rr"][i] = level / s if won or c != "best" else np.nan
            out[f"{c}_won"][i] = float(won)
            out[f"{c}_gross"][i] = level / s if won else missed
            bar = int(np.searchsorted(fav, level - 1e-9)) if won else min(stop_bar, n_bars - 1)
            out[f"{c}_exit"][i] = a + bar
    return out


def trade_rule_outcomes(
    orders: pd.DataFrame,
    features_path: Path,
    bars: pd.DataFrame,
    cfg: DictConfig,
    settings: TradeIdeaSettings,
) -> pd.DataFrame:
    """One row per replayed signal with its stop, target choices and R under the configured stop rule.

    Args:
        orders: Replay order table.
        features_path: Feature file with the context columns.
        bars: M1 bars for the stop and exit simulation.
        cfg: Resolved configuration.
        settings: Trade-idea settings.

    Returns:
        One row per signal, with its stop, target choices and R.

    Raises:
        ValueError: If the configured minimum reward:risk is not 1R.
        AssertionError: If a signal's stop from the order differs from the stop menu.
    """
    strategy = strategy_from_cfg(cfg)[0]
    if strategy.min_reward_risk != 1.0:
        raise ValueError(
            f"the trade-idea report assumes a minimum reward:risk of 1R, config has {strategy.min_reward_risk}"
        )
    min_stop = configured_min_sl_points(cfg)
    buffer = float(cfg.env.get("sl_buffer_pts", 0.0))
    be_trigger_r = float(cfg.env.eod_risk.get("breakeven_trigger_r", 0.0))
    be_buffer = float(cfg.env.eod_risk.get("breakeven_buffer_pts", 0.0))
    htf = tuple(str(t) for t in cfg.risk.get("target_timeframes", ["M5", "M15", "H1"]))
    point = (
        float(cfg.env.cost_model.point_size)
        if "cost_model" in cfg.env
        else float(cfg.data.get("point_size", 0.01))
    )

    o = replayed_market_trades(orders, settings)
    n = len(o)
    side = np.sign(o.direction.to_numpy(float)).astype(int)
    wall = pd.DatetimeIndex(o.wall)
    day = wall.normalize()
    minute = (wall.hour * 60 + wall.minute).to_numpy()
    years = wall.year.to_numpy()
    # Round-trip cost in points, recovered from the replay's gross and net results.
    g0, n0 = o.gross_r.to_numpy(float), o.net_1_r.to_numpy(float)
    cost = o.stop_points.to_numpy(float) * (g0 - n0) / (1.0 + n0 / 2.0)

    bidx = pd.DatetimeIndex(bars.index).tz_convert("UTC")
    bt = bidx.to_numpy(dtype="datetime64[ns]").view("i8")
    op, hi, lo, cl = (bars[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    _, atr15 = pattern_context(bidx, bars["high"], bars["low"], bars["close"])

    feature_names = pq.ParquetFile(features_path).schema.names
    keep = [
        c
        for c in feature_names
        if not c.startswith("entry_idea")
        and (c.startswith("po3_") or not c.endswith(("_ns", "_ms")))
    ]
    frame = pq.read_table(features_path, columns=keep).to_pandas()
    if "datetime" in frame.columns:
        frame = frame.set_index("datetime")
    frame = frame.select_dtypes(include=[np.number, bool])
    ft = pd.DatetimeIndex(frame.index).tz_convert("UTC").to_numpy(dtype="datetime64[ns]").view("i8")
    matrix = frame.to_numpy(np.float64)
    col = {name: j for j, name in enumerate(frame.columns)}
    # The product's cap on target distance: what recent sessions actually travelled.
    reach_cap = max_tp_distance(
        bars,
        pd.Series(matrix[:, col["atr_5"]], index=frame.index).reindex(bars.index),
        session_tz=str(cfg.session.get("tz", "America/Chicago")),
        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
    ).to_numpy(float)
    del frame

    stamp = pd.DatetimeIndex(o.dec).to_numpy(dtype="datetime64[ns]").view("i8")
    row_at = np.searchsorted(ft, stamp, side="right") - 1
    bar_at = np.searchsorted(bt, stamp, side="right") - 1
    entry_at = bar_at + 1
    atr = atr15[np.clip(bar_at, 0, len(bt) - 1)]

    def utc_ns(local: pd.DatetimeIndex) -> NDArray[Any]:
        """Convert wall-clock times to UTC nanoseconds since the epoch.

        Ambiguous times become NaT before conversion, and nonexistent times shift forward.

        Args:
            local: Naive wall-clock timestamps in the settings' wall-clock time zone.

        Returns:
            Integer UTC nanoseconds for each timestamp.
        """
        localized = local.tz_localize(
            settings.wall_clock_tz, ambiguous="NaT", nonexistent="shift_forward"
        ).tz_convert("UTC")
        return np.asarray(localized.to_numpy(dtype="datetime64[ns]").view("i8"))

    close_minutes = hhmm(settings.day_close)
    close_at = np.searchsorted(bt, utc_ns(day + pd.Timedelta(minutes=close_minutes)), side="right")
    stop = np.full(n, np.nan)
    zoned = np.zeros(n, dtype=bool)
    stop_name, near_name = (np.full(n, "", dtype=object) for _ in range(2))
    targets: list[NDArray[Any]] = [np.array([])] * n
    near_level = np.full(n, np.nan)
    gap_cache: dict[str, dict[str, NDArray[Any]]] = {}
    tf_bars: dict[str, pd.DataFrame] = {}
    max_stop_atr = settings.max_stop_atr
    min_stop_atr = settings.min_stop_atr

    def gap_table(tf: str) -> dict[str, NDArray[Any]]:
        """Every 3-bar gap on a timeframe's own bars, with the middle candle and the candle close that made it known.

        Args:
            tf: Timeframe whose own bars supply the gaps.

        Returns:
            The gap table for tf, with middle-candle bounds and the candle close that made each gap known.
        """
        if tf not in gap_cache:
            if not tf_bars:
                tf_bars.update(run_pipeline(cfg)[str(cfg.data.primary)])
            b = tf_bars[tf].sort_index()
            b = b[~b.index.duplicated(keep="last")]
            h, low = b.high.to_numpy(float), b.low.to_numpy(float)
            minutes = {"M": 1, "H": 60, "D": 1440}[tf[0]] * int(tf[1:])
            close = (
                pd.DatetimeIndex(b.index)
                .tz_convert("UTC")
                .to_numpy(dtype="datetime64[ns]")
                .view("i8")
                + minutes * 60 * 10**9
            )
            k = np.arange(2, len(b))
            bull, bear = (
                low[k] > h[k - 2],
                h[k] < low[k - 2],
            )  # bullish: low above the bar two back; bearish: mirror
            keep_gap = bull | bear
            gap_cache[tf] = {
                "close": close[k][keep_gap],
                "lo": np.where(bull, h[k - 2], h[k])[keep_gap],
                "hi": np.where(bull, low[k], low[k - 2])[keep_gap],
                "mid_low": low[k - 1][keep_gap],
                "mid_high": h[k - 1][keep_gap],
            }
        return gap_cache[tf]

    def gap_candles(
        tf: str, stamp_ns: int, low_edge: float, high_edge: float
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Middle-candle lows and highs of the recent gaps on tf whose range is this zone, known before the decision.

        Args:
            tf: Timeframe to search.
            stamp_ns: Decision time in UTC nanoseconds; only gaps known by then count.
            low_edge: Lower edge of the zone.
            high_edge: Upper edge of the zone.

        Returns:
            Middle-candle lows and highs of the matching gaps, as two arrays.
        """
        g = gap_table(tf)
        end = int(np.searchsorted(g["close"], stamp_ns, side="right"))
        s = max(0, end - 400)
        m = (np.abs(g["lo"][s:end] - low_edge) < point / 2) & (
            np.abs(g["hi"][s:end] - high_edge) < point / 2
        )
        return g["mid_low"][s:end][m], g["mid_high"][s:end][m]

    for i in range(n):
        a, d = int(entry_at[i]), side[i]
        if row_at[i] < 0 or a >= len(op):
            continue
        row = FeatureRow(matrix[row_at[i]], col, int(ft[row_at[i]] // 1_000_000))
        tf = str(o.source_timeframe.iat[i])
        setup = SimpleNamespace(idea=str(o.setup_family.iat[i]), setup_timeframe=tf)
        own = row.get("atr_points" if tf == "M1" else f"{tf}_atr_points", np.nan)
        own_ok = bool(np.isfinite(own))
        floor = max(min_stop, min_stop_atr * own if own_ok else np.inf)
        ceiling = max_stop_atr * own if own_ok else 0.0
        # The swing stop of every signal, also of those with no target (the product's own rule).
        zone = setup_zone_bounds(row, setup.idea, tf, d)
        zoned[i] = zone is not None
        if settings.stop_rule != "swing" and zone is not None and setup.idea in GAP_IDEAS:
            # The nearest candidate beyond entry, then the same floor, cap and targets as every other rule.
            prices: list[float] = []
            for z in zone_contexts(
                row, [setup.idea], {setup.idea: [tf]}, "long" if d > 0 else "short"
            ):
                if settings.stop_rule == "zone_edge":
                    prices.append(z["low"] if d > 0 else z["high"])
                else:
                    mid_low, mid_high = gap_candles(tf, int(stamp[i]), z["low"], z["high"])
                    prices.extend(mid_low if d > 0 else mid_high)
            beyond_entry = [p for p in prices if (p < op[a] if d > 0 else p > op[a])]
            if not beyond_entry:
                continue  # no candle or zone edge beyond entry: no trade
            price = max(beyond_entry) if d > 0 else min(beyond_entry)
            dist = abs(op[a] - price)
            if dist < floor or dist > ceiling:
                continue  # too close to pay for its cost, or wider than the cap: no trade
            stop_name[i], stop[i] = settings.stop_rule, dist
            menu_levels = target_menu(
                direction=d,
                entry_price=float(op[a]),
                row=row,
                stop_dist=dist,
                max_tp_distance=float(reach_cap[bar_at[i]]),
                htf=htf,
                price_increment=point,
                min_timeframe=tf,
                include_projections=False,
            )
            menu_levels = sorted(menu_levels, key=lambda item: abs(item[1] - op[a]))
            targets[i] = np.array([abs(item[1] - op[a]) for item in menu_levels], float)
            if len(menu_levels):
                near_name[i], near_level[i] = (
                    str(menu_levels[0][0]),
                    float(menu_levels[0][1]),
                )
            continue
        menu = dict(
            strategy=strategy,
            direction=d,
            entry_price=op[a],
            row=row,
            min_dist=floor,
            buffer=stop_buffer(buffer),
            manipulation=manipulation_state(row),
            price_increment=point,
        )
        if zone is None:
            stops, _ = stop_menu(**menu, htf=htf, min_timeframe=tf)
            stops = [s for s in stops if "swing" in s[0] or "sweep" in s[0]] or stops
        else:
            stops, audit = stop_menu(**menu, htf=("M1", *(x for x in htf if x != "M1")))
            stops = [s for s in stops if _beyond_zone(s[0], s[1], zone, d)]
            if any(
                item["reason"] == "below_min_distance"
                and _beyond_zone(str(item["name"]), float(item["stop_price"]), zone, d)
                for item in audit
            ):
                stops = []  # the nearest swing is too close to pay for its cost: no trade
        stops = [s for s in stops[:1] if s[2] <= ceiling]
        if not stops:
            continue
        stop_name[i], _, stop[i] = stops[0]
        geo = place_strategy_order(
            strategy,
            direction=d,
            entry_price=op[a],
            feat_row=row,
            min_dist=floor,
            sl_fraction=1.0,
            tp_fraction=0.0,
            exit_mode="structural",
            buffer_pts=buffer,
            max_tp_distance=float(reach_cap[bar_at[i]]),
            htf=htf,
            entry_timeframe_floor=tf,
            price_increment=point,
            trade_setup=setup,
        )
        if not geo.rejected:
            if abs(abs(op[a] - geo.sl_price) - stop[i]) >= 1e-6:
                raise AssertionError(f"signal {i}: stop from the order differs from the stop menu")
            targets[i] = np.array([abs(item[1] - op[a]) for item in geo.tp_menu])
            near_name[i], near_level[i] = str(geo.tp_menu[0][0]), float(geo.tp_menu[0][1])

    bars_arrays = (op, hi, lo, cl)
    breakeven = (be_trigger_r, be_buffer)
    result = o[["dec", "setup_family", "source_timeframe", "direction"]].copy()
    result["stop_points"], result["stop_name"] = stop, stop_name
    result["zoned"] = zoned
    result["any_level"] = [len(t) > 0 for t in targets]
    result["n_targets"] = [len(t) for t in targets]
    result["real_level"], result["real_name"] = near_level, near_name
    result["cost_r"], result["cost_points"] = cost / stop, cost
    own_out = _outcome_arrays(entry_at, close_at, stop, targets, side, bars_arrays, breakeven)
    for name, values in own_out.items():
        result[name] = values
    for c in CHOICES:
        result[f"{c}_net"] = (result[f"{c}_gross"] * stop - cost) / (stop + cost / 2.0)

    rng = np.random.default_rng(settings.random_seed)
    ratio = [t / atr[i] for i, t in enumerate(targets)]
    draws: dict[str, list[NDArray[Any]]] = {}
    for _ in range(settings.random_entry_draws):
        other = day.to_numpy().copy()
        for year in np.unique(years):
            other[years == year] = rng.choice(
                day[years == year].unique().to_numpy(), size=int((years == year).sum())
            )
        other_days = pd.DatetimeIndex(other)
        at = np.searchsorted(
            bt, utc_ns(other_days + pd.to_timedelta(minute, unit="min")), side="right"
        )
        end = np.searchsorted(
            bt, utc_ns(other_days + pd.Timedelta(minutes=close_minutes)), side="right"
        )
        scale = atr15[np.clip(at - 1, 0, len(bt) - 1)]
        drawn = _outcome_arrays(
            at,
            end,
            stop / atr * scale,
            [r * scale[i] for i, r in enumerate(ratio)],
            side,
            bars_arrays,
            breakeven,
        )
        for name, values in drawn.items():
            if not name.endswith("_exit"):
                draws.setdefault(name, []).append(values)
    for name, parts in draws.items():
        stacked = np.vstack(parts)
        seen = (~np.isnan(stacked)).sum(axis=0)
        result[f"rnd_{name}"] = np.where(
            seen > 0, np.nansum(stacked, axis=0) / np.maximum(seen, 1), np.nan
        )
    return result


def load_and_run(
    orders_path: Path, features_path: Path, cfg: DictConfig, settings: TradeIdeaSettings
) -> pd.DataFrame:
    """The outcome table for a replay file, the feature file and the resolved config.

    Args:
        orders_path: Replay order parquet file.
        features_path: Feature file with the context columns.
        cfg: Resolved configuration.
        settings: Trade-idea settings.

    Returns:
        The outcome table for the replay.
    """
    bars = load_m1_bars(cfg, settings)
    return trade_rule_outcomes(pd.read_parquet(orders_path), features_path, bars, cfg, settings)
