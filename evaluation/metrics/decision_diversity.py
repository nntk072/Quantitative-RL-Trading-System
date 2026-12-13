"""Decoded trade-decision diversity.

Raw action spread and the selected market reference are different objects.
This module reads open rows only. It does not change the reward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

_CONDITIONERS: tuple[str, ...] = (
    "strategy",
    "session",
    "manipulation",
    "volatility_regime",
    "trend_regime",
    "direction",
    "primary_idea",
    "primary_setup_timeframe",
)
_RR_PCTS: tuple[int, ...] = (10, 25, 50, 75, 90, 95)


@dataclass(frozen=True)
class DiversityThresholds:
    """Printed warnings. None of these enter the reward."""

    sl_top_share: float = 0.80
    tp_top_share: float = 0.80
    rr_p75: float = 1.25
    ema_lo: float = 0.02
    ema_hi: float = 0.98
    action_std: float = 0.05
    min_prior_trades: int = 50
    min_prior_sl_choices: int = 30
    min_prior_tp_choices: int = 30
    min_prior_direction_choices: int = 30
    rank_edge: float = 0.05
    direction_min_share: float = 0.90
    min_prior_risk_steps: int = 1000
    risk_u_max: float = 0.05


def thresholds_from_mapping(raw: dict[str, Any] | None) -> DiversityThresholds:
    """Build thresholds from ``training.dashboard.diversity``.

    Args:
        raw: Key-value data used for the raw.

    Returns:
        Diversity thresholds built from the configured mapping, with defaults for missing keys.
    """
    base = DiversityThresholds()
    if not raw:
        return base
    values = {field: raw[field] for field in base.__dataclass_fields__ if field in raw}
    return DiversityThresholds(**values)


def reference_family(name: object) -> str:
    """Coarse family of a level name. A joined name uses its first piece.

    An ``M5_`` / ``M15_`` / ``H1_`` prefix is ``htf``, so a higher-timeframe
    swing is not counted as the M1 swing.

    Args:
        name: Setup-family name, possibly with a reference prefix.

    Returns:
        Setup-family name with any reference prefix removed.
    """
    text = "" if name is None or (isinstance(name, float) and np.isnan(name)) else str(name)
    head = text.split("|", 1)[0].strip().lower()
    if not head or head == "ema_21":
        return ""
    for prefix in ("h1_", "m15_", "m5_"):
        if head.startswith(prefix):
            return "htf"
    if "sweep" in head:
        return "sweep"
    if "fvg" in head:
        return "fvg"
    if head.startswith("dev_") or head == "dev":
        return "deviation"
    if "prev_week" in head:
        return "prev_week"
    if "prev_day" in head:
        return "prev_day"
    if head.startswith("asian") or head.startswith("london"):
        return "session"
    if "swing" in head:
        return "swing"
    return head


def candidate_rank(index: object, count: object) -> float:
    """Ordinal place of a choice in ``[0, 1]``. One candidate has rank 0.

    A missing index, including an EMA exit, is NaN.

    Args:
        index: Candidate slot index.
        count: Number of candidate slots.

    Returns:
        Rank of the candidate slot ``index`` among ``count`` slots, or NaN when either is missing.
    """
    try:
        idx = float(index)  # type: ignore[arg-type]
        n = float(count)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(idx) or not np.isfinite(n) or idx < 0.0 or n <= 0.0:
        return float("nan")
    if n <= 1.0:
        return 0.0
    return float(idx) / (n - 1.0)


def shannon_entropy(labels: pd.Series) -> float:
    """Entropy in nats. A single label has entropy 0.

    Args:
        labels: Label per trade, as strings.

    Returns:
        Shannon entropy of the label distribution in nats.
    """
    clean = labels.astype(str)
    clean = clean[clean.ne("") & clean.ne("nan")]
    if clean.empty:
        return float("nan")
    prob = clean.value_counts(normalize=True).to_numpy(dtype=float)
    return float(-np.sum(prob * np.log(prob)))


@dataclass
class DiversityReport:
    """Shares, quantiles, and the terminal text for one set of opens."""

    text: str
    warnings: list[str]
    sl_shares: pd.Series
    tp_shares: pd.Series
    exit_shares: pd.Series
    joint: pd.DataFrame
    rr: pd.Series
    opens: pd.DataFrame
    by_conditioner: dict[str, pd.DataFrame]


def diversity_report(
    trades: pd.DataFrame,
    thresholds: DiversityThresholds | None = None,
) -> DiversityReport:
    """Summarize open rows. Empty input still returns a report.

    Args:
        trades: Trade table, one row per trade.
        thresholds: Diversity thresholds. ``None`` uses the defaults.

    Returns:
        Diversity report with the SL, TP and exit shares, rank statistics, joint tables and warnings.
    """
    limits = thresholds or DiversityThresholds()
    opens = _opens(trades)
    if opens.empty:
        text = "TRADE DECISION DIVERSITY\nno strategy opens\n"
        return DiversityReport(
            text,
            [],
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.DataFrame(),
            pd.Series(dtype=float),
            opens,
            {},
        )
    frame = opens.copy()
    frame["sl_family"] = _label(frame, "sl_ref").map(reference_family)
    frame["tp_family"] = _label(frame, "tp_ref").map(reference_family)
    frame["sl_rank"] = _ranks(frame, "sl_index", "n_sl")
    frame["tp_rank"] = _ranks(frame, "tp_index", "n_tp")
    if "exit_mode" in frame.columns:
        structural = frame["exit_mode"].astype(str).ne("ema_21")
    else:
        structural = pd.Series(True, index=frame.index)
    tp_labels = frame.loc[structural, "tp_family"]
    sl_shares = _shares(frame["sl_family"])
    tp_shares = _shares(tp_labels)
    exit_shares = _exit_shares(frame)
    joint = _joint(frame.loc[structural])
    if "planned_rr" in frame.columns:
        rr = pd.to_numeric(frame.loc[structural, "planned_rr"], errors="coerce")
    else:
        rr = pd.Series(dtype=float)
    rr = rr.dropna()
    grouped = {
        name: _conditional_counts(frame, name) for name in _CONDITIONERS if name in frame.columns
    }
    warnings = _warnings(frame, sl_shares, tp_shares, exit_shares, rr, limits)
    text = _format(frame, sl_shares, tp_shares, exit_shares, rr, warnings, grouped)
    return DiversityReport(
        text, warnings, sl_shares, tp_shares, exit_shares, joint, rr, frame, grouped
    )


def format_diversity_text(
    trades: pd.DataFrame,
    thresholds: DiversityThresholds | None = None,
) -> str:
    """Terminal block for one trade log.

    Args:
        trades: Trade table, one row per trade.
        thresholds: Diversity thresholds. ``None`` uses the defaults.

    Returns:
        Plain-text diversity report for ``trades``.
    """
    return diversity_report(trades, thresholds).text


def active_prior_names(
    trades: pd.DataFrame,
    thresholds: DiversityThresholds | None = None,
) -> set[str]:
    """Names whose interval of opens is a recognized collapse.

    Family share never activates a name. Intensity and risk are never returned.
    Rank evidence uses only rows with a real menu (``n >= 2``).

    Args:
        trades: Trade table, one row per trade.
        thresholds: Diversity thresholds. ``None`` uses the defaults.

    Returns:
        Names of the priors whose open interval shows a recognised collapse.
    """
    limits = thresholds or DiversityThresholds()
    opens = _opens(trades)
    names: set[str] = set()
    if opens.empty:
        return names
    if _stop_prior(opens, limits):
        names.add("stop")
    if _target_prior(opens, limits):
        names.add("target")
    if len(opens) >= int(limits.min_prior_trades) and _exit_collapsed(opens, limits):
        names.add("exit")
    if _direction_prior(opens, limits):
        names.add("direction")
    return names


def risk_mean_collapsed(
    mean_u: float,
    n: int,
    thresholds: DiversityThresholds | None = None,
) -> bool:
    """True when the risk coordinate is parked at or below the entry floor.

    ``mean_u`` is the unit-interval risk action over the training interval,
    not an open-trade sample. A mean of 0.5 is the neutral Gaussian and stays off.

    Args:
        mean_u: Numeric value used for the mean u.
        n: Numeric value used for the n.
        thresholds: Diversity thresholds. ``None`` uses the defaults.

    Returns:
        Whether the mean risk action is at or below the entry floor, given enough training steps.
    """
    limits = thresholds or DiversityThresholds()
    if int(n) < int(limits.min_prior_risk_steps):
        return False
    if not np.isfinite(mean_u):
        return False
    return float(mean_u) <= float(limits.risk_u_max)


def choice_rank_median(trades: pd.DataFrame, side: str) -> float:
    """Median rank on multi-candidate rows. EMA exits are left out of target.

    Args:
        trades: Trade table, one row per trade.
        side: Which rank to take: ``'sl'`` for the stop or ``'tp'`` for the target.

    Returns:
        Median rank of the chosen candidate for ``side``, or NaN when no trade has a rank.

    Raises:
        ValueError: If ``side`` is neither ``'sl'`` nor ``'tp'``.
    """
    opens = _opens(trades)
    if side == "sl":
        rows = _choice_rows(opens, "n_sl")
        ranks = _ranks(rows, "sl_index", "n_sl")
    elif side == "tp":
        rows = _choice_rows(opens, "n_tp", _structural_mask(opens))
        ranks = _ranks(rows, "tp_index", "n_tp")
    else:
        raise ValueError(f"unknown rank side {side}")
    finite = [rank for rank in ranks if np.isfinite(rank)]
    if not finite:
        return float("nan")
    return float(np.median(finite))


def _label(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return the label column as strings, with missing values left blank.

    Args:
        frame: Table of rows with the columns this helper reads.
        column: Name of the column to read.

    Returns:
        Label column as strings, with missing values replaced by an empty string.
    """
    if column not in frame.columns:
        return pd.Series("", index=frame.index)
    return frame[column]


def _ranks(frame: pd.DataFrame, index_name: str, count_name: str) -> list[float]:
    """Return the candidate ranks of the rows that have both an index and a count.

    Args:
        frame: Table of rows with the columns this helper reads.
        index_name: Name of the index column.
        count_name: Name of the count column.

    Returns:
        Candidate ranks for the rows that have both an index and a count, as floats.
    """
    idx = frame[index_name] if index_name in frame.columns else pd.Series(np.nan, index=frame.index)
    count = (
        frame[count_name] if count_name in frame.columns else pd.Series(np.nan, index=frame.index)
    )
    return [candidate_rank(a, b) for a, b in zip(idx.tolist(), count.tolist(), strict=False)]


def _opens(trades: pd.DataFrame) -> pd.DataFrame:
    """Return the entry-decision rows, one per open, with their labels.

    Args:
        trades: Trade table, one row per trade.

    Returns:
        Rows of the entry decisions, one per open, with the SL and TP labels attached.
    """
    if trades.empty or "sl_ref" not in trades.columns:
        return pd.DataFrame()
    if "type" in trades.columns:
        return trades.loc[trades["type"].astype(str).eq("open")].copy()
    return trades.copy()


def _shares(labels: pd.Series) -> pd.Series:
    """Return the share of each non-empty label, summing to one.

    Args:
        labels: Label per trade, as strings.

    Returns:
        Share of each non-empty label, summing to one.
    """
    clean = labels.astype(str)
    clean = clean[clean.ne("") & clean.ne("nan")]
    if clean.empty:
        return pd.Series(dtype=float)
    return clean.value_counts(normalize=True).sort_values(ascending=False)


def _exit_shares(frame: pd.DataFrame) -> pd.Series:
    """Return the share of trades per exit mode.

    Args:
        frame: Table of rows with the columns this helper reads.

    Returns:
        Share of trades per exit mode, summing to one.
    """
    if "exit_mode" not in frame.columns:
        return pd.Series(dtype=float)
    labels = frame["exit_mode"].astype(str)
    labels = labels[labels.ne("") & labels.ne("nan")]
    if labels.empty:
        return pd.Series(dtype=float)
    return labels.value_counts(normalize=True).sort_values(ascending=False)


def _structural_mask(frame: pd.DataFrame) -> pd.Series:
    """Return the mask of rows that carry a structural stop or target.

    Args:
        frame: Table of rows with the columns this helper reads.

    Returns:
        Boolean mask of the rows that carry a structural stop or target.
    """
    if "exit_mode" not in frame.columns:
        return pd.Series(True, index=frame.index)
    return frame["exit_mode"].astype(str).ne("ema_21")


def _choice_rows(
    frame: pd.DataFrame,
    count_name: str,
    extra: pd.Series | None = None,
) -> pd.DataFrame:
    """Rows with a real menu. ``n == 1`` is not a collapse.

    Args:
        frame: Table of rows with the columns this helper reads.
        count_name: Name of the count column.
        extra: Extra values to add to the range.

    Returns:
        Count table of the chosen candidates, one row per level.
    """
    if frame.empty or count_name not in frame.columns:
        return frame.iloc[0:0]
    counts = pd.to_numeric(frame[count_name], errors="coerce")
    mask = counts.ge(2)
    if extra is not None:
        mask = mask & extra.reindex(frame.index).fillna(False)
    return frame.loc[mask]


def _std_below(frame: pd.DataFrame, column: str, limit: float) -> bool:
    """Return whether the standard deviation of ``column`` is below ``limit``.

    Args:
        frame: Table of rows with the columns this helper reads.
        column: Name of the column to read.
        limit: Numeric value used for the limit.

    Returns:
        Whether the standard deviation of ``column`` is below ``limit``, given at least two values.
    """
    if column not in frame.columns or frame.empty:
        return False
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    if values.size < 2:
        return False
    return float(values.std(ddof=0)) < float(limit)


def _rank_parked(frame: pd.DataFrame, index_name: str, count_name: str, edge: float) -> bool:
    """Return whether the candidate ranks are concentrated at one end of the scale.

    Args:
        frame: Table of rows with the columns this helper reads.
        index_name: Name of the index column.
        count_name: Name of the count column.
        edge: Numeric value used for the edge.

    Returns:
        Whether the candidate ranks are concentrated at one end of the scale.
    """
    ranks = np.asarray(_ranks(frame, index_name, count_name), dtype=float)
    finite = ranks[np.isfinite(ranks)]
    if finite.size == 0:
        return False
    median = float(np.median(finite))
    return median <= float(edge) or median >= 1.0 - float(edge)


def _stop_prior(opens: pd.DataFrame, limits: DiversityThresholds) -> bool:
    """Stop prior.

    Args:
        opens: Table of trade opens with the stop, target and exit labels.
        limits: Diversity thresholds to test against.

    Returns:
        Whether the stop choices collapse onto one prior.
    """
    rows = _choice_rows(opens, "n_sl")
    if len(rows) < int(limits.min_prior_sl_choices):
        return False
    return _std_below(rows, "stop_u", limits.action_std) or _rank_parked(
        rows, "sl_index", "n_sl", limits.rank_edge
    )


def _target_prior(opens: pd.DataFrame, limits: DiversityThresholds) -> bool:
    """Return whether the target choices collapse onto one prior.

    Args:
        opens: Table of trade opens with the stop, target and exit labels.
        limits: Diversity thresholds to test against.

    Returns:
        Whether the target choices collapse onto one prior.
    """
    rows = _choice_rows(opens, "n_tp", _structural_mask(opens))
    if len(rows) < int(limits.min_prior_tp_choices):
        return False
    return _std_below(rows, "target_u", limits.action_std) or _rank_parked(
        rows, "tp_index", "n_tp", limits.rank_edge
    )


def _exit_collapsed(opens: pd.DataFrame, limits: DiversityThresholds) -> bool:
    """Same band as the printed EXIT COLLAPSE warning.

    Args:
        opens: Table of trade opens with the stop, target and exit labels.
        limits: Diversity thresholds to test against.

    Returns:
        Whether the exit-mode choices collapse onto one mode.
    """
    shares = _exit_shares(opens)
    if shares.empty:
        return False
    if "ema_21" in shares.index:
        ema = float(shares["ema_21"])
        return ema < float(limits.ema_lo) or ema > float(limits.ema_hi)
    return float(shares.iloc[0]) > float(limits.ema_hi)


def _direction_prior(opens: pd.DataFrame, limits: DiversityThresholds) -> bool:
    """Return whether the direction choices collapse onto one prior.

    Args:
        opens: Table of trade opens with the stop, target and exit labels.
        limits: Diversity thresholds to test against.

    Returns:
        Whether the direction choices collapse onto one prior.
    """
    if "direction" not in opens.columns or len(opens) < int(limits.min_prior_trades):
        return False
    dirs = pd.to_numeric(opens["direction"], errors="coerce")
    nonflat = dirs[dirs.notna() & dirs.ne(0)]
    if len(nonflat) < int(limits.min_prior_direction_choices):
        return False
    long = int((nonflat > 0).sum())
    short = int((nonflat < 0).sum())
    total = long + short
    if total <= 0:
        return False
    return max(long, short) / total >= float(limits.direction_min_share)


def _joint(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the joint count table of the SL and TP families.

    Args:
        frame: Table of rows with the columns this helper reads.

    Returns:
        Joint count table of the SL and TP families.
    """
    if frame.empty:
        return pd.DataFrame()
    sl = frame["sl_family"].astype(str)
    tp = frame["tp_family"].astype(str)
    keep = sl.ne("") & tp.ne("") & sl.ne("nan") & tp.ne("nan")
    if not bool(keep.any()):
        return pd.DataFrame()
    return pd.crosstab(sl[keep], tp[keep])


def _conditional_counts(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return the count table of ``column`` levels within each setup family.

    Args:
        frame: Table of rows with the columns this helper reads.
        column: Name of the column to read.

    Returns:
        Count table of ``column`` levels conditioned on the setup family.
    """
    group = frame[column]
    if group is None:
        return pd.DataFrame()
    labels = group.astype(str)
    keep = labels.ne("") & labels.ne("nan") & frame["sl_family"].astype(str).ne("")
    if not bool(keep.any()):
        return pd.DataFrame()
    return pd.crosstab(labels[keep], frame.loc[keep, "sl_family"])


def _warnings(
    frame: pd.DataFrame,
    sl_shares: pd.Series,
    tp_shares: pd.Series,
    exit_shares: pd.Series,
    rr: pd.Series,
    limits: DiversityThresholds,
) -> list[str]:
    """Return the warning messages for every diversity limit the trades breach.

    Args:
        frame: Table of rows with the columns this helper reads.
        sl_shares: Share of trades per stop-loss family.
        tp_shares: Share of trades per take-profit family.
        exit_shares: Share of trades per exit mode.
        rr: Reward:risk ratio per trade.
        limits: Diversity thresholds to test against.

    Returns:
        Warning messages for every diversity limit that the trades breach.
    """
    found: list[str] = []
    if not sl_shares.empty and float(sl_shares.iloc[0]) > limits.sl_top_share:
        found.append(
            f"SL COLLAPSE  top {sl_shares.index[0]} {100.0 * float(sl_shares.iloc[0]):.0f}%"
        )
    if not tp_shares.empty and float(tp_shares.iloc[0]) > limits.tp_top_share:
        found.append(
            f"TP COLLAPSE  top {tp_shares.index[0]} {100.0 * float(tp_shares.iloc[0]):.0f}%"
        )
    if not rr.empty:
        p75 = float(np.quantile(rr.to_numpy(dtype=float), 0.75))
        if p75 < limits.rr_p75:
            found.append(f"RR COLLAPSE  P75 {p75:.2f}")
    if not exit_shares.empty and "ema_21" in exit_shares.index:
        ema = float(exit_shares["ema_21"])
        if ema < limits.ema_lo or ema > limits.ema_hi:
            found.append(f"EXIT COLLAPSE  ema_21 {100.0 * ema:.1f}%")
    elif not exit_shares.empty and float(exit_shares.iloc[0]) > limits.ema_hi:
        found.append(
            f"EXIT COLLAPSE  {exit_shares.index[0]} {100.0 * float(exit_shares.iloc[0]):.1f}%"
        )
    for column, label in (("stop_u", "stop_u"), ("target_u", "target_u")):
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.size >= 2 and float(values.std(ddof=0)) < limits.action_std:
            found.append(f"ACTION COLLAPSE  {label} std {float(values.std(ddof=0)):.3f}")
    return found


def _format(
    frame: pd.DataFrame,
    sl_shares: pd.Series,
    tp_shares: pd.Series,
    exit_shares: pd.Series,
    rr: pd.Series,
    warnings: list[str],
    grouped: dict[str, pd.DataFrame],
) -> str:
    """Return the full diversity report text.

    Args:
        frame: Table of rows with the columns this helper reads.
        sl_shares: Share of trades per stop-loss family.
        tp_shares: Share of trades per take-profit family.
        exit_shares: Share of trades per exit mode.
        rr: Reward:risk ratio per trade.
        warnings: Warning messages to print.
        grouped: Per-conditioner count tables keyed by name.

    Returns:
        Formatted diversity report text.
    """
    lines = ["TRADE DECISION DIVERSITY", _block("SL", frame["sl_family"], sl_shares)]
    if "exit_mode" in frame.columns:
        structural = frame["exit_mode"].astype(str).ne("ema_21")
    else:
        structural = pd.Series(True, index=frame.index)
    lines.append(_block("TP", frame.loc[structural, "tp_family"], tp_shares))
    exit_line = "Exit:"
    if exit_shares.empty:
        exit_line += "  n/a"
    else:
        exit_line += "  " + "  ".join(
            f"{name} {100.0 * float(share):.0f}%" for name, share in exit_shares.items()
        )
    lines.append(exit_line)
    lines.append("Planned RR:  " + _rr_text(rr))
    lines.append("SL rank:  " + _rank_text(frame["sl_rank"]))
    lines.append("TP rank:  " + _rank_text(frame.loc[structural, "tp_rank"]))
    if "stop_u" in frame.columns:
        stop_u = pd.to_numeric(frame["stop_u"], errors="coerce")
        lines.append(
            f"stop_u std {float(stop_u.std(ddof=0)) if stop_u.notna().sum() else float('nan'):.3f}"
            f"  unique sl families {int(frame['sl_family'].replace('', np.nan).nunique(dropna=True))}"
        )
    for name, table in grouped.items():
        if table.empty or len(table.index) < 1:
            continue
        lines.append(f"by {name}:")
        for level, row in table.iterrows():
            total = float(row.sum())
            if total <= 0.0:
                continue
            top = row.sort_values(ascending=False).head(4)
            bits = "  ".join(
                f"{col} {100.0 * float(value) / total:.0f}%" for col, value in top.items() if value
            )
            lines.append(f"  {level}  {bits}")
    for warning in warnings:
        lines.append(f"WARNING  {warning}")
    return "\n".join(lines) + "\n"


def _block(title: str, labels: pd.Series, shares: pd.Series) -> str:
    """Return a titled text block listing each label with its share.

    Args:
        title: Plot or section title.
        labels: Label per trade, as strings.
        shares: Share of trades per label.

    Returns:
        Titled text block listing each label with its share.
    """
    clean = labels.astype(str)
    clean = clean[clean.ne("") & clean.ne("nan")]
    entropy = shannon_entropy(clean)
    effective = float(np.exp(entropy)) if np.isfinite(entropy) else float("nan")
    top = float(shares.iloc[0]) if not shares.empty else float("nan")
    listed = "  ".join(f"{name} {100.0 * float(share):.0f}%" for name, share in shares.items())
    return (
        f"{title}:  unique {clean.nunique()}  effective {effective:.2f}  "
        f"entropy {entropy:.2f}  top {100.0 * top:.0f}%  {listed}"
    )


def _rr_text(rr: pd.Series) -> str:
    """Return the reward:risk percentiles as one line of text.

    Args:
        rr: Reward:risk ratio per trade.

    Returns:
        Text summary of the reward:risk percentiles.
    """
    if rr.empty:
        return "n/a"
    values = rr.to_numpy(dtype=float)
    parts = [f"P{pct} {float(np.quantile(values, pct / 100.0)):.2f}" for pct in _RR_PCTS]
    return "  ".join(parts)


def _rank_text(ranks: pd.Series) -> str:
    """Return the candidate-rank percentiles as one line of text.

    Args:
        ranks: Candidate-rank values.

    Returns:
        Text summary of the candidate-rank percentiles.
    """
    values = pd.to_numeric(ranks, errors="coerce").dropna()
    if values.empty:
        return "n/a"
    arr = values.to_numpy(dtype=float)
    return f"median {float(np.median(arr)):.2f}  P90 {float(np.quantile(arr, 0.90)):.2f}"
