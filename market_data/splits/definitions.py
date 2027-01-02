"""Date-based bar/feature splitting with train-scoped normalization support."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

import pandas as pd

TimestampInput = str | datetime | pd.Timestamp


@dataclass(frozen=True, slots=True)
class ChronologicalRole:
    """Named half-open role window for chronological sample assignment."""

    name: str
    start: TimestampInput
    end: TimestampInput


@dataclass(frozen=True, slots=True)
class ResolvedChronologicalRole:
    """Role window with original boundary text and UTC-normalized boundaries."""

    name: str
    start_input: str
    end_input: str
    start_utc: pd.Timestamp
    end_utc: pd.Timestamp


@dataclass(frozen=True, slots=True)
class IntervalAssignment:
    """Disposition of one input sample, indexed in the caller's input order."""

    position: int
    decision_at_utc: pd.Timestamp
    outcome_end_at_utc: pd.Timestamp | None
    role: str | None
    status: str


@dataclass(frozen=True, slots=True)
class RoleSplitCounts:
    """Explicit inclusion and exclusion totals for a named role."""

    role: str
    included: int
    purged: int
    censored_unknown_end: int


@dataclass(frozen=True, slots=True)
class ChronologicalIntervalSplit:
    """Resolved split assignments and counts, suitable for manifest serialization."""

    roles: tuple[ResolvedChronologicalRole, ...]
    assignments: tuple[IntervalAssignment, ...]
    role_counts: tuple[RoleSplitCounts, ...]
    pre_context: int
    outside_window: int

    def to_manifest(self, *, sample_ids: Sequence[str] | None = None) -> dict[str, object]:
        """Serialize resolved boundaries, counts, and row dispositions.

        The payload ends with a ``content_sha256`` hash over its canonical JSON.

        Args:
            sample_ids: Optional stable identities aligned to assignments.

        Returns:
            JSON-compatible split manifest.

        Raises:
            ValueError: If ``sample_ids`` is given and does not hold one unique non-empty string per
                assignment.
        """
        if sample_ids is not None and (
            len(sample_ids) != len(self.assignments)
            or any(not isinstance(value, str) or not value.strip() for value in sample_ids)
            or len(set(sample_ids)) != len(sample_ids)
        ):
            raise ValueError("provide one unique non-empty sample ID per assignment")

        payload: dict[str, object] = {
            "schema_version": 1,
            "boundary_semantics": (
                "roles=[start,end); outcome end must be strictly before role end"
            ),
            "roles": [
                {
                    "name": role.name,
                    "start_input": role.start_input,
                    "end_input": role.end_input,
                    "start_utc": role.start_utc.isoformat(),
                    "end_utc": role.end_utc.isoformat(),
                    "counts": {
                        "included": counts.included,
                        "purged": counts.purged,
                        "censored_unknown_end": counts.censored_unknown_end,
                    },
                }
                for role, counts in zip(self.roles, self.role_counts, strict=True)
            ],
            "counts": {
                "total": len(self.assignments),
                "included": sum(count.included for count in self.role_counts),
                "purged": sum(count.purged for count in self.role_counts),
                "censored_unknown_end": sum(
                    count.censored_unknown_end for count in self.role_counts
                ),
                "pre_context": self.pre_context,
                "outside_window": self.outside_window,
            },
            "assignments": [
                {
                    "position": item.position,
                    "decision_at_utc": item.decision_at_utc.isoformat(),
                    "outcome_end_at_utc": (
                        item.outcome_end_at_utc.isoformat()
                        if item.outcome_end_at_utc is not None
                        else None
                    ),
                    "role": item.role,
                    "status": item.status,
                    **({"sample_id": sample_ids[item.position]} if sample_ids is not None else {}),
                }
                for item in self.assignments
            ],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        payload["content_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return payload


def _utc_timestamp(value: TimestampInput, field: str) -> pd.Timestamp:
    """Normalize a timezone-aware timestamp to UTC.

    Args:
        value: Timestamp to normalize.
        field: Input field name for validation errors.

    Returns:
        The timestamp converted to UTC.

    Raises:
        ValueError: If ``value`` cannot be parsed, is missing, or is timezone-naive.
    """
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a valid timezone-aware timestamp") from exc
    if pd.isna(result) or result.tzinfo is None:
        raise ValueError(f"{field} must be a valid timezone-aware timestamp")
    return result.tz_convert("UTC")


def split_chronological_intervals(
    decision_times: Sequence[TimestampInput],
    outcome_end_times: Sequence[TimestampInput | None],
    roles: Sequence[ChronologicalRole],
) -> ChronologicalIntervalSplit:
    """Assign samples to ordered half-open roles and purge outcome crossings.

    Decisions use ``[start, end)``. An outcome ending at or after the role end
    is purged; unknown ends are censored. Earlier rows are context; gaps and
    later rows are outside.

    Args:
        decision_times: Timezone-aware decision timestamps in input row order.
        outcome_end_times: Matching timezone-aware ends or None when unknown/censored.
        roles: Non-overlapping chronological windows in caller-specified order.

    Returns:
        Immutable assignments, resolved UTC boundaries, and exact counts.

    Raises:
        ValueError: If the two timestamp sequences differ in length, ``roles`` is empty, role names
            are blank or repeated, a role window is empty or overlaps the previous one, any
            timestamp
            is missing or timezone-naive, or an outcome ends before its decision.
    """
    if len(decision_times) != len(outcome_end_times):
        raise ValueError("decision_times and outcome_end_times must have equal lengths")
    if not roles:
        raise ValueError("at least one chronological role is required")

    resolved: list[ResolvedChronologicalRole] = []
    names: set[str] = set()
    previous_end: pd.Timestamp | None = None
    for input_role in roles:
        if not input_role.name.strip() or input_role.name in names:
            raise ValueError("role names must be non-empty and unique")
        start = _utc_timestamp(input_role.start, f"{input_role.name}.start")
        end = _utc_timestamp(input_role.end, f"{input_role.name}.end")
        if start >= end or (previous_end is not None and start < previous_end):
            raise ValueError("role windows must be non-empty and chronologically non-overlapping")
        resolved.append(
            ResolvedChronologicalRole(
                input_role.name, str(input_role.start), str(input_role.end), start, end
            )
        )
        names.add(input_role.name)
        previous_end = end

    assignments: list[IntervalAssignment] = []
    counts = {
        role.name: {"included": 0, "purged": 0, "censored_unknown_end": 0} for role in resolved
    }
    pre_context = outside_window = 0
    for position, (decision_input, outcome_input) in enumerate(
        zip(decision_times, outcome_end_times, strict=True)
    ):
        decision = _utc_timestamp(decision_input, f"decision_times[{position}]")
        outcome_end = (
            _utc_timestamp(outcome_input, f"outcome_end_times[{position}]")
            if outcome_input is not None
            else None
        )
        if outcome_end is not None and outcome_end < decision:
            raise ValueError(f"outcome_end_times[{position}] must not precede its decision")

        role = next(
            (window for window in resolved if window.start_utc <= decision < window.end_utc), None
        )
        if role is None:
            status = "pre_context" if decision < resolved[0].start_utc else "outside_window"
            pre_context += status == "pre_context"
            outside_window += status == "outside_window"
        elif outcome_end is None:
            status = "censored_unknown_end"
            counts[role.name][status] += 1
        elif outcome_end < role.end_utc:
            status = "included"
            counts[role.name][status] += 1
        else:
            status = "purged"
            counts[role.name][status] += 1
        assignments.append(
            IntervalAssignment(position, decision, outcome_end, role.name if role else None, status)
        )

    role_counts = tuple(
        RoleSplitCounts(
            role.name,
            counts[role.name]["included"],
            counts[role.name]["purged"],
            counts[role.name]["censored_unknown_end"],
        )
        for role in resolved
    )
    return ChronologicalIntervalSplit(
        tuple(resolved), tuple(assignments), role_counts, pre_context, outside_window
    )


def split_train_test(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    train_end: str,
    test_start: str,
    train_start: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split aligned bars + features into train (≤ *train_end*) and test (≥ *test_start*).

    Args:
        bars: Market bars indexed by timestamp.
        features: Feature rows aligned to the market bars' index.
        train_end: Last date included in the training set (inclusive, full day).
        test_start: First date included in the test set (inclusive, midnight).
        train_start: Optional first date exposed to the training environment. Earlier rows
            remain available for causal feature warmup but are not training rows.

    Returns:
        Tuple of ``train_bars``, ``test_bars``, ``train_features``, and
        ``test_features`` in that order.
    """
    common = bars.index.intersection(features.index)
    b = bars.loc[common]
    f = features.loc[common]

    tz = cast(pd.DatetimeIndex, b.index).tz

    train_end_ts = pd.Timestamp(train_end)
    test_start_ts = pd.Timestamp(test_start)

    if tz is not None:
        if train_end_ts.tzinfo is None:
            train_end_ts = train_end_ts.tz_localize(tz)
        else:
            train_end_ts = train_end_ts.tz_convert(tz)
        if test_start_ts.tzinfo is None:
            test_start_ts = test_start_ts.tz_localize(tz)
        else:
            test_start_ts = test_start_ts.tz_convert(tz)

    # Use the next local calendar midnight as an exclusive boundary. Subtracting
    # one second omitted subsecond rows and adding a fixed 24 hours crossed the
    # wrong local date on daylight-saving transitions.
    train_end_exclusive = train_end_ts.normalize() + pd.DateOffset(days=1)

    train_mask = b.index < train_end_exclusive
    if train_start is not None:
        train_start_ts = pd.Timestamp(train_start)
        if tz is not None:
            if train_start_ts.tzinfo is None:
                train_start_ts = train_start_ts.tz_localize(tz)
            else:
                train_start_ts = train_start_ts.tz_convert(tz)
        train_mask &= b.index >= train_start_ts
    test_mask = b.index >= test_start_ts

    return b[train_mask], b[test_mask], f[train_mask], f[test_mask]


def split_bars(
    bars: pd.DataFrame,
    train_end: str,
    test_start: str,
    train_start: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a single bar frame on the same date boundaries as ``split_train_test``.

    Args:
        bars: Market bars indexed by timestamp.
        train_end: Last date included in the training set (inclusive, full local calendar day).
        test_start: First date included in the test set (inclusive, midnight).
        train_start: Optional first date of the training set; earlier rows are excluded from both
            returned frames.

    Returns:
        ``(train_bars, test_bars)``.
    """
    train, test, _, _ = split_train_test(bars, bars, train_end, test_start, train_start)
    return train, test


def slice_window(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Return the rows of ``frame`` whose local calendar date lies in ``[start, end]``.

    Uses the same time-zone and exclusive-midnight conventions as ``split_train_test``, so a
    stage window and the split that feeds it agree on boundary rows.

    Args:
        frame: Bars or features indexed by timestamp.
        start: First included calendar date, ``YYYY-MM-DD``.
        end: Last included calendar date, ``YYYY-MM-DD``.

    Returns:
        The rows inside the window, in their original order.
    """
    tz = cast(pd.DatetimeIndex, frame.index).tz
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if tz is not None:
        start_ts = start_ts.tz_localize(tz) if start_ts.tzinfo is None else start_ts.tz_convert(tz)
        end_ts = end_ts.tz_localize(tz) if end_ts.tzinfo is None else end_ts.tz_convert(tz)
    end_exclusive = end_ts.normalize() + pd.DateOffset(days=1)
    return frame[(frame.index >= start_ts) & (frame.index < end_exclusive)]


def inclusive_date_exclusive_end(
    end_date: str, timezone: str | None, source_clock_model: str = "native"
) -> pd.Timestamp:
    """Return the next local midnight after an inclusive calendar date.

    Args:
        end_date: Inclusive calendar date to convert to an exclusive boundary.
        timezone: Optional timezone used to localize or convert the date.
        source_clock_model: Optional interpretation of the localized wall-clock date.

    Returns:
        Timestamp for midnight after ``end_date`` in the requested timezone.
    """
    boundary = pd.Timestamp(end_date)
    if timezone is not None:
        if boundary.tzinfo is None:
            boundary = boundary.tz_localize(timezone)
        else:
            boundary = boundary.tz_convert(timezone)
    boundary = boundary.normalize() + pd.DateOffset(days=1)
    if source_clock_model != "native":
        from market_data.transforms.sessions import session_reference_index

        boundary = session_reference_index(pd.DatetimeIndex([boundary]), source_clock_model)[0]
    return boundary


def get_split_config(cfg: Any) -> tuple[str, str]:
    """Extract *train_end* / *test_start* from the run configuration.

    Args:
        cfg: Run configuration; ``data.split.train_end`` and ``data.split.test_start`` are read.

    Returns:
        ``(train_end, test_start)`` as strings.

    Raises:
        AttributeError: If the configuration has no ``data.split`` section.
    """
    return str(cfg.data.split.train_end), str(cfg.data.split.test_start)


def get_exposed_window_config(cfg: Any) -> tuple[str, str]:
    """Return the inclusive exposed window ``(start, end)`` that is labeled report-only.

    The window starts at ``data.split.validation_start`` when it is set, otherwise at
    ``data.split.test_start``, and ends at ``data.split.test_end``. Rows inside it are already
    inspected and must not be used for selection.

    Args:
        cfg: Run configuration; ``data.split`` must define ``test_start`` and ``test_end``.

    Returns:
        ``(start, end)`` as inclusive ``YYYY-MM-DD`` strings.

    Raises:
        AttributeError: If the configuration has no ``data.split`` section.
    """
    split = cfg.data.split
    test_start = str(split.test_start)
    validation_start = split.get("validation_start")
    start = test_start if validation_start is None else min(str(validation_start), test_start)
    return start, str(split.test_end)


def get_train_start_config(cfg: Any) -> str | None:
    """Read the optional first train date without changing legacy split config.

    Args:
        cfg: Run configuration; ``data.split.train_start`` is read.

    Returns:
        The date as a string, or ``None`` when the key is missing, null, or blank.
    """
    try:
        value = cfg.data.split.train_start
    except Exception:
        return None
    return str(value) if value is not None and str(value).strip() else None


def get_training_window_config(cfg: Any) -> tuple[str, str]:
    """Return the inclusive training window ``(first_date, last_date)`` from the configuration.

    Args:
        cfg: Run configuration; ``data.split.train_start`` and ``data.split.train_end`` are read.

    Returns:
        ``(first_date, last_date)`` as ``YYYY-MM-DD`` strings. Exclusive ends are derived with
        ``inclusive_date_exclusive_end``.

    Raises:
        ValueError: If ``data.split.train_start`` is not set.
    """
    first = get_train_start_config(cfg)
    if first is None:
        raise ValueError("data.split.train_start must be set to name the training window")
    train_end, _ = get_split_config(cfg)
    return first, train_end


def make_train_mask(
    index: pd.DatetimeIndex,
    train_end: str,
    train_start: str | None = None,
) -> pd.Series:
    """Return a boolean mask for the inclusive configured training date range.

    ``train_end`` includes its whole local calendar day, measured up to the next local midnight.
    Naive boundaries are localized to the index timezone.

    Args:
        index: Bar timestamps, aligned with the returned mask.
        train_end: Last date of the training range, inclusive.
        train_start: Optional first date of the training range.

    Returns:
        Boolean series indexed by ``index``; ``True`` marks training rows.
    """
    tz = index.tz
    train_end_ts = pd.Timestamp(train_end)
    if tz is not None:
        if train_end_ts.tzinfo is None:
            train_end_ts = train_end_ts.tz_localize(tz)
        else:
            train_end_ts = train_end_ts.tz_convert(tz)
    # Match split_train_test: include the whole local calendar date without
    # imposing a one-second precision limit or assuming every date is 24 hours.
    train_end_exclusive = train_end_ts.normalize() + pd.DateOffset(days=1)
    mask = index < train_end_exclusive
    if train_start is not None:
        train_start_ts = pd.Timestamp(train_start)
        if tz is not None:
            if train_start_ts.tzinfo is None:
                train_start_ts = train_start_ts.tz_localize(tz)
            else:
                train_start_ts = train_start_ts.tz_convert(tz)
        mask &= index >= train_start_ts
    return pd.Series(mask, index=index)
