"""Behaviour identity for replays: compare replayed outcomes with recorded outcomes.

A replay is judged by what it does, not by the commit, config text, or file hashes that
produced it. The same window's recorded metrics are the reference; a replay whose metrics
match is behaviourally unchanged even when code revisions or config snapshots differ.
Callers report the verdict and continue; this module never raises on a difference.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BEHAVIOUR_KEYS: tuple[str, ...] = ("n_trades", "total_return_pct", "max_drawdown", "sharpe")
"""Metrics that define replay behaviour."""

BEHAVIOUR_EXACT_KEYS: frozenset[str] = frozenset({"n_trades"})
"""Counts that must match exactly; every other behaviour metric is a float."""

BEHAVIOUR_RELATIVE_TOLERANCE = 1e-3
"""Relative tolerance for float metrics: replays on other hardware or feature builds drift slightly."""

_SIGNIFICANT_DIGITS = 9


def _canonical(value: Any) -> Any:
    """Return a JSON-stable form of one metric value.

    Args:
        value: Metric value as recorded or computed; ``None`` means absent.

    Returns:
        Integers and strings unchanged, floats rounded to nine significant digits, and
        non-finite floats as their text.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    number = float(value)
    if not math.isfinite(number):
        return repr(number)
    return float(f"{number:.{_SIGNIFICANT_DIGITS}g}")


def behaviour_fingerprint(
    metrics: Mapping[str, Any], keys: tuple[str, ...] = BEHAVIOUR_KEYS
) -> str:
    """Hash the behaviour-defining metrics of one replay or recorded window.

    Args:
        metrics: Metric mapping, such as a recorded ``test_report_only`` or a replay result.
        keys: Metric names that define behaviour.

    Returns:
        SHA-256 hex digest of the canonical JSON form of ``keys``.
    """
    canonical = {key: _canonical(metrics.get(key)) for key in keys}
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BehaviourCheck:
    """Verdict of comparing one replay with its recorded reference.

    Attributes:
        status: ``"unchanged"`` when every behaviour metric matches, ``"changed"`` when any
            differs, and ``"no_reference"`` when no recorded outcome exists for the window.
        differences: Mapping from metric name to ``(recorded, replayed)`` for each mismatch.
        fingerprint: Behaviour fingerprint of the replayed metrics.
    """

    status: str
    differences: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    fingerprint: str = ""


def _behaviour_matches(key: str, recorded: Any, replayed: Any) -> bool:
    """Return whether one replayed metric matches its recorded value within tolerance.

    Args:
        key: Metric name; counts in ``BEHAVIOUR_EXACT_KEYS`` must be equal.
        recorded: Recorded value, or ``None`` when absent.
        replayed: Replayed value, or ``None`` when absent.

    Returns:
        True when the values are equal (counts) or within the relative tolerance (floats).
    """
    if key in BEHAVIOUR_EXACT_KEYS:
        return bool(_canonical(recorded) == _canonical(replayed))
    if recorded is None or replayed is None:
        return recorded is replayed
    left, right = float(recorded), float(replayed)
    if not (math.isfinite(left) and math.isfinite(right)):
        return repr(left) == repr(right)
    return math.isclose(left, right, rel_tol=BEHAVIOUR_RELATIVE_TOLERANCE, abs_tol=1e-12)


def compare_behaviour(
    reference: Mapping[str, Any] | None,
    observed: Mapping[str, Any],
    keys: tuple[str, ...] = BEHAVIOUR_KEYS,
) -> BehaviourCheck:
    """Compare replayed metrics with the recorded metrics of the same window.

    Args:
        reference: Recorded metrics for the window, or ``None`` when none were recorded.
        observed: Metrics produced by the replay.
        keys: Metric names that define behaviour.

    Returns:
        The verdict, with each differing metric and the replay's fingerprint.
    """
    fingerprint = behaviour_fingerprint(observed, keys)
    if reference is None:
        return BehaviourCheck(status="no_reference", fingerprint=fingerprint)
    differences: dict[str, tuple[Any, Any]] = {}
    for key in keys:
        if not _behaviour_matches(key, reference.get(key), observed.get(key)):
            differences[key] = (reference.get(key), observed.get(key))
    status = "changed" if differences else "unchanged"
    return BehaviourCheck(status=status, differences=differences, fingerprint=fingerprint)


RECORDED_STAGE_FILE = "evaluations/stages.json"
RECORDED_TEST_FILE = "evaluations/test_report_only.json"


@dataclass(frozen=True)
class RecordedOutcome:
    """One outcome a source run recorded for a scored window.

    Attributes:
        start: First scored date, ``YYYY-MM-DD``.
        end: Last scored date, ``YYYY-MM-DD``.
        role: Evaluation role recorded with the outcome.
        metrics: Behaviour metrics recorded for the window.
        source: Recorded file, with the stage name when the outcome is a stage.
    """

    start: str
    end: str
    role: str
    metrics: dict[str, Any]
    source: str


def recorded_windows_from_config(cfg: Any) -> dict[str, tuple[str, str]]:
    """Map each evaluation role to the scored window its configuration defines.

    Args:
        cfg: Source run configuration, read before any replay window override.

    Returns:
        ``{role: (start, end)}`` for the final-report window, and for the development window
        when the configuration defines one.
    """
    split = (cfg.get("data") or {}).get("split") or {}
    evaluation = cfg.get("evaluation") or {}
    windows: dict[str, tuple[str, str]] = {}
    if split.get("test_start") and split.get("test_end"):
        windows["final_report_only"] = (str(split["test_start"]), str(split["test_end"]))
    development_start = evaluation.get("development_start")
    development_end = evaluation.get("development_end")
    if development_start and development_end:
        windows["development_validation"] = (str(development_start), str(development_end))
    return windows


def recorded_outcomes(
    run_dir: Path, windows: Mapping[str, tuple[str, str]]
) -> list[RecordedOutcome]:
    """Read the outcomes a source run recorded, each with the window it scored.

    Args:
        run_dir: Source run directory.
        windows: Scored window per evaluation role, from ``recorded_windows_from_config``.

    Returns:
        Stage outcomes from ``evaluations/stages.json`` and the report outcome from
        ``evaluations/test_report_only.json``, for whichever of those files exist.
    """
    outcomes: list[RecordedOutcome] = []
    stages_path = run_dir / RECORDED_STAGE_FILE
    if stages_path.is_file():
        stages = json.loads(stages_path.read_text(encoding="utf-8")).get("stages", [])
        for stage in stages:
            outcomes.append(
                RecordedOutcome(
                    start=str(stage.get("start")),
                    end=str(stage.get("end")),
                    role=str(stage.get("role")),
                    metrics={key: stage.get(key) for key in BEHAVIOUR_KEYS},
                    source=f"{RECORDED_STAGE_FILE}:{stage.get('name')}",
                )
            )
    report_path = run_dir / RECORDED_TEST_FILE
    if report_path.is_file():
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        role = str(payload.get("role"))
        window = windows.get(role)
        if window is not None:
            outcomes.append(
                RecordedOutcome(
                    start=window[0],
                    end=window[1],
                    role=role,
                    metrics=dict(payload.get("metrics", {})),
                    source=RECORDED_TEST_FILE,
                )
            )
    return outcomes


def select_reference(
    outcomes: Sequence[RecordedOutcome], start: str, end: str
) -> RecordedOutcome | None:
    """Return the recorded outcome whose scored window is exactly ``start..end``.

    Args:
        outcomes: Recorded outcomes from ``recorded_outcomes``.
        start: Replay window start, ``YYYY-MM-DD``.
        end: Replay window end, ``YYYY-MM-DD``.

    Returns:
        The first outcome for that window, or ``None`` when no recorded window matches.
    """
    for outcome in outcomes:
        if outcome.start == start and outcome.end == end:
            return outcome
    return None


def verdict_record(
    check: BehaviourCheck,
    reference: RecordedOutcome | None,
    window: tuple[str, str] | None,
) -> dict[str, Any]:
    """Describe one behaviour verdict as a JSON-ready record for the replay manifest.

    Args:
        check: Verdict from ``compare_behaviour``.
        reference: Recorded outcome that was compared, or ``None``.
        window: Replay window ``(start, end)``, or ``None`` when unknown.

    Returns:
        Record with the status, window, reference source, differences, and fingerprint.
    """
    return {
        "schema_version": "reanalysis_behaviour_identity.v1",
        "status": check.status,
        "window": list(window) if window is not None else None,
        "reference_source": reference.source if reference is not None else None,
        "reference_role": reference.role if reference is not None else None,
        "differences": {
            key: {"recorded": recorded, "replayed": replayed}
            for key, (recorded, replayed) in check.differences.items()
        },
        "fingerprint": check.fingerprint,
    }
