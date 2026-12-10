"""Validate frozen study pre-registration records and locked-window selection logs.

A design record states the question, hypotheses, factors, controls, metrics,
seeds and folds, budget, selection windows, reporting window, and inference
rules before any outcome is inspected. The validator fails closed and reports
every violation at once. It does not run a study and does not read data.

The exposed report period is an explicit argument. Research callers pass the
window frozen by ``training.configuration.research_protocol``. A selection-purpose
data use that overlaps it is refused, and a design cannot label that period as
untouched.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from evaluation.metrics.inference import (
    BLOCK_LENGTH_METHODS,
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_RNG_SEED,
    SIGN_FLIP_EXACT_MAX_PAIRS,
    SIGN_FLIP_MONTE_CARLO_DRAWS,
    predeclared_block_length,
)
from evaluation.metrics.matched_comparison import INTERVENTION_FIELDS, MATCH_FIELDS

DESIGN_SCHEMA = "qrl.study_design.v1"
MIN_SELECTION_SEEDS = 6
ALWAYS_NO_TRADE_CONTROL = "always_no_trade_v1"
COMPARISON_UNIT = "full_path_equivalents_per_environment"
MIN_FULL_PATHS_PER_ENVIRONMENT = 2.0
EXPOSED_ROLE = "exposed_report_only"
LOCKED_ROLE = "locked_final"
REPORTING_ROLES = frozenset({EXPOSED_ROLE, LOCKED_ROLE, "development_report"})
SELECTION_ROLES = frozenset({"training", "validation"})
SELECTION_PURPOSES = frozenset({"fit", "select", "calibrate", "diagnose"})
REPORT_PURPOSE = "report"
DATA_USE_PURPOSES = SELECTION_PURPOSES | {REPORT_PURPOSE}
MULTIPLICITY_METHODS = frozenset({"none_single_primary", "holm", "benjamini_hochberg"})
DIRECTIONS = frozenset({"greater", "less", "two_sided"})
FOLD_SCHEMES = frozenset({"none", "purged_walk_forward"})
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class DesignValidationError(ValueError):
    """Raised with every violation found in a pre-registration record."""

    def __init__(self, violations: Sequence[str]) -> None:
        """Store the violation list and build the message.

        Args:
            violations: Human-readable violations, in discovery order.
        """
        self.violations: tuple[str, ...] = tuple(violations)
        super().__init__("invalid study design: " + "; ".join(self.violations))


class LockedWindowSelectionError(ValueError):
    """Raised when a selection-purpose data use overlaps the exposed report period."""


@dataclass(frozen=True)
class DateWindow:
    """Inclusive calendar window with a declared role.

    Attributes:
        role: Declared role, for example ``training`` or ``exposed_report_only``.
        start: First date in the window.
        end: Last date in the window.
    """

    role: str
    start: date
    end: date

    def overlaps(self, other: DateWindow) -> bool:
        """Return whether two inclusive windows share at least one date.

        Args:
            other: Window to compare with.

        Returns:
            True when the windows intersect.
        """
        return self.start <= other.end and other.start <= self.end


@dataclass(frozen=True)
class ValidatedDesign:
    """A pre-registration record that passed every structural rule.

    Attributes:
        study_id: Study identifier from the catalog.
        design_sha256: SHA-256 of the canonical JSON of the record.
        alpha: Significance level for the declared primary test.
        primary_metric: Single primary metric name.
        secondary_metrics: Secondary metric names, all declared before outcomes.
        seeds: Declared independent seed identifiers.
        selection_windows: Training and validation windows used for selection.
        reporting_window: Declared reporting window with its exposure state.
    """

    study_id: str
    design_sha256: str
    alpha: float
    primary_metric: str
    secondary_metrics: tuple[str, ...]
    seeds: tuple[int, ...]
    selection_windows: tuple[DateWindow, ...]
    reporting_window: DateWindow


@dataclass(frozen=True)
class DataUseEvent:
    """One declared use of a time window by a pipeline stage.

    Attributes:
        event_id: Stable identifier of the use, for example a run or stage name.
        purpose: ``fit``, ``select``, ``calibrate``, ``diagnose``, or ``report``.
        start: First date of the window read by the stage.
        end: Last date of the window read by the stage.
    """

    event_id: str
    purpose: str
    start: date
    end: date


@dataclass(frozen=True)
class SelectionLogEntry:
    """Logged data-use event with its exposure decision.

    Attributes:
        event_id: Identifier copied from the event.
        purpose: Declared purpose of the use.
        start: First date of the window.
        end: Last date of the window.
        overlaps_exposed: Whether the window intersects the exposed report period.
        allowed: Whether the use is permitted given its purpose.
    """

    event_id: str
    purpose: str
    start: date
    end: date
    overlaps_exposed: bool
    allowed: bool


@dataclass(frozen=True)
class SelectionLog:
    """Proof that no selection-purpose use touched the exposed report period.

    Attributes:
        exposed_window: Frozen exposed report period used for the check.
        entries: One entry per event, in input order.
        locked_window_excluded: True when no selection-purpose event overlapped it.
        log_sha256: SHA-256 of the canonical JSON of the entries.
    """

    exposed_window: DateWindow
    entries: tuple[SelectionLogEntry, ...]
    locked_window_excluded: bool
    log_sha256: str


def _canonical_sha256(payload: Any) -> str:
    """Return the SHA-256 of canonical JSON with sorted keys and no NaN.

    Args:
        payload: JSON-serialisable value.

    Returns:
        Lower-case hexadecimal digest.
    """
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Violations:
    """Collect validation messages so one call reports every problem."""

    def __init__(self) -> None:
        """Start with an empty violation list."""
        self.items: list[str] = []

    def add(self, message: str) -> None:
        """Record one violation.

        Args:
            message: Human-readable description of the violated rule.
        """
        self.items.append(message)


def _is_int(value: object) -> bool:
    """Return whether a value is an int that is not a boolean.

    Args:
        value: Candidate value.

    Returns:
        True for plain integers.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def _mapping(value: Any, name: str, out: _Violations) -> Mapping[str, Any]:
    """Return a mapping or record a violation and an empty mapping.

    Args:
        value: Candidate mapping.
        name: Field name for messages.
        out: Violation collector.

    Returns:
        The mapping, or an empty mapping when the value is not one.
    """
    if isinstance(value, Mapping):
        return value
    out.add(f"{name} must be a mapping")
    return {}


def _list(value: Any, name: str, out: _Violations) -> list[Any]:
    """Return a list or record a violation and an empty list.

    Args:
        value: Candidate list.
        name: Field name for messages.
        out: Violation collector.

    Returns:
        The list, or an empty list when the value is not one.
    """
    if isinstance(value, list):
        return value
    out.add(f"{name} must be a list")
    return []


def _date_field(value: Any, name: str, out: _Violations) -> date | None:
    """Parse an ISO calendar date string or record a violation.

    Args:
        value: Candidate ISO-8601 date string.
        name: Field name for messages.
        out: Violation collector.

    Returns:
        Parsed date, or None when invalid.
    """
    if not isinstance(value, str):
        out.add(f"{name} must be an ISO date string")
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        out.add(f"{name} must be an ISO date string")
        return None


def _window(raw: Any, role: str, name: str, out: _Violations) -> DateWindow | None:
    """Parse an inclusive window whose start does not follow its end.

    Args:
        raw: Mapping with ``start`` and ``end`` ISO dates.
        role: Role to attach to the window.
        name: Field name for messages.
        out: Violation collector.

    Returns:
        Parsed window, or None when a field is invalid.
    """
    mapping = _mapping(raw, name, out)
    start = _date_field(mapping.get("start"), f"{name}.start", out)
    end = _date_field(mapping.get("end"), f"{name}.end", out)
    if start is None or end is None:
        return None
    if start > end:
        out.add(f"{name} starts after it ends")
        return None
    return DateWindow(role, start, end)


def _validate_seeds(raw: Any, primary_test: bool, out: _Violations) -> tuple[int, ...]:
    """Validate the declared independent seed identifiers.

    Args:
        raw: Candidate list of integer seeds.
        primary_test: Whether a paired sign-flip primary test is declared.
        out: Violation collector.

    Returns:
        Validated seeds in declared order, or an empty tuple when invalid.
    """
    seeds = _list(raw, "units.seeds", out)
    if not all(_is_int(seed) and seed >= 0 for seed in seeds):
        out.add("units.seeds must be non-negative integers")
        return ()
    if len(set(seeds)) != len(seeds):
        out.add("units.seeds must be unique")
    if primary_test and len(seeds) < MIN_SELECTION_SEEDS:
        out.add(f"a paired primary test requires at least {MIN_SELECTION_SEEDS} seeds")
    return tuple(seeds)


def _validate_folds(
    raw: Any, reporting: DateWindow | None, exposed: DateWindow, out: _Violations
) -> list[DateWindow]:
    """Validate purged walk-forward folds for purge, embargo, and chronology.

    Args:
        raw: Fold block of the design record.
        reporting: Parsed reporting window, if valid.
        exposed: Frozen exposed report window.
        out: Violation collector.

    Returns:
        Test windows of all folds, in declared order.
    """
    folds = _mapping(raw, "folds", out)
    scheme = folds.get("scheme")
    if scheme not in FOLD_SCHEMES:
        out.add(f"folds.scheme must be one of {sorted(FOLD_SCHEMES)}")
        return []
    if scheme == "none":
        return []
    purge = folds.get("purge_bars")
    embargo = folds.get("embargo_bars")
    horizon = folds.get("label_horizon_bars")
    for key, value in (
        ("purge_bars", purge),
        ("embargo_bars", embargo),
        ("label_horizon_bars", horizon),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            out.add(f"folds.{key} must be a non-negative integer")
    if isinstance(purge, int) and isinstance(horizon, int) and purge < horizon:
        out.add("folds.purge_bars must include the label horizon")
    tests: list[DateWindow] = []
    previous_end: date | None = None
    for index, fold in enumerate(_list(folds.get("test_windows"), "folds.test_windows", out)):
        name = f"folds.test_windows[{index}]"
        item = _mapping(fold, name, out)
        train = _window(item.get("train"), "walk_forward_train", f"{name}.train", out)
        test = _window(item.get("test"), "walk_forward_test", f"{name}.test", out)
        if train is None or test is None:
            continue
        if not train.end < test.start:
            out.add(f"{name} training window must end before its test window starts")
        if previous_end is not None and not previous_end < test.start:
            out.add(f"{name} test window overlaps or precedes the previous test window")
        previous_end = test.end
        tests.append(test)
        if reporting is not None and test.overlaps(reporting):
            out.add(f"{name} test window overlaps the reporting window")
        if test.overlaps(exposed):
            out.add(f"{name} test window overlaps the frozen exposed report period")
    if not tests:
        out.add("purged_walk_forward requires at least one test window")
    return tests


def _validate_budget(raw: Any, out: _Violations) -> None:
    """Validate the compute budget declared in the design.

    Args:
        raw: Budget mapping.
        out: Violation collector.
    """
    budget = _mapping(raw, "budget", out)
    if budget.get("unit") != COMPARISON_UNIT:
        out.add(f"budget.unit must be {COMPARISON_UNIT}")
    full_paths = budget.get("full_path_equivalents_per_environment")
    if (
        isinstance(full_paths, bool)
        or not isinstance(full_paths, (int, float))
        or not math.isfinite(full_paths)
        or full_paths < MIN_FULL_PATHS_PER_ENVIRONMENT
    ):
        out.add(
            "budget.full_path_equivalents_per_environment must be at least "
            f"{MIN_FULL_PATHS_PER_ENVIRONMENT}"
        )
    n_envs = budget.get("n_envs")
    if isinstance(n_envs, bool) or not isinstance(n_envs, int) or n_envs < 1:
        out.add("budget.n_envs must be a positive integer")


def _validate_selection(
    raw: Any,
    reporting: DateWindow | None,
    exposed: DateWindow,
    out: _Violations,
) -> list[DateWindow]:
    """Validate training and validation windows against reporting and exposure.

    Args:
        raw: Selection block of the design record.
        reporting: Parsed reporting window, if valid.
        exposed: Frozen exposed report window.
        out: Violation collector.

    Returns:
        Parsed selection windows.
    """
    selection = _mapping(raw, "selection", out)
    windows: list[DateWindow] = []
    roles_seen: set[str] = set()
    for index, item in enumerate(_list(selection.get("windows"), "selection.windows", out)):
        name = f"selection.windows[{index}]"
        mapping = _mapping(item, name, out)
        role = mapping.get("role")
        if role not in SELECTION_ROLES:
            out.add(f"{name}.role must be one of {sorted(SELECTION_ROLES)}")
            continue
        window = _window(mapping, role, name, out)
        if window is None:
            continue
        roles_seen.add(role)
        windows.append(window)
    if roles_seen != SELECTION_ROLES:
        out.add("selection requires both training and validation windows")
    training = [w for w in windows if w.role == "training"]
    validation = [w for w in windows if w.role == "validation"]
    for left in training:
        for right in validation:
            if left.overlaps(right):
                out.add("training and validation windows must not overlap")
    for window in windows:
        if window.overlaps(exposed):
            out.add(f"selection window {window.role} overlaps the frozen exposed report period")
        if reporting is not None and window.overlaps(reporting):
            out.add(f"selection window {window.role} overlaps the reporting window")
    return windows


def _validate_reporting(raw: Any, out: _Violations, exposed: DateWindow) -> DateWindow | None:
    """Validate the reporting window and its exposure state.

    Args:
        raw: Reporting block of the design record.
        out: Violation collector.
        exposed: Frozen exposed report window.

    Returns:
        Parsed reporting window, or None when invalid.
    """
    block = _mapping(raw, "reporting_window", out)
    role = block.get("role")
    if role not in REPORTING_ROLES:
        out.add(f"reporting_window.role must be one of {sorted(REPORTING_ROLES)}")
        return None
    window = _window(block, role, "reporting_window", out)
    if window is None:
        return None
    if block.get("used_for_selection") is not False:
        out.add("reporting_window.used_for_selection must be false")
    if role == EXPOSED_ROLE:
        if (window.start, window.end) != (exposed.start, exposed.end):
            out.add("exposed_report_only must equal the frozen exposed report period")
        if block.get("selectable") is not False:
            out.add("exposed_report_only must not be selectable")
        if block.get("prior_exposure") is not True:
            out.add("exposed_report_only must record prior_exposure true")
    elif role == LOCKED_ROLE:
        if block.get("prior_exposure") is not False:
            out.add("locked_final requires prior_exposure false")
        attestation = block.get("untouched_attestation")
        if not isinstance(attestation, str) or not attestation.strip():
            out.add("locked_final requires a non-empty untouched_attestation")
    if window.overlaps(exposed) and role != EXPOSED_ROLE:
        out.add("a non-exposed reporting window must not overlap the frozen exposed period")
    return window


def _validate_inference(raw: Any, out: _Violations) -> tuple[float, bool]:
    """Validate the inference block and return alpha and the primary-test flag.

    Args:
        raw: Inference block of the design record.
        out: Violation collector.

    Returns:
        Declared alpha and whether the paired sign-flip primary test is used.
    """
    inference = _mapping(raw, "inference", out)
    alpha = inference.get("alpha")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        out.add("inference.alpha must be a number in (0, 1)")
        alpha = 0.05
    if inference.get("alternative") not in {"greater", "less", "two-sided"}:
        out.add("inference.alternative must be greater, less, or two-sided")
    test = inference.get("test")
    if test not in {"paired_sign_flip", "none"}:
        out.add("inference.test must be paired_sign_flip or none")
    primary_test = test == "paired_sign_flip"
    if primary_test:
        if inference.get("exact_max_pairs") != SIGN_FLIP_EXACT_MAX_PAIRS:
            out.add(f"inference.exact_max_pairs must be {SIGN_FLIP_EXACT_MAX_PAIRS}")
        if inference.get("monte_carlo_draws") != SIGN_FLIP_MONTE_CARLO_DRAWS:
            out.add(f"inference.monte_carlo_draws must be {SIGN_FLIP_MONTE_CARLO_DRAWS}")
        if inference.get("rng_seed") != DEFAULT_RNG_SEED:
            out.add(f"inference.rng_seed must be {DEFAULT_RNG_SEED} for the sign-flip test")
    bootstrap = _mapping(inference.get("bootstrap"), "inference.bootstrap", out)
    kind = bootstrap.get("kind")
    if kind == "paired_unit":
        draws = bootstrap.get("draws")
        if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
            out.add("inference.bootstrap.draws must be a positive integer")
        if primary_test and draws != DEFAULT_BOOTSTRAP_DRAWS:
            out.add(f"paired primary bootstrap requires {DEFAULT_BOOTSTRAP_DRAWS} draws")
        if not _is_int(bootstrap.get("rng_seed")):
            out.add("inference.bootstrap.rng_seed must be an integer")
    elif kind == "moving_block":
        method = bootstrap.get("block_length_method")
        if method not in BLOCK_LENGTH_METHODS:
            out.add(
                f"inference.bootstrap.block_length_method must be one of {list(BLOCK_LENGTH_METHODS)}"
            )
        elif method == "fixed":
            length = bootstrap.get("block_length")
            try:
                predeclared_block_length(2, method="fixed", fixed_length=length)
            except ValueError:
                out.add("fixed block_length must be a positive integer no larger than the sample")
        elif bootstrap.get("block_length") is not None:
            out.add("block_length must be null unless the fixed method is declared")
    else:
        out.add("inference.bootstrap.kind must be paired_unit or moving_block")
    multiplicity = _mapping(inference.get("multiplicity"), "inference.multiplicity", out)
    method = multiplicity.get("method")
    if method not in MULTIPLICITY_METHODS:
        out.add(f"inference.multiplicity.method must be one of {sorted(MULTIPLICITY_METHODS)}")
    return float(alpha), primary_test


def _validate_multiplicity(
    raw: Mapping[str, Any], primary: str, secondary: tuple[str, ...], out: _Violations
) -> None:
    """Validate the correction family against the metrics declared before outcomes.

    A design without a correction may test only its single primary metric. A
    corrected design must name a non-empty family drawn from declared metrics.

    Args:
        raw: Full design record.
        primary: Declared primary metric name, or empty when invalid.
        secondary: Declared secondary metric names.
        out: Violation collector.
    """
    inference = raw.get("inference")
    if not isinstance(inference, Mapping):
        return
    multiplicity = inference.get("multiplicity")
    if not isinstance(multiplicity, Mapping):
        return
    method = multiplicity.get("method")
    if method == "none_single_primary":
        if secondary:
            out.add("secondary metrics require a declared multiplicity family")
        return
    if method in {"holm", "benjamini_hochberg"}:
        family = multiplicity.get("family")
        declared = {primary, *secondary}
        if not isinstance(family, list) or not family:
            out.add("a corrected multiplicity method requires a non-empty family")
            return
        undeclared = sorted({str(name) for name in family} - declared)
        if undeclared:
            out.add(f"multiplicity family names undeclared metrics: {undeclared}")


def _validate_metrics(raw: Mapping[str, Any], out: _Violations) -> tuple[str, tuple[str, ...]]:
    """Validate the single primary metric and the declared secondary metrics.

    Args:
        raw: Full design record.
        out: Violation collector.

    Returns:
        Primary metric name and secondary metric names.
    """
    primary = _mapping(raw.get("primary_metric"), "primary_metric", out)
    primary_name = primary.get("name")
    if not isinstance(primary_name, str) or not primary_name.strip():
        out.add("primary_metric.name must be a non-empty string")
        primary_name = ""
    secondary_names: list[str] = []
    for index, item in enumerate(_list(raw.get("secondary_metrics", []), "secondary_metrics", out)):
        mapping = _mapping(item, f"secondary_metrics[{index}]", out)
        name = mapping.get("name")
        if not isinstance(name, str) or not name.strip():
            out.add(f"secondary_metrics[{index}].name must be a non-empty string")
            continue
        secondary_names.append(name)
    if len(set(secondary_names)) != len(secondary_names):
        out.add("secondary metric names must be unique")
    if primary_name in secondary_names:
        out.add("the primary metric must not also be a secondary metric")
    return primary_name, tuple(secondary_names)


def _validate_hypotheses_and_controls(
    raw: Mapping[str, Any], primary_test: bool, out: _Violations
) -> None:
    """Validate question, hypotheses, factors, and controls.

    Args:
        raw: Full design record.
        primary_test: Whether a paired sign-flip primary test is declared.
        out: Violation collector.
    """
    question = raw.get("question")
    if not isinstance(question, str) or not question.strip():
        out.add("question must be a non-empty string")
    hypotheses = _list(raw.get("hypotheses"), "hypotheses", out)
    ids: list[str] = []
    for index, item in enumerate(hypotheses):
        mapping = _mapping(item, f"hypotheses[{index}]", out)
        hid = mapping.get("id")
        if not isinstance(hid, str) or not hid.strip():
            out.add(f"hypotheses[{index}].id must be a non-empty string")
            continue
        ids.append(hid)
        if mapping.get("direction") not in DIRECTIONS:
            out.add(f"hypotheses[{index}].direction must be greater, less, or two_sided")
        statement = mapping.get("statement")
        if not isinstance(statement, str) or not statement.strip():
            out.add(f"hypotheses[{index}].statement must be a non-empty string")
    if not hypotheses:
        out.add("at least one hypothesis is required")
    if len(set(ids)) != len(ids):
        out.add("hypothesis identifiers must be unique")
    for index, item in enumerate(_list(raw.get("factors"), "factors", out)):
        mapping = _mapping(item, f"factors[{index}]", out)
        levels = mapping.get("levels")
        if not isinstance(levels, list) or len(levels) < 2:
            out.add(f"factors[{index}].levels must list at least two levels")
    controls = _list(raw.get("controls"), "controls", out)
    if not controls:
        out.add("at least one control arm must be declared")
    roles: dict[object, object] = {}
    for index, item in enumerate(controls):
        mapping = _mapping(item, f"controls[{index}]", out)
        roles[mapping.get("id")] = mapping.get("role")
    if primary_test and roles.get(ALWAYS_NO_TRADE_CONTROL) != "primary_comparator":
        out.add(f"a paired primary test requires {ALWAYS_NO_TRADE_CONTROL} as primary_comparator")


def _validate_matched_fields(raw: Mapping[str, Any], out: _Violations) -> None:
    """Validate that matched fields cover every shared condition except the intervention.

    Args:
        raw: Full design record.
        out: Violation collector.
    """
    intervention = raw.get("intervention_field")
    if intervention not in INTERVENTION_FIELDS:
        out.add(f"intervention_field must be one of {sorted(INTERVENTION_FIELDS)}")
        return
    matched = set(_list(raw.get("matched_fields"), "matched_fields", out))
    required = set(MATCH_FIELDS) - {intervention}
    missing = sorted(required - matched)
    if missing:
        out.add(f"matched_fields omit shared conditions: {missing}")


def _validate_attestation(raw: Mapping[str, Any], out: _Violations) -> None:
    """Validate the freeze attestation.

    Args:
        raw: Full design record.
        out: Violation collector.
    """
    attestation = _mapping(raw.get("attestation"), "attestation", out)
    if attestation.get("frozen_before_outcomes") is not True:
        out.add("attestation.frozen_before_outcomes must be true")
    if attestation.get("outcome_access_before_freeze") is not False:
        out.add("attestation.outcome_access_before_freeze must be false")


def validate_study_design(
    payload: Mapping[str, Any],
    *,
    exposed_window: DateWindow,
    known_study_ids: Collection[str] | None = None,
    expected_protocol_sha256: str | None = None,
) -> ValidatedDesign:
    """Validate a frozen pre-registration record and return its digest.

    Args:
        payload: Design record parsed from YAML or JSON with ISO date strings.
        exposed_window: Frozen exposed report window with role ``exposed_report_only``.
        known_study_ids: Catalog study identifiers the record may name.
        expected_protocol_sha256: Digest of the frozen research protocol, when required.

    Returns:
        Validated design with its canonical digest.

    Raises:
        DesignValidationError: When any structural or claim-rule check fails.
    """
    if exposed_window.role != EXPOSED_ROLE:
        raise ValueError("exposed_window must carry the exposed_report_only role")
    out = _Violations()
    if payload.get("schema") != DESIGN_SCHEMA:
        out.add(f"schema must be {DESIGN_SCHEMA}")
    study_id = payload.get("study_id")
    if not isinstance(study_id, str) or not study_id.strip():
        out.add("study_id must be a non-empty string")
        study_id = ""
    elif known_study_ids is not None and study_id not in known_study_ids:
        out.add(f"study_id {study_id!r} is not in the study catalog")
    protocol = payload.get("protocol_sha256")
    if expected_protocol_sha256 is not None and protocol != expected_protocol_sha256:
        out.add("protocol_sha256 does not match the frozen research protocol")
    if protocol is not None and (not isinstance(protocol, str) or not _SHA256.match(protocol)):
        out.add("protocol_sha256 must be a 64-character lowercase hexadecimal digest")
    exposed = exposed_window
    _validate_hypotheses_and_controls(payload, primary_test=_inference_is_primary(payload), out=out)
    primary_name, secondary = _validate_metrics(payload, out)
    alpha, primary_test = _validate_inference(payload.get("inference"), out)
    _validate_multiplicity(payload, primary_name, secondary, out)
    _validate_matched_fields(payload, out)
    _validate_budget(payload.get("budget"), out)
    units = _mapping(payload.get("units"), "units", out)
    seeds = _validate_seeds(units.get("seeds"), primary_test, out)
    reporting = _validate_reporting(payload.get("reporting_window"), out, exposed)
    selection = _validate_selection(payload.get("selection"), reporting, exposed, out)
    _validate_folds(payload.get("folds"), reporting, exposed, out)
    _validate_attestation(payload, out)
    try:
        digest = _canonical_sha256(payload)
    except (TypeError, ValueError) as error:
        out.add(f"record is not canonical JSON: {error}")
        digest = ""
    if out.items:
        raise DesignValidationError(out.items)
    if reporting is None:  # Unreachable after the violation check; keeps the type narrow.
        raise DesignValidationError(["reporting window is invalid"])
    return ValidatedDesign(
        study_id=study_id,
        design_sha256=digest,
        alpha=alpha,
        primary_metric=primary_name,
        secondary_metrics=secondary,
        seeds=seeds,
        selection_windows=tuple(selection),
        reporting_window=reporting,
    )


def _inference_is_primary(payload: Mapping[str, Any]) -> bool:
    """Return whether the record declares the paired sign-flip primary test.

    Args:
        payload: Design record.

    Returns:
        True when ``inference.test`` is ``paired_sign_flip``.
    """
    inference = payload.get("inference")
    return isinstance(inference, Mapping) and inference.get("test") == "paired_sign_flip"


def build_selection_log(
    events: Iterable[DataUseEvent],
    *,
    exposed_window: DateWindow,
) -> SelectionLog:
    """Log every data use and refuse any selection use of the exposed period.

    Args:
        events: Declared data uses in the order the pipeline performed them.
        exposed_window: Frozen exposed window to protect, with role ``exposed_report_only``.

    Returns:
        Selection log with one entry per event.

    Raises:
        LockedWindowSelectionError: When a non-report event overlaps the exposed window.
        ValueError: When a purpose is unknown or a window is inverted.
    """
    window = exposed_window
    if window.role != EXPOSED_ROLE:
        raise ValueError("exposed_window must carry the exposed_report_only role")
    entries: list[SelectionLogEntry] = []
    refused: list[str] = []
    for event in events:
        if event.purpose not in DATA_USE_PURPOSES:
            raise ValueError(f"unknown data-use purpose: {event.purpose!r}")
        if event.start > event.end:
            raise ValueError(f"data-use window {event.event_id} starts after it ends")
        probe = DateWindow("data_use", event.start, event.end)
        overlaps = probe.overlaps(window)
        allowed = not (overlaps and event.purpose != REPORT_PURPOSE)
        if not allowed:
            refused.append(event.event_id)
        entries.append(
            SelectionLogEntry(
                event_id=event.event_id,
                purpose=event.purpose,
                start=event.start,
                end=event.end,
                overlaps_exposed=overlaps,
                allowed=allowed,
            )
        )
    if refused:
        raise LockedWindowSelectionError(
            f"selection-purpose uses overlap the exposed report period: {sorted(refused)}"
        )
    rows = [
        {
            "event_id": entry.event_id,
            "purpose": entry.purpose,
            "start": entry.start.isoformat(),
            "end": entry.end.isoformat(),
            "overlaps_exposed": entry.overlaps_exposed,
            "allowed": entry.allowed,
        }
        for entry in entries
    ]
    return SelectionLog(
        exposed_window=window,
        entries=tuple(entries),
        locked_window_excluded=True,
        log_sha256=_canonical_sha256(rows),
    )


__all__ = [
    "DESIGN_SCHEMA",
    "EXPOSED_ROLE",
    "DataUseEvent",
    "DateWindow",
    "DesignValidationError",
    "LockedWindowSelectionError",
    "SelectionLog",
    "SelectionLogEntry",
    "ValidatedDesign",
    "build_selection_log",
    "validate_study_design",
]
