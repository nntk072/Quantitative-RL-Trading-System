"""Evaluation period roles and data-horizon policy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal, cast

EvaluationPeriodRole = Literal["development_validation", "final_report_only"]
_VALID_PERIOD_ROLES = {"development_validation", "final_report_only"}
_STAGE_SWITCHES = ("training", "validation", "testing")


def _evaluation_config(cfg: Any) -> Any:
    """Return the optional evaluation section from a mapping or config object.

    Args:
        cfg: Configuration mapping or object containing evaluation settings.

    Returns:
        Evaluation settings, or an empty mapping when absent.
    """
    if hasattr(cfg, "get"):
        return cfg.get("evaluation", {})
    return getattr(cfg, "evaluation", {})


def evaluation_period_role(cfg: Any) -> EvaluationPeriodRole:
    """Return the validated role assigned to the configured evaluation period.

    Args:
        cfg: Resolved configuration containing the evaluation settings.

    Returns:
        The configured development-validation or final-report-only role.

    Raises:
        ValueError: If the configured role is not supported.
    """
    evaluation = _evaluation_config(cfg)
    value = str(evaluation.get("period_role", "final_report_only"))
    if value not in _VALID_PERIOD_ROLES:
        raise ValueError(
            "evaluation.period_role must be 'development_validation' or 'final_report_only'"
        )
    return cast(EvaluationPeriodRole, value)


def evaluation_period_start(cfg: Any, *, testing_dataset_requested: bool = True) -> str | None:
    """Return the first decision date for the configured evaluation role.

    Development validation uses its own explicit start and end. Final report
    evaluation starts at ``data.split.test_start``. Development-only runs do
    not have an evaluation interval and return ``None``.

    Args:
        cfg: Resolved configuration containing evaluation and split boundaries.
        testing_dataset_requested: Whether the caller loads the testing dataset.

    Returns:
        Inclusive first decision date, or ``None`` for development-only runs.

    Raises:
        ValueError: If the test or development dates are missing or not ``YYYY-MM-DD``, or the
            development period is out of order with the training end or with its own end date.
    """
    evaluation = _evaluation_config(cfg)
    role = evaluation_period_role(cfg)
    if evaluation.get("development_only", False) is True:
        return None
    stages = evaluation_stages(cfg)
    if stages:
        return stages[0].start

    if role == "final_report_only":
        value = cfg.data.split.get("test_start")
        if not value:
            raise ValueError("data.split.test_start is required for evaluation chronology")
        try:
            parsed = date.fromisoformat(str(value))
        except ValueError:
            raise ValueError("data.split.test_start must use YYYY-MM-DD") from None
        if parsed.isoformat() != str(value):
            raise ValueError("data.split.test_start must use YYYY-MM-DD")
        return parsed.isoformat()

    start_value = evaluation.get("development_start")
    if not start_value:
        raise ValueError("evaluation.development_start is required for development validation")
    try:
        start = date.fromisoformat(str(start_value))
    except ValueError:
        raise ValueError("evaluation.development_start must use YYYY-MM-DD") from None
    if start.isoformat() != str(start_value):
        raise ValueError("evaluation.development_start must use YYYY-MM-DD")

    end_value = evaluation_input_end(cfg, testing_dataset_requested=testing_dataset_requested)
    if end_value is None:
        raise ValueError("evaluation.development_end is required for development validation")
    end = date.fromisoformat(end_value)
    train_end = date.fromisoformat(str(cfg.data.split.get("train_end")))
    if start <= train_end:
        raise ValueError("evaluation.development_start must follow data.split.train_end")
    if start > end:
        raise ValueError("evaluation.development_start must not follow evaluation.development_end")
    return start.isoformat()


def evaluation_input_end(cfg: Any, *, testing_dataset_requested: bool = True) -> str | None:
    """Return the last date a run may load for its declared evaluation role.

    Development validation is isolated from exposed report rows. The explicit
    development-only mode ends at the training boundary and remains supported
    for callers that intentionally skip all validation evaluation.

    Args:
        cfg: Resolved configuration containing evaluation and split boundaries.
        testing_dataset_requested: Whether the caller loads the testing dataset.

    Returns:
        Inclusive final loaded date, or ``None`` when the report interval is loaded.

    Raises:
        ValueError: If the role or any required chronology boundary is invalid.
    """
    evaluation = _evaluation_config(cfg)
    role = evaluation_period_role(cfg)

    def split_date(name: str) -> date:
        """Parse one required split boundary as a canonical ISO date.

        Args:
            name: Split boundary key to parse.

        Returns:
            Parsed calendar date.

        Raises:
            ValueError: If the boundary is absent or not canonical ISO format.
        """
        value = cfg.data.split.get(name)
        if not value:
            raise ValueError(f"data.split.{name} is required for evaluation chronology")
        try:
            parsed = date.fromisoformat(str(value))
        except ValueError:
            raise ValueError(f"data.split.{name} must use YYYY-MM-DD") from None
        if parsed.isoformat() != str(value):
            raise ValueError(f"data.split.{name} must use YYYY-MM-DD")
        return parsed

    train_end = split_date("train_end")
    test_start = split_date("test_start")
    test_end = split_date("test_end")
    if not train_end < test_start <= test_end:
        raise ValueError(
            "data.split.train_end must precede data.split.test_start, and "
            "test_start must not follow test_end"
        )

    if evaluation.get("development_only", False) is True:
        return train_end.isoformat()
    stages = evaluation_stages(cfg)
    if stages:
        loaded = (
            stages
            if testing_dataset_requested
            else [stage for stage in stages if stage.role != "final_report_only"]
        )
        return loaded[-1].end if loaded else train_end.isoformat()
    if role == "development_validation":
        development_end = evaluation.get("development_end")
        if not development_end:
            raise ValueError("evaluation.development_end is required for development validation")
        value = str(development_end)
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            raise ValueError("evaluation.development_end must use YYYY-MM-DD") from None
        if parsed.isoformat() != value:
            raise ValueError("evaluation.development_end must use YYYY-MM-DD")
        if parsed <= train_end:
            raise ValueError("evaluation.development_end must follow data.split.train_end")
        if parsed >= test_start:
            raise ValueError("evaluation.development_end must precede data.split.test_start")
        development_start = evaluation.get("development_start")
        if not development_start:
            raise ValueError("evaluation.development_start is required for development validation")
        try:
            start = date.fromisoformat(str(development_start))
        except ValueError:
            raise ValueError("evaluation.development_start must use YYYY-MM-DD") from None
        if start.isoformat() != str(development_start):
            raise ValueError("evaluation.development_start must use YYYY-MM-DD")
        if not train_end < start <= parsed:
            raise ValueError(
                "evaluation.development_start must follow data.split.train_end and "
                "not follow evaluation.development_end"
            )
        if testing_dataset_requested:
            datasets = cfg.data.get("datasets", {})
            testing = datasets.get("testing", {}) if hasattr(datasets, "get") else {}
            source_start = testing.get("start_date") if hasattr(testing, "get") else None
            if source_start:
                try:
                    source_start_date = date.fromisoformat(str(source_start))
                except ValueError:
                    raise ValueError(
                        "data.datasets.testing.start_date must use YYYY-MM-DD"
                    ) from None
                if source_start_date.isoformat() != str(source_start):
                    raise ValueError("data.datasets.testing.start_date must use YYYY-MM-DD")
                if source_start_date > start:
                    raise ValueError(
                        "data.datasets.testing.start_date must not follow "
                        "evaluation.development_start"
                    )
        return value
    return None


@dataclass(frozen=True)
class EvaluationStage:
    """One named evaluation window of a run, in chronological order.

    Attributes:
        name: Unique stage name used in output paths.
        role: The period role the stage's window is evaluated under.
        start: Inclusive first decision date, ``YYYY-MM-DD``.
        end: Inclusive last decision date, ``YYYY-MM-DD``.
    """

    name: str
    role: EvaluationPeriodRole
    start: str
    end: str


def _iso_date(value: Any, field: str) -> str:
    """Return ``value`` as a ``YYYY-MM-DD`` string, or raise.

    Args:
        value: Configured date value.
        field: Config path used in error messages.

    Returns:
        The canonical ISO date string.

    Raises:
        ValueError: If the value is not a ``YYYY-MM-DD`` date.
    """
    try:
        parsed = date.fromisoformat(str(value))
    except ValueError:
        raise ValueError(f"{field} must use YYYY-MM-DD") from None
    if parsed.isoformat() != str(value):
        raise ValueError(f"{field} must use YYYY-MM-DD")
    return parsed.isoformat()


def stage_switch_enabled(cfg: Any, switch: str) -> bool:
    """Return whether one ``evaluation.run_stages`` switch is on; unset switches are on.

    Args:
        cfg: Resolved configuration containing the evaluation settings.
        switch: ``"training"``, ``"validation"`` or ``"testing"``.

    Returns:
        ``True`` when the switch is enabled or not set.

    Raises:
        ValueError: If the switch name is unknown.
    """
    if switch not in _STAGE_SWITCHES:
        raise ValueError(f"unknown evaluation.run_stages switch: {switch}")
    run_stages = _evaluation_config(cfg).get("run_stages") or {}
    return bool(run_stages.get(switch, True))


def evaluation_stages(cfg: Any) -> tuple[EvaluationStage, ...]:
    """Return the validated ``evaluation.stages`` windows, or an empty tuple when unset.

    Stages must be chronological and non-overlapping. Development-validation stages must start
    after ``data.split.train_end``. At most one final-report-only stage is allowed, it must be
    last, and it must start at ``data.split.test_start``.

    Args:
        cfg: Resolved configuration with ``evaluation.stages`` and ``data.split``.

    Returns:
        The stages in configured order, or ``()`` when ``evaluation.stages`` is null.

    Raises:
        ValueError: If a stage is malformed, duplicated, out of order, overlapping, or
            inconsistent with the data split.
    """
    evaluation = _evaluation_config(cfg)
    raw = evaluation.get("stages")
    if raw is None:
        # shortcut: validation and testing windows come from the three data.split sections
        # (training, validation, testing) when evaluation.stages is unset; upgrade to a
        # list-of-stages config once overrides accept nested values.
        split = getattr(getattr(cfg, "data", None), "split", None)
        if split is None or split.get("validation_start") is None:
            return ()
        raw = [
            {
                "name": "validation",
                "role": "development_validation",
                "start": split.get("validation_start"),
                "end": split.get("validation_end"),
            },
            {
                "name": "testing",
                "role": "final_report_only",
                "start": split.get("test_start"),
                "end": split.get("test_end"),
            },
        ]
    split = cfg.data.split
    # OmegaConf yields ListConfig, which is a Sequence but not a list.
    if isinstance(raw, str) or not isinstance(raw, Sequence) or not raw:
        raise ValueError("evaluation.stages must be a non-empty list when set")
    train_end = _iso_date(split.get("train_end"), "data.split.train_end")
    test_start = _iso_date(split.get("test_start"), "data.split.test_start")

    stages: list[EvaluationStage] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        field = f"evaluation.stages[{index}]"
        if not all(key in item for key in ("name", "role", "start", "end")):
            raise ValueError(f"{field} needs name, role, start and end")
        name = str(item["name"])
        if not name or name in seen:
            raise ValueError(f"{field} name must be non-empty and unique")
        seen.add(name)
        role = str(item["role"])
        if role not in _VALID_PERIOD_ROLES:
            raise ValueError(f"{field} role must be development_validation or final_report_only")
        start = _iso_date(item["start"], f"{field}.start")
        end = _iso_date(item["end"], f"{field}.end")
        if start > end:
            raise ValueError(f"{field} start must not be after its end")
        stages.append(
            EvaluationStage(name=name, role=cast(EvaluationPeriodRole, role), start=start, end=end)
        )

    for position, stage in enumerate(stages):
        if stage.role == "development_validation" and stage.start <= train_end:
            raise ValueError(f"stage {stage.name} must start after data.split.train_end")
        if stage.role == "final_report_only":
            if stage.start != test_start:
                raise ValueError(f"stage {stage.name} must start at data.split.test_start")
            if position != len(stages) - 1:
                raise ValueError("the final_report_only stage must be the last stage")
        if position and stage.start <= stages[position - 1].end:
            raise ValueError(f"stage {stage.name} overlaps or precedes the previous stage")
    if sum(stage.role == "final_report_only" for stage in stages) > 1:
        raise ValueError("at most one final_report_only stage is allowed")
    # The one development_validation stage writes the validation/ folder; checked here so a
    # bad config fails before any training starts.
    if sum(stage.role == "development_validation" for stage in stages) > 1:
        raise ValueError("at most one development_validation stage is allowed")
    switch_by_role = {"development_validation": "validation", "final_report_only": "testing"}
    return tuple(stage for stage in stages if stage_switch_enabled(cfg, switch_by_role[stage.role]))


def validate_development_reanalysis(cfg: Any) -> None:
    """Require a development-only snapshot with no report stage loaded.

    Args:
        cfg: Resolved configuration used by the caller.
    """
    if evaluation_period_role(cfg) != "development_validation":
        raise ValueError("development reanalysis requires a development snapshot")
    if any(stage.role != "development_validation" for stage in evaluation_stages(cfg)):
        raise ValueError("development reanalysis cannot load report stages")
    start = evaluation_period_start(cfg)
    end = evaluation_input_end(cfg)
    split = cfg.data.split
    if (
        not start
        or not end
        or not (
            str(split.train_start)
            <= str(split.train_end)
            < start
            <= end
            < str(split.test_start)
            <= str(split.test_end)
        )
    ):
        raise ValueError("development reanalysis chronology differs")
