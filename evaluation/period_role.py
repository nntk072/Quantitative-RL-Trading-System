"""Evaluation period roles and data-horizon policy."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal, cast

EvaluationPeriodRole = Literal["development_validation", "final_report_only"]
_VALID_PERIOD_ROLES = {"development_validation", "final_report_only"}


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
