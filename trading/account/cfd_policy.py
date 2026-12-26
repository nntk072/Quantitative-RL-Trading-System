"""Versioned, evidence-gated CFD prop-firm policy profiles."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from enum import StrEnum
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class CfdPolicyState(StrEnum):
    """Lifecycle state of a firm rule profile."""

    DRAFT = "draft"
    APPROVED = "approved"
    RETIRED = "retired"


class AutomationPermission(StrEnum):
    """Firm's reviewed allowance for automated strategy use."""

    UNKNOWN = "unknown"
    ALLOWED = "allowed"
    PROHIBITED = "prohibited"
    CONDITIONAL = "conditional"


def _required_text(values: object, key: str) -> str:
    """Return one nonempty string from a policy mapping.

    Args:
        values: Policy mapping expected to contain the requested field.
        key: Field name to read.

    Returns:
        The configured nonempty string.
    """
    if not isinstance(values, Mapping):
        raise ValueError("CFD firm policy entry must be a mapping")
    value = values.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"CFD policy {key} must be a nonempty string")
    return value


@dataclass(frozen=True, slots=True)
class CfdFirmPolicyProfile:
    """Store exact firm-program constraints with their source and review interval.

    Draft profiles may omit program-specific limits. An approved profile must
    name the exact program, jurisdiction and platform and include reviewed
    primary-source evidence and every risk control used by the runtime.
    """

    policy_id: str
    firm_id: str
    version: int
    state: CfdPolicyState = CfdPolicyState.DRAFT
    program_id: str | None = None
    jurisdiction: str | None = None
    platform: str | None = None
    source_url: str | None = None
    source_sha256: str | None = None
    reviewed_at_ns: int | None = None
    effective_from_ns: int | None = None
    review_due_ns: int | None = None
    daily_loss_fraction: Decimal | None = None
    maximum_loss_fraction: Decimal | None = None
    daily_loss_basis: str | None = None
    maximum_loss_basis: str | None = None
    daily_reset_timezone: str | None = None
    daily_reset_time: str | None = None
    automation_permission: AutomationPermission = AutomationPermission.UNKNOWN
    automation_conditions: tuple[str, ...] = ()
    max_server_requests_per_day: int | None = None
    schema_version: str = "cfd-firm-policy-v1"

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> CfdFirmPolicyProfile:
        """Parse one versioned policy from canonical YAML configuration.

        Args:
            values: Policy fields from ``broker_providers.cfd_policy_profiles``.

        Returns:
            Validated immutable policy profile.
        """
        allowed = {
            "policy_id",
            "firm_id",
            "version",
            "state",
            "program_id",
            "jurisdiction",
            "platform",
            "source_url",
            "source_sha256",
            "reviewed_at_ns",
            "effective_from_ns",
            "review_due_ns",
            "daily_loss_fraction",
            "maximum_loss_fraction",
            "daily_loss_basis",
            "maximum_loss_basis",
            "daily_reset_timezone",
            "daily_reset_time",
            "automation_permission",
            "automation_conditions",
            "max_server_requests_per_day",
            "schema_version",
        }
        if set(values) - allowed:
            raise ValueError("CFD firm policy contains unsupported fields")
        try:
            conditions = values.get("automation_conditions", ())
            if not isinstance(conditions, (tuple, list)):
                raise ValueError("automation_conditions must be a list")
            return cls(
                policy_id=_required_text(values, "policy_id"),
                firm_id=_required_text(values, "firm_id"),
                version=values["version"],  # type: ignore[arg-type]
                state=CfdPolicyState(str(values.get("state", "draft"))),
                program_id=(
                    None
                    if values.get("program_id") is None
                    else _required_text(values, "program_id")
                ),
                jurisdiction=(
                    None
                    if values.get("jurisdiction") is None
                    else _required_text(values, "jurisdiction")
                ),
                platform=(
                    None if values.get("platform") is None else _required_text(values, "platform")
                ),
                source_url=(
                    None
                    if values.get("source_url") is None
                    else _required_text(values, "source_url")
                ),
                source_sha256=(
                    None
                    if values.get("source_sha256") is None
                    else _required_text(values, "source_sha256")
                ),
                reviewed_at_ns=values.get("reviewed_at_ns"),  # type: ignore[arg-type]
                effective_from_ns=values.get("effective_from_ns"),  # type: ignore[arg-type]
                review_due_ns=values.get("review_due_ns"),  # type: ignore[arg-type]
                daily_loss_fraction=(
                    None
                    if values.get("daily_loss_fraction") is None
                    else Decimal(str(values["daily_loss_fraction"]))
                ),
                maximum_loss_fraction=(
                    None
                    if values.get("maximum_loss_fraction") is None
                    else Decimal(str(values["maximum_loss_fraction"]))
                ),
                daily_loss_basis=(
                    None
                    if values.get("daily_loss_basis") is None
                    else _required_text(values, "daily_loss_basis")
                ),
                maximum_loss_basis=(
                    None
                    if values.get("maximum_loss_basis") is None
                    else _required_text(values, "maximum_loss_basis")
                ),
                daily_reset_timezone=(
                    None
                    if values.get("daily_reset_timezone") is None
                    else _required_text(values, "daily_reset_timezone")
                ),
                daily_reset_time=(
                    None
                    if values.get("daily_reset_time") is None
                    else _required_text(values, "daily_reset_time")
                ),
                automation_permission=AutomationPermission(
                    str(values.get("automation_permission", "unknown"))
                ),
                automation_conditions=tuple(str(item) for item in conditions),
                max_server_requests_per_day=values.get("max_server_requests_per_day"),  # type: ignore[arg-type]
                schema_version=str(values.get("schema_version", "cfd-firm-policy-v1")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid CFD firm policy fields") from exc

    def __post_init__(self) -> None:
        """Reject malformed identities and unreviewable approved rule profiles."""
        for field in ("policy_id", "firm_id"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a nonempty string")
        if type(self.version) is not int or self.version <= 0:
            raise ValueError("CFD firm policy version must be a positive integer")
        if self.schema_version != "cfd-firm-policy-v1":
            raise ValueError("unsupported CFD firm policy schema")
        if not isinstance(self.state, CfdPolicyState) or not isinstance(
            self.automation_permission, AutomationPermission
        ):
            raise ValueError("CFD firm policy state values are unsupported")
        if not isinstance(self.automation_conditions, tuple):
            raise ValueError("automation conditions must be immutable")
        if any(
            not isinstance(item, str) or not item.strip() for item in self.automation_conditions
        ):
            raise ValueError("automation conditions must be nonempty strings")
        if self.automation_permission is AutomationPermission.CONDITIONAL and not (
            self.automation_conditions
        ):
            raise ValueError("conditional automation requires explicit conditions")
        for field in ("daily_loss_fraction", "maximum_loss_fraction"):
            value = getattr(self, field)
            if value is not None:
                try:
                    normalized = Decimal(str(value))
                except (InvalidOperation, ValueError) as exc:
                    raise ValueError(f"{field} must be a finite fraction") from exc
                if not normalized.is_finite() or not Decimal(0) < normalized < Decimal(1):
                    raise ValueError(f"{field} must be in (0, 1)")
                object.__setattr__(self, field, normalized)
        if (
            self.daily_loss_fraction is not None
            and self.maximum_loss_fraction is not None
            and self.daily_loss_fraction > self.maximum_loss_fraction
        ):
            raise ValueError("daily CFD loss limit cannot exceed the maximum loss limit")
        if self.max_server_requests_per_day is not None and (
            type(self.max_server_requests_per_day) is not int
            or self.max_server_requests_per_day <= 0
        ):
            raise ValueError("max_server_requests_per_day must be positive when configured")
        if self.state is CfdPolicyState.APPROVED:
            self._validate_approval_evidence()

    def _validate_approval_evidence(self) -> None:
        """Require exact program identity, official evidence and complete limits."""
        if not all(
            isinstance(value, str) and value.strip()
            for value in (
                self.program_id,
                self.jurisdiction,
                self.platform,
                self.daily_loss_basis,
                self.maximum_loss_basis,
                self.daily_reset_timezone,
                self.daily_reset_time,
                self.source_url,
            )
        ):
            raise ValueError("approved CFD policy requires exact program, platform, and loss rules")
        source = urlparse(self.source_url or "")
        if source.scheme != "https" or not source.netloc:
            raise ValueError("approved CFD policy must cite an HTTPS source")
        if (
            not isinstance(self.source_sha256, str)
            or re.fullmatch(r"[a-f0-9]{64}", self.source_sha256) is None
        ):
            raise ValueError("approved CFD policy requires a lowercase source SHA-256")
        if self.daily_loss_fraction is None or self.maximum_loss_fraction is None:
            raise ValueError("approved CFD policy requires exact daily and maximum loss limits")
        if self.daily_loss_basis not in {"balance", "equity", "balance_or_equity"}:
            raise ValueError("unsupported CFD daily-loss basis")
        if self.maximum_loss_basis not in {"balance", "equity", "balance_or_equity"}:
            raise ValueError("unsupported CFD maximum-loss basis")
        try:
            ZoneInfo(self.daily_reset_timezone or "")
        except ZoneInfoNotFoundError as exc:
            raise ValueError("CFD daily reset timezone is not recognized") from exc
        try:
            reset_time = time.fromisoformat(self.daily_reset_time or "")
        except ValueError as exc:
            raise ValueError("CFD daily reset time is not recognized") from exc
        if reset_time.tzinfo is not None:
            raise ValueError("CFD daily reset time must not include a timezone")
        if self.automation_permission is AutomationPermission.UNKNOWN:
            raise ValueError("approved CFD policy requires reviewed automation permission")
        if any(
            type(value) is not int or value < 0
            for value in (self.reviewed_at_ns, self.effective_from_ns, self.review_due_ns)
        ):
            raise ValueError("approved CFD policy requires a reviewed effective interval")
        assert self.reviewed_at_ns is not None
        assert self.effective_from_ns is not None
        assert self.review_due_ns is not None
        if max(self.reviewed_at_ns, self.effective_from_ns) >= self.review_due_ns:
            raise ValueError("approved CFD policy review interval is empty")

    def is_effective_at(self, now_ns: int) -> bool:
        """Return whether approved evidence covers a timestamp.

        Args:
            now_ns: UTC time in nanoseconds.

        Returns:
            True when this profile is approved and its reviewed interval is current.
        """
        return (
            self.state is CfdPolicyState.APPROVED
            and self.automation_permission is AutomationPermission.ALLOWED
            and type(now_ns) is int
            and self.reviewed_at_ns is not None
            and self.effective_from_ns is not None
            and self.review_due_ns is not None
            and max(self.reviewed_at_ns, self.effective_from_ns) <= now_ns < self.review_due_ns
        )

    @property
    def identity_sha256(self) -> str:
        """Return a canonical digest binding every policy and evidence field.

        Returns:
            Lowercase SHA-256 digest of the complete policy profile.
        """
        payload = {
            name: (
                value.value
                if isinstance(value, StrEnum)
                else str(value)
                if isinstance(value, Decimal)
                else value
            )
            for name, value in (
                (field, getattr(self, field)) for field in self.__dataclass_fields__
            )
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CfdPolicyRegistry:
    """Resolve one exact, reviewed firm-program profile without fallback."""

    def __init__(self) -> None:
        """Create an empty registry; profiles must be registered explicitly."""
        self._profiles: dict[str, CfdFirmPolicyProfile] = {}

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> CfdPolicyRegistry:
        """Build a registry from the named firm policies in resolved config.

        Args:
            values: Policy entries keyed by firm or profile name.

        Returns:
            Registry containing each explicitly configured profile.
        """
        registry = cls()
        for raw_profile in values.values():
            if not isinstance(raw_profile, Mapping):
                raise ValueError("CFD firm policy entry must be a mapping")
            registry.register(CfdFirmPolicyProfile.from_mapping(raw_profile))
        return registry

    def register(self, profile: CfdFirmPolicyProfile) -> None:
        """Register a unique policy ID.

        Args:
            profile: Versioned profile to register.

        Raises:
            ValueError: If the policy ID is already registered.
        """
        if profile.policy_id in self._profiles:
            raise ValueError(f"duplicate CFD policy profile: {profile.policy_id}")
        self._profiles[profile.policy_id] = profile

    def require_effective(
        self,
        policy_id: str,
        *,
        firm_id: str,
        program_id: str,
        jurisdiction: str,
        platform: str,
        now_ns: int,
    ) -> CfdFirmPolicyProfile:
        """Return the exact active profile or fail closed.

        Args:
            policy_id: Versioned policy ID from the broker profile.
            firm_id: Exact firm identity from the broker profile.
            program_id: Exact challenge or funded program identifier.
            jurisdiction: Account jurisdiction.
            platform: Provider platform selected for the account.
            now_ns: UTC time in nanoseconds.

        Returns:
            Exact policy profile validated for the requested account.

        Raises:
            ValueError: If evidence is missing, mismatched, draft, retired or expired.
        """
        profile = self._profiles.get(policy_id)
        if profile is None:
            raise ValueError("CFD policy profile is not registered")
        if (
            profile.firm_id != firm_id
            or profile.program_id != program_id
            or profile.jurisdiction != jurisdiction
            or profile.platform != platform
            or not profile.is_effective_at(now_ns)
        ):
            raise ValueError("CFD policy is not effective for this exact firm account")
        return profile


@dataclass(frozen=True, slots=True, kw_only=True)
class CfdAccountView:
    """Fresh reconciled CFD state bound to an exact account and policy revision."""

    account_id: str
    policy_id: str
    observed_at_ns: int
    state_cursor: int
    balance_cents: int
    equity_cents: int
    daily_reset_session_id: str
    daily_balance_anchor_cents: int
    daily_equity_anchor_cents: int
    maximum_balance_anchor_cents: int
    maximum_equity_anchor_cents: int
    daily_breach_latched: bool = False
    maximum_breach_latched: bool = False

    def __post_init__(self) -> None:
        """Reject malformed identities, amounts, cursor and latches."""
        if (
            not isinstance(self.account_id, str)
            or not self.account_id.strip()
            or not isinstance(self.policy_id, str)
            or not self.policy_id.strip()
        ):
            raise ValueError("CFD account and policy identities must be nonempty")
        if not isinstance(self.daily_reset_session_id, str):
            raise ValueError("CFD daily reset session identity must be a date")
        try:
            if (
                date.fromisoformat(self.daily_reset_session_id).isoformat()
                != self.daily_reset_session_id
            ):
                raise ValueError
        except ValueError as exc:
            raise ValueError("CFD daily reset session identity must be an ISO date") from exc
        for field in (
            "observed_at_ns",
            "state_cursor",
            "balance_cents",
            "equity_cents",
            "daily_balance_anchor_cents",
            "daily_equity_anchor_cents",
            "maximum_balance_anchor_cents",
            "maximum_equity_anchor_cents",
        ):
            if type(getattr(self, field)) is not int or getattr(self, field) < 0:
                raise ValueError(f"CFD {field} must be a nonnegative integer")
        if (
            type(self.daily_breach_latched) is not bool
            or type(self.maximum_breach_latched) is not bool
        ):
            raise ValueError("CFD breach latches must be booleans")


def cfd_loss_floors(policy: CfdFirmPolicyProfile, state: CfdAccountView) -> tuple[int, int]:
    """Calculate strict daily and maximum equity floors in integer cents.

    Args:
        policy: Approved policy containing loss fractions, basis, and reset schedule.
        state: Account snapshot with balance/equity anchors for the active reset session.

    Returns:
        Daily and maximum loss floors in integer cents.
    """
    if (
        policy.daily_loss_fraction is None
        or policy.maximum_loss_fraction is None
        or policy.daily_reset_timezone is None
        or policy.daily_reset_time is None
        or policy.daily_loss_basis is None
        or policy.maximum_loss_basis is None
    ):
        raise ValueError("CFD loss policy is incomplete")
    local_observed_at = datetime.fromtimestamp(
        state.observed_at_ns // 1_000_000_000, tz=UTC
    ).astimezone(ZoneInfo(policy.daily_reset_timezone))
    session_date = local_observed_at.date()
    if local_observed_at.time().replace(tzinfo=None) < time.fromisoformat(policy.daily_reset_time):
        session_date -= timedelta(days=1)
    if state.daily_reset_session_id != session_date.isoformat():
        raise ValueError("CFD daily anchor belongs to a different firm reset session")

    def floor_for(anchor_cents: int, fraction: Decimal) -> int:
        """Round the allowed-loss floor upward to avoid granting extra loss.

        Args:
            anchor_cents: Account balance or equity anchor in cents.
            fraction: Firm maximum-loss fraction in ``(0, 1)``.

        Returns:
            Conservative minimum equity in integer cents.
        """
        return int(
            (Decimal(anchor_cents) * (Decimal(1) - fraction)).to_integral_value(
                rounding=ROUND_CEILING
            )
        )

    def select_floor(
        basis: str,
        fraction: Decimal,
        balance_anchor_cents: int,
        equity_anchor_cents: int,
    ) -> int:
        """Select the configured balance/equity basis conservatively.

        Args:
            basis: Firm rule selector: balance, equity, or the stricter of both.
            fraction: Firm maximum-loss fraction in ``(0, 1)``.
            balance_anchor_cents: Balance reference in integer cents.
            equity_anchor_cents: Equity reference in integer cents.

        Returns:
            Conservative floor in integer cents.
        """
        balance_floor = floor_for(balance_anchor_cents, fraction)
        equity_floor = floor_for(equity_anchor_cents, fraction)
        if basis == "balance":
            return balance_floor
        if basis == "equity":
            return equity_floor
        if basis == "balance_or_equity":
            return max(balance_floor, equity_floor)
        raise ValueError("unsupported CFD loss basis")

    return (
        select_floor(
            policy.daily_loss_basis,
            policy.daily_loss_fraction,
            state.daily_balance_anchor_cents,
            state.daily_equity_anchor_cents,
        ),
        select_floor(
            policy.maximum_loss_basis,
            policy.maximum_loss_fraction,
            state.maximum_balance_anchor_cents,
            state.maximum_equity_anchor_cents,
        ),
    )
