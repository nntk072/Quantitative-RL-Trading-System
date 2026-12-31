"""Tests for evidence-gated, program-specific CFD firm policies."""

from decimal import Decimal
from pathlib import Path
from typing import cast

import pytest
from omegaconf import OmegaConf

from trading.account.cfd_policy import (
    AutomationPermission,
    CfdAccountView,
    CfdFirmPolicyProfile,
    CfdPolicyRegistry,
    CfdPolicyState,
    cfd_loss_floors,
)


def _approved_profile(**overrides: object) -> CfdFirmPolicyProfile:
    values: dict[str, object] = {
        "policy_id": "ftmo-2step-eu-v1",
        "firm_id": "ftmo",
        "version": 1,
        "state": CfdPolicyState.APPROVED,
        "program_id": "challenge-2step",
        "jurisdiction": "EEA",
        "platform": "mt5",
        "source_url": "https://example.test/current-terms",
        "source_sha256": "a" * 64,
        "reviewed_at_ns": 100,
        "effective_from_ns": 100,
        "review_due_ns": 1_000,
        "daily_loss_fraction": Decimal("0.05"),
        "maximum_loss_fraction": Decimal("0.10"),
        "daily_loss_basis": "equity",
        "maximum_loss_basis": "balance",
        "daily_reset_timezone": "Europe/Prague",
        "daily_reset_time": "00:00",
        "automation_permission": AutomationPermission.ALLOWED,
    }
    values.update(overrides)
    return CfdFirmPolicyProfile(**values)  # type: ignore[arg-type]


def test_policy_registry_requires_exact_firm_program_jurisdiction_and_platform() -> None:
    registry = CfdPolicyRegistry()
    policy = _approved_profile()
    registry.register(policy)

    assert (
        registry.require_effective(
            policy.policy_id,
            firm_id="ftmo",
            program_id="challenge-2step",
            jurisdiction="EEA",
            platform="mt5",
            now_ns=200,
        )
        == policy
    )
    with pytest.raises(ValueError, match="exact firm account"):
        registry.require_effective(
            policy.policy_id,
            firm_id="ftmo",
            program_id="challenge-2step",
            jurisdiction="US",
            platform="mt5",
            now_ns=200,
        )


def test_policy_registry_rejects_draft_and_expired_profiles() -> None:
    registry = CfdPolicyRegistry()
    draft = CfdFirmPolicyProfile("the5ers-draft", "the5ers", 1)
    registry.register(draft)
    with pytest.raises(ValueError, match="exact firm account"):
        registry.require_effective(
            draft.policy_id,
            firm_id="the5ers",
            program_id="bootcamp",
            jurisdiction="EEA",
            platform="mt5",
            now_ns=200,
        )

    expired = _approved_profile(policy_id="fundingpips-expired", firm_id="fundingpips")
    registry.register(expired)
    with pytest.raises(ValueError, match="exact firm account"):
        registry.require_effective(
            expired.policy_id,
            firm_id="fundingpips",
            program_id="challenge-2step",
            jurisdiction="EEA",
            platform="mt5",
            now_ns=1_000,
        )


def test_approved_policy_requires_source_and_fully_specified_limits() -> None:
    with pytest.raises(ValueError, match="source SHA-256"):
        _approved_profile(source_sha256=None)
    with pytest.raises(ValueError, match="daily CFD loss limit"):
        _approved_profile(daily_loss_fraction=Decimal("0.11"))
    with pytest.raises(ValueError, match="conditional automation"):
        _approved_profile(
            automation_permission=AutomationPermission.CONDITIONAL,
            automation_conditions=(),
        )


@pytest.mark.parametrize(
    "permission",
    [AutomationPermission.CONDITIONAL, AutomationPermission.PROHIBITED],
)
def test_policy_without_unconditional_automation_permission_is_not_effective(
    permission: AutomationPermission,
) -> None:
    conditions = ("reviewed condition",) if permission is AutomationPermission.CONDITIONAL else ()
    policy = _approved_profile(
        automation_permission=permission,
        automation_conditions=conditions,
    )

    assert not policy.is_effective_at(200)


def test_cfd_loss_floors_round_up_to_the_conservative_cent() -> None:
    policy = _approved_profile()
    state = CfdAccountView(
        account_id="account-1",
        policy_id=policy.policy_id,
        observed_at_ns=200,
        state_cursor=1,
        balance_cents=101,
        equity_cents=101,
        daily_reset_session_id="1970-01-01",
        daily_balance_anchor_cents=101,
        daily_equity_anchor_cents=101,
        maximum_balance_anchor_cents=101,
        maximum_equity_anchor_cents=101,
    )

    assert cfd_loss_floors(policy, state) == (96, 91)


def test_default_config_registers_three_disabled_draft_firm_profiles() -> None:
    root = Path(__file__).resolve().parents[3]
    config = OmegaConf.load(root / "config/base/default.yaml")
    raw = OmegaConf.to_container(config.broker_providers.cfd_policy_profiles, resolve=True)
    assert isinstance(raw, dict)
    registry = CfdPolicyRegistry.from_mapping(cast(dict[str, object], raw))
    assert set(raw) == {"ftmo", "the5ers", "fundingpips"}
    for values in raw.values():
        assert isinstance(values, dict)
        policy = CfdFirmPolicyProfile.from_mapping(values)
        assert policy.state is CfdPolicyState.DRAFT
        with pytest.raises(ValueError):
            registry.require_effective(
                policy.policy_id,
                firm_id=policy.firm_id,
                program_id="unverified-program",
                jurisdiction="unverified-jurisdiction",
                platform="mt5",
                now_ns=1,
            )
