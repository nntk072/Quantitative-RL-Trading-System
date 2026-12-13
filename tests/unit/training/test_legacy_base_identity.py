"""Legacy full-PO3 variants keep their pre-B1 design identity; new full-PO3 variants hash the base (decision 45)."""

from __future__ import annotations

import pytest

from training.configuration import variant_resolution as vr


def test_legacy_names_are_not_given_the_base_identity() -> None:
    resolved = vr.resolve_effective_variant("knob_age_20")
    assert "base_config" not in resolved.parameters


def test_the_base_identity_is_applied_when_a_name_is_not_legacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vr, "LEGACY_BASE_IDENTITY_VARIANTS", frozenset())
    resolved = vr.resolve_effective_variant("knob_age_20")
    assert resolved.parameters["base_config"]["path"] == vr.FULL_PO3_BASE
    assert len(resolved.parameters["base_config"]["sha256"]) == 64


def test_legacy_design_identity_differs_only_by_the_base_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = vr.resolve_effective_variant("knob_age_20").design_id
    monkeypatch.setattr(vr, "LEGACY_BASE_IDENTITY_VARIANTS", frozenset())
    hashed = vr.resolve_effective_variant("knob_age_20").design_id
    assert legacy != hashed
