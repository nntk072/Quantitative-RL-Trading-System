"""Full-PO3 variants resolve through ``FULL_PO3_BASE`` with stable fold-based design identity."""

from __future__ import annotations

from training.configuration import variant_resolution as vr


def test_full_po3_variant_uses_full_po3_base_and_fold_identity() -> None:
    resolved_legacy = vr.resolve_variant("knob_age_20")
    assert resolved_legacy["base_config"] == vr.FULL_PO3_BASE

    resolved = vr.resolve_effective_variant("knob_age_20")
    assert "base_config" not in resolved.parameters
    assert "fold" in resolved.parameters
    assert len(resolved.design_id) == 64


def test_effective_variant_design_id_is_deterministic() -> None:
    first = vr.resolve_effective_variant("knob_age_20").design_id
    second = vr.resolve_effective_variant("knob_age_20").design_id
    assert first == second
