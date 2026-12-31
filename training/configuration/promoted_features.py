"""Compatibility exports for shared promoted feature admission checks."""

from evaluation.promoted_feature_admission import (
    verify_promoted_bindings as verify_promoted_bindings,
)
from evaluation.promoted_feature_admission import (
    verify_promoted_fit as verify_promoted_fit,
)

__all__ = ["verify_promoted_bindings", "verify_promoted_fit"]
