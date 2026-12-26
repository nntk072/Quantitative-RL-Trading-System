"""Validated simulator futures execution profile contract."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from market_data.futures.rollover import FuturesFeatureIdentity
from market_data.futures.specs import InstrumentSpec
from trading.account import FuturesAccountPolicy
from trading.risk import FuturesLotMapping


def _valid_sha256(value: str) -> bool:
    """Return whether ``value`` is a lowercase SHA-256 digest.

    Args:
        value: Candidate hexadecimal digest.

    Returns:
        Whether it contains exactly 64 lowercase hexadecimal characters.
    """
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


@dataclass(frozen=True, slots=True)
class FuturesExecutionProfile:
    """Explicit source-bound units, account terms, and simulator fill-model identity.

    The profile describes a simulator contract only. A source adapter still has
    to provide every order's exact quote, chronology, quantity, and order levels.
    """

    profile_id: str
    source_reference: str
    source_sha256: str
    instrument: InstrumentSpec
    instrument_master_sha256: str
    mapping: FuturesLotMapping
    policy: FuturesAccountPolicy
    dataset_manifest_sha256: str
    futures_feature_identity: FuturesFeatureIdentity
    fill_model_id: str
    latency_model_id: str
    depth_model_id: str
    impact_model_id: str
    stale_data_policy_id: str
    partial_fill_policy: str
    max_quote_age_ns: int

    @property
    def multiplier_per_lot(self) -> Fraction:
        """Return the instrument multiplier scaled by the exact lot mapping.

        Returns:
            Exact USD value per price point for one configured lot.
        """
        return self.instrument.multiplier * Fraction(
            self.mapping.contracts_per_lot_num, self.mapping.contracts_per_lot_den
        )

    def __post_init__(self) -> None:
        """Require complete identities, matching scope and explicit fill policies."""
        for field_name in (
            "profile_id",
            "source_reference",
            "fill_model_id",
            "latency_model_id",
            "depth_model_id",
            "impact_model_id",
            "stale_data_policy_id",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if not isinstance(self.partial_fill_policy, str) or self.partial_fill_policy not in {
            "fill_or_kill",
            "partial_ioc",
        }:
            raise ValueError("partial_fill_policy must be fill_or_kill or partial_ioc")
        for field_name in (
            "source_sha256",
            "instrument_master_sha256",
            "dataset_manifest_sha256",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not _valid_sha256(value):
                raise ValueError(f"{field_name} must be a lowercase SHA-256 digest")
        if not isinstance(self.instrument, InstrumentSpec):
            raise TypeError("instrument must be an InstrumentSpec")
        if not isinstance(self.mapping, FuturesLotMapping):
            raise TypeError("mapping must be a FuturesLotMapping")
        if not isinstance(self.policy, FuturesAccountPolicy):
            raise TypeError("policy must be a FuturesAccountPolicy")
        if not isinstance(self.futures_feature_identity, FuturesFeatureIdentity):
            raise TypeError("futures_feature_identity must be a FuturesFeatureIdentity")
        if self.instrument.instrument_id != self.mapping.instrument_id:
            raise ValueError("profile instrument and lot mapping differ")
        if self.instrument.instrument_id != self.policy.symbol:
            raise ValueError("profile instrument and policy differ")
        if self.mapping.instrument_master_sha256 != self.instrument_master_sha256:
            raise ValueError("profile lot mapping and instrument master differ")
        if self.mapping.policy_id != self.policy.policy_id:
            raise ValueError("profile lot mapping and account policy differ")
        if not self.policy.approved:
            raise ValueError("simulator futures profile requires an approved policy")
        if type(self.max_quote_age_ns) is not int or self.max_quote_age_ns < 0:
            raise ValueError("max_quote_age_ns must be a nonnegative integer")


__all__ = ["FuturesExecutionProfile"]
