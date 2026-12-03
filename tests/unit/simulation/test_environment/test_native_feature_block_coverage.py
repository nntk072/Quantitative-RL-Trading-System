"""Coverage of simulation.environment.native_feature_block with a stub qrl_native module.

The stub stands in for the Rust FeatureRowBlock, so the validation and read-back logic runs without
the extension. Real-binding behaviour is covered by test_native_feature_block.py.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

from simulation.environment.native_feature_block import (
    FEATURE_SET_ID,
    build_native_feature_block,
    native_data_abi_enabled,
)
from simulation.environment.shared_bundle import BundleArrays

T0 = 1_700_000_000_000_000_000
MINUTE = 60_000_000_000


class _Block:
    """Stands in for a built FeatureRowBlock and returns the packed values column."""

    def __init__(self, values: bytes) -> None:
        self._values = values

    def column(self, name: str) -> bytes:
        """Return the packed column bytes."""
        assert name == "values"
        return self._values


def _bundle(
    *,
    features: np.ndarray[Any, Any] | None = None,
    dtype: Any = np.float64,
    primary: str | None = "US100.cash",
    manifest: dict[str, Any] | None = None,
) -> BundleArrays:
    """Build a five-row bundle whose first feature row is missing."""
    values = np.full((5, 2), 0.5) if features is None else features
    values = np.array(values, dtype=dtype)
    values[0] = np.nan
    if manifest is None:
        config: dict[str, Any] = {"data": {"primary": primary}} if primary else {"data": {}}
        manifest = {"bundle_version": 7, "key": "bundle-key-1", "config": config}
    arrays = {
        "bar_time_ns": T0 + np.arange(5, dtype=np.int64) * MINUTE,
        "features_num": values,
    }
    return BundleArrays(
        path=Path("unused-bundle"),
        arrays=MappingProxyType(arrays),
        manifest=MappingProxyType(manifest),
    )


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install a stub qrl_native whose FeatureRowBlock records its inputs and can corrupt reads."""
    state: dict[str, Any] = {"calls": None, "corrupt": None}

    class FeatureRowBlock:
        """Stub of the native feature-row block constructor."""

        @staticmethod
        def from_columns(**kwargs: Any) -> _Block:
            """Record the columns and return a block holding their float64 bytes."""
            state["calls"] = kwargs
            payload = np.ascontiguousarray(kwargs["columns"]["values"], dtype="<f8")
            if state["corrupt"] is not None:
                payload = state["corrupt"](payload)
            return _Block(payload.tobytes())

    module = types.ModuleType("qrl_native")
    module.FeatureRowBlock = FeatureRowBlock  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qrl_native", module)
    return state


def test_flag_is_read_only_when_explicitly_true_in_the_env_section() -> None:
    """The ABI flag is on only for env.native_data_abi.enabled set to true."""
    assert native_data_abi_enabled(None) is False
    assert native_data_abi_enabled({"env": 5}) is False
    assert native_data_abi_enabled({"env": {"native_data_abi": 1}}) is False
    assert native_data_abi_enabled({"env": {"native_data_abi": {}}}) is False
    assert native_data_abi_enabled({"env": {"native_data_abi": {"enabled": True}}}) is True


def test_feature_set_identity_is_features_num() -> None:
    """The bundle's numeric matrix is identified as features_num."""
    assert FEATURE_SET_ID == "features_num"


def test_block_is_built_from_the_bundle_identities_and_masks(native: dict[str, Any]) -> None:
    """The block carries the manifest identities, the session mask and the validity mask."""
    bundle = _bundle()

    block = build_native_feature_block(bundle, np.array([1, 2, 3]))

    kwargs = native["calls"]
    assert isinstance(block, _Block)
    assert kwargs["schema_id"] == "feature-row.v1"
    assert kwargs["instrument_id"] == "US100.cash"
    assert kwargs["feature_set_id"] == FEATURE_SET_ID
    assert kwargs["feature_version"] == "7"
    assert kwargs["content_hash"] == "bundle-key-1"
    assert kwargs["width"] == 2
    columns = kwargs["columns"]
    assert np.array_equal(columns["event_time_ns"], bundle.arrays["bar_time_ns"])
    assert np.array_equal(columns["available_at_ns"], bundle.arrays["bar_time_ns"])
    assert columns["session_eligible"].tolist() == [0, 1, 1, 1, 0]
    assert columns["values_valid"][0].tolist() == [0, 0]
    assert columns["values_valid"][1:].tolist() == [[1, 1]] * 4
    assert columns["values"].dtype == np.float64


def test_read_back_that_differs_from_the_bundle_is_refused(native: dict[str, Any]) -> None:
    """A block whose packed values differ from the bundle matrix is refused, not repaired."""
    native["corrupt"] = lambda payload: payload + 1.0

    with pytest.raises(ValueError, match="read-back differs"):
        build_native_feature_block(_bundle(), np.array([1]))


def test_float32_feature_matrix_is_refused_rather_than_converted(native: dict[str, Any]) -> None:
    """A float32 matrix is refused, not converted to float64."""
    with pytest.raises(ValueError, match="must be a float64 matrix"):
        build_native_feature_block(_bundle(dtype=np.float32), np.array([1]))


def test_one_dimensional_feature_array_is_refused(native: dict[str, Any]) -> None:
    """A feature array that is not two-dimensional is refused."""
    with pytest.raises(ValueError, match="must be a float64 matrix"):
        build_native_feature_block(_bundle(features=np.full(5, 0.5)), np.array([1]))


@pytest.mark.parametrize(
    ("manifest", "match"),
    [
        ({"bundle_version": 1, "key": "k", "config": {"data": {}}}, "data.primary"),
        ({"bundle_version": 1, "key": "k", "config": {}}, "data.primary"),
        ({"bundle_version": 1, "key": "k", "config": {"data": "US100"}}, "data.primary"),
        ({"bundle_version": 1, "key": "k", "config": {"data": {"primary": "   "}}}, "is empty"),
    ],
    ids=["no-primary-key", "no-data-section", "data-not-a-mapping", "blank-primary"],
)
def test_missing_or_blank_instrument_identity_is_refused(
    native: dict[str, Any], manifest: dict[str, Any], match: str
) -> None:
    """The manifest must name a non-empty data.primary instrument."""
    with pytest.raises(ValueError, match=match):
        build_native_feature_block(_bundle(manifest=manifest), np.array([1]))


def test_missing_extension_is_a_clear_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without qrl_native the flagged check fails with a RuntimeError naming the extension."""
    monkeypatch.setitem(sys.modules, "qrl_native", None)

    with pytest.raises(RuntimeError, match="requires the qrl_native extension"):
        build_native_feature_block(_bundle(), np.array([1]))
