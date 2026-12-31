"""Resolved configuration validation and canonical identity."""

from __future__ import annotations

import pytest

from configuration.hashing import canonical_config_bytes, config_sha256, resolved_config_mapping


@pytest.mark.parametrize("value", [None, [], {1: "invalid key"}])
def test_resolved_configuration_rejects_non_string_keyed_mapping(value: object) -> None:
    with pytest.raises(ValueError, match="invalid resolved configuration"):
        resolved_config_mapping(value)


def test_configuration_hash_is_independent_of_mapping_order() -> None:
    first = resolved_config_mapping({"b": 2, "a": "đ"})
    second = resolved_config_mapping({"a": "đ", "b": 2})
    assert canonical_config_bytes(first) == '{"a":"đ","b":2}'.encode()
    assert config_sha256(first) == config_sha256(second)
    assert config_sha256(first) != config_sha256({"a": "đ", "b": 3})
