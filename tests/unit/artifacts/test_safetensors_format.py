"""safetensors container without the library: spec layout, round trip, and refusal of corrupt files."""

from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np
import pytest

from artifacts.safetensors_format import SafetensorsError, read_safetensors, write_safetensors


def _tensors() -> dict[str, np.ndarray[Any, Any]]:
    return {
        "policy.weight": np.arange(6, dtype=np.float32).reshape(2, 3),
        "policy.bias": np.array([0.5, -1.25], dtype=np.float32),
    }


def test_round_trip_restores_names_shapes_values_and_metadata() -> None:
    data = write_safetensors(_tensors(), metadata={"format": "qrl"})
    tensors, metadata = read_safetensors(data)

    assert metadata == {"format": "qrl"}
    assert set(tensors) == {"policy.weight", "policy.bias"}
    np.testing.assert_array_equal(tensors["policy.weight"], _tensors()["policy.weight"])
    assert tensors["policy.bias"].dtype == np.float32


def test_header_follows_the_spec_layout() -> None:
    data = write_safetensors(_tensors())
    (size,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + size].decode("utf-8"))

    assert header["policy.bias"] == {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}
    assert header["policy.weight"]["data_offsets"] == [8, 32]
    assert len(data) == 8 + size + 32
    assert (8 + size) % 8 == 0


def test_truncated_or_inconsistent_files_are_refused() -> None:
    data = write_safetensors(_tensors())
    with pytest.raises(SafetensorsError, match="out of range"):
        read_safetensors(data[:-4])
    with pytest.raises(SafetensorsError, match="header length"):
        read_safetensors(b"\xff" * 8 + b"{}")
    with pytest.raises(SafetensorsError, match="shorter"):
        read_safetensors(b"\x00\x00")


def test_wrong_dtype_or_shape_is_refused() -> None:
    header = {"x": {"dtype": "F64", "shape": [1], "data_offsets": [0, 8]}}
    body = json.dumps(header).encode()
    body += b" " * ((8 - len(body) % 8) % 8)
    with pytest.raises(SafetensorsError, match="dtype"):
        read_safetensors(struct.pack("<Q", len(body)) + body + b"\x00" * 8)

    header = {"x": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}
    body = json.dumps(header).encode()
    body += b" " * ((8 - len(body) % 8) % 8)
    with pytest.raises(SafetensorsError, match="shape disagrees"):
        read_safetensors(struct.pack("<Q", len(body)) + body + b"\x00" * 8)


def test_overlapping_offsets_are_refused() -> None:
    header = {
        "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
    }
    body = json.dumps(header).encode()
    body += b" " * ((8 - len(body) % 8) % 8)
    with pytest.raises(SafetensorsError, match="overlap or leave gaps"):
        read_safetensors(struct.pack("<Q", len(body)) + body + b"\x00" * 12)


def test_non_finite_values_are_refused_on_write_and_read() -> None:
    with pytest.raises(SafetensorsError, match="non-finite"):
        write_safetensors({"w": np.array([np.nan], dtype=np.float32)})
    data = write_safetensors({"w": np.array([1.0], dtype=np.float32)})
    corrupt = data[:-4] + struct.pack("<f", float("inf"))
    with pytest.raises(SafetensorsError, match="non-finite"):
        read_safetensors(corrupt)
