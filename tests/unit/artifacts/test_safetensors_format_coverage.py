"""safetensors refusal paths: invalid names, metadata, header shape, offsets, and tensor_names."""

from __future__ import annotations

import json
import struct
from typing import Any, cast

import numpy as np
import pytest

from artifacts.safetensors_format import (
    SafetensorsError,
    read_safetensors,
    tensor_names,
    write_safetensors,
)


def _frame(header: bytes, payload: bytes = b"") -> bytes:
    return struct.pack("<Q", len(header)) + header + payload


def _one_float() -> np.ndarray[Any, Any]:
    return np.ones(1, dtype=np.float32)


def test_write_refuses_blank_and_reserved_tensor_names() -> None:
    with pytest.raises(SafetensorsError, match="invalid tensor name"):
        write_safetensors({"   ": _one_float()})
    with pytest.raises(SafetensorsError, match="invalid tensor name"):
        write_safetensors({"__metadata__": _one_float()})


def test_write_refuses_non_string_metadata() -> None:
    with pytest.raises(SafetensorsError, match="metadata must map strings to strings"):
        write_safetensors({"a": _one_float()}, metadata=cast("dict[str, str]", {"step": 3}))


def test_read_refuses_header_that_is_not_utf8() -> None:
    data = _frame(b"\xff\xff\xff\xff")

    with pytest.raises(SafetensorsError, match="header is not UTF-8 JSON"):
        read_safetensors(data)


def test_read_refuses_header_that_is_not_json() -> None:
    with pytest.raises(SafetensorsError, match="header is not UTF-8 JSON"):
        read_safetensors(_frame(b"{x}"))


def test_read_refuses_header_that_is_not_an_object() -> None:
    with pytest.raises(SafetensorsError, match="header must be a JSON object"):
        read_safetensors(_frame(b"[]"))


def test_read_refuses_metadata_with_non_string_values() -> None:
    header = json.dumps({"__metadata__": {"step": 3}}).encode("utf-8")

    with pytest.raises(SafetensorsError, match="metadata must map strings to strings"):
        read_safetensors(_frame(header))


def test_read_refuses_tensor_entry_that_is_not_an_object() -> None:
    header = json.dumps({"a": 1}).encode("utf-8")

    with pytest.raises(SafetensorsError, match="entry must be an object"):
        read_safetensors(_frame(header))


def test_read_refuses_invalid_shape() -> None:
    header = json.dumps({"a": {"dtype": "F32", "shape": "x", "data_offsets": [0, 4]}}).encode(
        "utf-8"
    )

    with pytest.raises(SafetensorsError, match="shape is invalid"):
        read_safetensors(_frame(header, b"\x00" * 4))


def test_read_refuses_malformed_data_offsets() -> None:
    header = json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}).encode("utf-8")

    with pytest.raises(SafetensorsError, match="data_offsets is invalid"):
        read_safetensors(_frame(header, b"\x00" * 4))


def test_read_refuses_bytes_not_covered_by_tensor_offsets() -> None:
    header = json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode(
        "utf-8"
    )

    with pytest.raises(SafetensorsError, match="do not cover the data exactly"):
        read_safetensors(_frame(header, b"\x00" * 8))


def test_tensor_names_returns_sorted_names_after_validation() -> None:
    data = write_safetensors({"b.weight": _one_float(), "a.bias": _one_float()})

    assert tensor_names(data) == ["a.bias", "b.weight"]


def test_tensor_names_refuses_corrupt_file() -> None:
    with pytest.raises(SafetensorsError):
        tensor_names(b"\x00\x01")
