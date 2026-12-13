"""Read and write the safetensors container format for float32 tensors, without the library.

The format is: an unsigned 8-byte little-endian header length N, a UTF-8 JSON header of N bytes,
then the raw tensor bytes. The header maps each tensor name to ``dtype`` (``F32``), ``shape`` and
``data_offsets`` ``[begin, end)`` relative to the start of the data. Offsets must be contiguous,
non-overlapping and cover the data exactly. An optional ``__metadata__`` object holds string values.

This module implements that layout for ``F32`` only, so checkpoints can be written and checked
without the ``safetensors`` package. Files are validated on read and corrupt input is refused.
This is a spec-checked implementation, not a verified interoperability test against the library.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

_MAX_HEADER: Final[int] = 100 * 1024 * 1024
_DTYPE: Final[str] = "F32"


class SafetensorsError(ValueError):
    """Raised when a safetensors file is malformed, inconsistent or unsupported."""


@dataclass(frozen=True)
class TensorInfo:
    """Metadata of one tensor in a file.

    Attributes:
        name: Tensor name.
        shape: Tensor shape.
        begin: Start offset of the bytes, relative to the start of the data.
        end: End offset of the bytes, exclusive.
    """

    name: str
    shape: tuple[int, ...]
    begin: int
    end: int


def write_safetensors(
    tensors: Mapping[str, np.ndarray[Any, Any]], metadata: Mapping[str, str] | None = None
) -> bytes:
    """Serialize float32 tensors to safetensors bytes.

    Args:
        tensors: Tensor names mapped to arrays. Each array is stored as C-contiguous float32.
        metadata: Optional string-to-string metadata.

    Returns:
        The complete file contents.

    Raises:
        SafetensorsError: If a name is empty or an array is not finite float32-convertible.
    """
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        if not name.strip() or name == "__metadata__":
            raise SafetensorsError(f"invalid tensor name {name!r}")
        array = np.ascontiguousarray(tensors[name], dtype="<f4")
        if not np.all(np.isfinite(array)):
            raise SafetensorsError(f"tensor {name!r} has non-finite values")
        raw = array.tobytes()
        header[name] = {
            "dtype": _DTYPE,
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    if metadata is not None:
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
            raise SafetensorsError("metadata must map strings to strings")
        header["__metadata__"] = dict(metadata)
    encoded = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    return struct.pack("<Q", len(encoded)) + encoded + b"".join(chunks)


def read_safetensors(data: bytes) -> tuple[dict[str, np.ndarray[Any, Any]], dict[str, str]]:
    """Parse and validate safetensors bytes, returning float32 arrays and metadata.

    Args:
        data: Complete file contents.

    Returns:
        Tensors keyed by name, and the metadata mapping (empty when absent).

    Raises:
        SafetensorsError: If the header is oversized or invalid, an offset is out of range,
            offsets overlap or leave gaps, a dtype is not F32, or a shape disagrees with its bytes.
    """
    if len(data) < 8:
        raise SafetensorsError("file is shorter than its header length field")
    (size,) = struct.unpack("<Q", data[:8])
    if size > _MAX_HEADER or 8 + size > len(data):
        raise SafetensorsError("header length is out of range")
    try:
        header = json.loads(data[8 : 8 + size].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsError(f"header is not UTF-8 JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise SafetensorsError("header must be a JSON object")
    payload = data[8 + size :]
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()
    ):
        raise SafetensorsError("metadata must map strings to strings")
    infos: list[TensorInfo] = []
    for name, entry in header.items():
        if not isinstance(entry, dict):
            raise SafetensorsError(f"tensor {name!r} entry must be an object")
        if entry.get("dtype") != _DTYPE:
            raise SafetensorsError(f"tensor {name!r} dtype must be {_DTYPE}")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
            raise SafetensorsError(f"tensor {name!r} shape is invalid")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(o) is int for o in offsets)
        ):
            raise SafetensorsError(f"tensor {name!r} data_offsets is invalid")
        begin, end = offsets
        if not 0 <= begin <= end <= len(payload):
            raise SafetensorsError(f"tensor {name!r} offsets are out of range")
        count = int(np.prod(shape, dtype=np.int64)) if shape else 1
        if end - begin != 4 * count:
            raise SafetensorsError(f"tensor {name!r} shape disagrees with its byte length")
        infos.append(TensorInfo(name, tuple(shape), begin, end))
    cursor = 0
    for info in sorted(infos, key=lambda item: item.begin):
        if info.begin != cursor:
            raise SafetensorsError("tensor offsets overlap or leave gaps")
        cursor = info.end
    if cursor != len(payload):
        raise SafetensorsError("tensor bytes do not cover the data exactly")
    tensors: dict[str, np.ndarray[Any, Any]] = {}
    for info in infos:
        array = np.frombuffer(payload[info.begin : info.end], dtype="<f4").reshape(info.shape)
        if not np.all(np.isfinite(array)):
            raise SafetensorsError(f"tensor {info.name!r} has non-finite values")
        tensors[info.name] = array.astype(np.float32, copy=True)
    return tensors, dict(metadata)


def tensor_names(data: bytes) -> Sequence[str]:
    """Return the tensor names of a file after validating it.

    Args:
        data: Complete file contents.

    Returns:
        Sorted tensor names.
    """
    tensors, _ = read_safetensors(data)
    return sorted(tensors)


__all__ = [
    "SafetensorsError",
    "TensorInfo",
    "read_safetensors",
    "tensor_names",
    "write_safetensors",
]
