"""Our safetensors container must interoperate with the safetensors library, byte for byte.

The library is not a project dependency, so the test skips where it is not installed. The verification
run that proved the interop used safetensors 0.8.0 from a throwaway environment outside the repository.
"""

from __future__ import annotations

import numpy as np
import pytest

from artifacts.safetensors_format import read_safetensors, write_safetensors

safetensors_numpy = pytest.importorskip("safetensors.numpy")


def test_library_reads_our_bytes_and_our_reader_reads_library_bytes() -> None:
    tensors = {
        "policy.w": np.arange(12, dtype=np.float32).reshape(3, 4),
        "policy.b": np.linspace(-1, 1, 5, dtype=np.float32),
    }
    ours = write_safetensors(
        tensors, metadata={"kind": "inference_only", "attempt_id": "a/attempt-001"}
    )
    loaded = safetensors_numpy.load(ours)
    assert set(loaded) == set(tensors)
    for name, value in tensors.items():
        assert np.array_equal(loaded[name], value)

    theirs = safetensors_numpy.save(tensors)
    back = read_safetensors(theirs)
    readback = back[0] if isinstance(back, tuple) else back
    for name, value in tensors.items():
        assert np.array_equal(np.asarray(readback[name]), value)
