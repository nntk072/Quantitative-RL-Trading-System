"""Generator of the numpy random fixture (NATIVE-DOMAIN, numpy-compatible generator).

Records numpy's own values for the pieces the tick-execution latency draw uses: the ``SeedSequence`` words of a
128-bit entropy, the seeded PCG64 state and increment, a mixed sequence of ``Generator.integers(0, bound)`` draws
(covering the zero-range, the 32-bit Lemire, and the 64-bit Lemire paths), and the event-keyed latency of
``market_data/loading/ticks.py::event_keyed_execution_rng`` followed by ``integers(0, max_latency_ns)``.

The Rust port (``native/domain/src/numpy_random.rs``) must reproduce every value. The generator is run with the
project interpreter; regenerate with ``QRL_REGENERATE_NUMPY_RANDOM_FIXTURE=1``.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "domain"
    / "numpy_random_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NUMPY_RANDOM_FIXTURE"
SEED = 20261204
MAX_LATENCY_NS = 30_000_000
BOUNDS = (1, 2, 3, 7, 10, 1000, MAX_LATENCY_NS, 0xFFFFFFFF, 0x100000000, 2**40 + 3)
EVENT_KEYS = (
    "order:BTCUSD:0",
    "order:US100:1",
    "close:US100:2026-12-04T14:30:00",
    "close:US500:42",
    "entry:long:7",
)


def _entropy_of_seed_bytes(raw: bytes) -> int:
    return int.from_bytes(raw[:16], byteorder="big")


def _seed_state(entropy: int) -> dict[str, Any]:
    generator = np.random.default_rng(entropy)
    state = generator.bit_generator.state["state"]
    words = np.random.SeedSequence(entropy).generate_state(4, np.uint64)
    return {
        "entropy": str(entropy),
        "words": [str(int(word)) for word in words],
        "state": str(int(state["state"])),
        "inc": str(int(generator.bit_generator.state["state"]["inc"])),
    }


def _draw_sequence(entropy: int, rng: random.Random, count: int) -> list[list[int]]:
    generator = np.random.default_rng(entropy)
    draws: list[list[int]] = []
    for _ in range(count):
        bound = rng.choice(BOUNDS)
        value = int(generator.integers(0, bound))
        draws.append([bound, value])
    return draws


def _event_keyed(seed: int, key: str) -> dict[str, Any]:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    entropy = _entropy_of_seed_bytes(digest)
    generator = np.random.default_rng(entropy)
    latency = int(generator.integers(0, MAX_LATENCY_NS))
    return {"seed": seed, "key": key, "entropy": str(entropy), "latency_ns": latency}


def build_document() -> dict[str, Any]:
    rng = random.Random(SEED)
    seed_cases = []
    for index in range(16):
        entropy = _entropy_of_seed_bytes(hashlib.sha256(f"seed-{index}".encode()).digest())
        seed_cases.append(_seed_state(entropy))
    seed_cases.append(_seed_state(0))
    seed_cases.append(_seed_state(1))
    integer_cases = []
    for index in range(8):
        entropy = _entropy_of_seed_bytes(hashlib.sha256(f"draws-{index}".encode()).digest())
        integer_cases.append({"entropy": str(entropy), "draws": _draw_sequence(entropy, rng, 160)})
    event_cases = [_event_keyed(SEED + index, key) for index, key in enumerate(EVENT_KEYS)]
    return {
        "schema": "numpy_random_v1",
        "numpy_version": np.__version__,
        "seed_sequence": seed_cases,
        "integers": integer_cases,
        "event_keyed": event_cases,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
