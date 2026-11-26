"""Fixture, tape and manifest checks for the engine-reuse trial."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from planning.native_modernization.engine_reuse.fixture import generate_bar_csv, load_bar_tape
from planning.native_modernization.engine_reuse.spike import MAIN_CSV_SHA256
from planning.native_modernization.engine_reuse.tape import load_tape, write_tape

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "planning/native_modernization/engine_reuse/fixtures"


def test_manifest_digests_match_every_committed_fixture() -> None:
    manifest = json.loads((FIXTURES / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "engine-reuse-fixture-manifest.v1"
    for name, entry in manifest["files"].items():
        data = (FIXTURES / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], name
        assert len(data) == entry["bytes"], name
    on_disk = {p.name for p in FIXTURES.iterdir() if p.name != "MANIFEST.json"}
    assert on_disk == set(manifest["files"]), "fixture set differs from the manifest"


def test_generator_reproduces_the_committed_main_fixture(tmp_path: Path) -> None:
    digest = generate_bar_csv(tmp_path / "tape.csv", n_bars=120, seed=42)
    assert digest == MAIN_CSV_SHA256
    tape = load_bar_tape(FIXTURES / "tape_m1_120.csv", MAIN_CSV_SHA256)
    assert len(tape) == 120
    assert (tape.ts_ns[1:] - tape.ts_ns[:-1] == 60_000_000_000).all()


def test_loader_fails_closed_on_digest_mismatch() -> None:
    with pytest.raises(ValueError, match="digest mismatch"):
        load_bar_tape(FIXTURES / "tape_m1_120.csv", "0" * 64)


def _write(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "bars.csv"
    path.write_text("timestamp_utc,open,high,low,close,volume\n" + "\n".join(rows) + "\n")
    return path


def test_loader_rejects_non_utc_timestamps(tmp_path: Path) -> None:
    path = _write(tmp_path, ["2025-01-06T13:30:00,20000,20001,19999,20000,1"])
    with pytest.raises(ValueError, match="UTC"):
        load_bar_tape(path)


def test_loader_rejects_unordered_timestamps(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        [
            "2025-01-06T13:31:00Z,20000,20001,19999,20000,1",
            "2025-01-06T13:30:00Z,20000,20001,19999,20000,1",
        ],
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        load_bar_tape(path)


def test_loader_rejects_ohlc_bounds_violation(tmp_path: Path) -> None:
    path = _write(tmp_path, ["2025-01-06T13:30:00Z,20000,19990,19999,20000,1"])
    with pytest.raises(ValueError, match="OHLC bounds"):
        load_bar_tape(path)


def test_loader_rejects_non_finite_prices(tmp_path: Path) -> None:
    path = _write(tmp_path, ["2025-01-06T13:30:00Z,nan,20001,19999,20000,1"])
    with pytest.raises(ValueError, match="finite and positive"):
        load_bar_tape(path)


def test_tape_loader_rejects_bad_codes_and_digest(tmp_path: Path) -> None:
    write_tape(tmp_path / "t.json", "bad", [0, 1, 4], "test")
    with pytest.raises(ValueError, match="outside 0..3"):
        load_tape(tmp_path / "t.json")
    write_tape(tmp_path / "u.json", "ok", [0, 1, 2], "test")
    with pytest.raises(ValueError, match="digest mismatch"):
        load_tape(tmp_path / "u.json", expected_sha256="f" * 64)


def test_committed_tapes_have_declared_lengths() -> None:
    assert len(load_tape(FIXTURES / "tape_main_structured_119.json")) == 119
    assert len(load_tape(FIXTURES / "tape_main_random_119.json")) == 119
    assert len(load_tape(FIXTURES / "tape_micro_ambiguous_v1.json")) == 8
