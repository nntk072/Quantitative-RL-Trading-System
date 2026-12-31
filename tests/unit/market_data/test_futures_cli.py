"""Offline command contracts for the futures data CLI."""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest

from market_data import cli
from market_data.event_schemas import FUTURES_TRADE_SCHEMA
from market_data.futures.specs import InstrumentMaster, InstrumentSpec
from market_data.partitioned_bars import publish_futures_trade_dataset


def _published_trade_dataset(store: Path) -> Path:
    master = InstrumentMaster(
        (
            InstrumentSpec(
                instrument_id="CME.ESZ6",
                venue="CME",
                root="ES",
                contract_code="ESZ6",
                currency="USD",
                tick_size_num=1,
                tick_size_den=4,
                multiplier_num=50,
                multiplier_den=1,
                expiry_ns=None,
                first_notice_ns=None,
                last_trade_ns=None,
                session_calendar_id="CME.US_INDEX.v1",
                effective_from_ns=0,
                effective_to_ns=None,
                source_ref="fixture:instrument:v1",
            ),
        )
    )
    table = pa.table(
        {
            "event_time": pa.array(
                [dt.datetime.fromisoformat("2026-01-02T09:30:00+00:00")],
                type=pa.timestamp("ns", tz="UTC"),
            ),
            "received_at": pa.array(
                [dt.datetime.fromisoformat("2026-01-02T09:30:00.000001+00:00")],
                type=pa.timestamp("ns", tz="UTC"),
            ),
            "available_at": pa.array(
                [dt.datetime.fromisoformat("2026-01-02T09:30:00.000002+00:00")],
                type=pa.timestamp("ns", tz="UTC"),
            ),
            "source_sequence": pa.array([1], type=pa.int64()),
            "event_index": pa.array([0], type=pa.int64()),
            "instrument_id": ["CME.ESZ6"],
            "venue": ["CME"],
            "source_id": ["fixture"],
            "channel_id": ["CME:1"],
            "schema_id": ["futures-trade-v2"],
            "price_ticks": pa.array([-1], type=pa.int64()),
            "quantity": pa.array([2], type=pa.int64()),
            "source_flags": pa.array([0], type=pa.int32()),
        },
        schema=FUTURES_TRADE_SCHEMA,
    )
    return publish_futures_trade_dataset(
        table,
        store,
        instrument_master=master,
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256="a" * 64,
        request_sha256="b" * 64,
        source_version="test-v1",
    ).path


def test_futures_fetch_rejects_missing_budget_before_any_source_call(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    invoked = False

    def forbidden_source() -> None:
        nonlocal invoked
        invoked = True

    monkeypatch.setattr(cli, "_futures_fetch_source", forbidden_source, raising=False)
    monkeypatch.setattr(sys, "argv", ["qrl-data", "futures-fetch", "--approve-cost"])
    with pytest.raises(SystemExit):
        cli.main()
    assert invoked is False
    assert "--budget-usd" in capsys.readouterr().err


def test_futures_fetch_dry_run_needs_explicit_budget_and_approval(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["qrl-data", "futures-fetch", "--dry-run", "--budget-usd", "5", "--approve-cost"],
    )
    cli.main()
    assert json.loads(capsys.readouterr().out) == {
        "command": "futures-fetch",
        "status": "quote-unavailable",
        "budget_usd": 5.0,
        "quoted_usd": None,
        "download_started": False,
        "reason": "provider quote and request scope are unavailable in this offline CLI slice",
    }


@pytest.mark.parametrize("budget", ["0", "-1", "nan", "inf"])
def test_futures_fetch_rejects_nonpositive_or_nonfinite_budget(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], budget: str
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["qrl-data", "futures-fetch", "--dry-run", "--budget-usd", budget, "--approve-cost"],
    )
    with pytest.raises(SystemExit):
        cli.main()
    assert "positive" in capsys.readouterr().err


def test_futures_validate_uses_verified_manifest_dataset(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    dataset = SimpleNamespace(identity="abc", event_kind="futures_trade", row_count=2)
    monkeypatch.setattr("market_data.partitioned_bars.resolve_dataset", lambda path: dataset)
    monkeypatch.setattr("market_data.partitioned_bars.verify_dataset", lambda resolved: None)
    monkeypatch.setattr(sys, "argv", ["qrl-data", "futures-validate", str(tmp_path)])
    cli.main()
    assert json.loads(capsys.readouterr().out)["verified"] is True


def test_futures_validate_accepts_real_manifest_backed_futures_dataset(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    dataset_root = _published_trade_dataset(tmp_path / "datasets")
    monkeypatch.setattr(sys, "argv", ["qrl-data", "futures-validate", str(dataset_root)])
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report == {
        "identity": dataset_root.name,
        "event_kind": "futures_trade",
        "row_count": 1,
        "verified": True,
    }


def test_futures_validate_fails_closed_for_corrupt_manifest_partition(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    dataset_root = _published_trade_dataset(tmp_path / "datasets")
    manifest = json.loads((dataset_root / "_manifest.json").read_text(encoding="utf-8"))
    partition_path = dataset_root / manifest["partitions"][0]["path"]
    partition_path.write_bytes(b"corrupt parquet payload")
    monkeypatch.setattr(sys, "argv", ["qrl-data", "futures-validate", str(dataset_root)])
    with pytest.raises(ValueError):
        cli.main()
    assert capsys.readouterr().out == ""


def test_futures_export_refuses_existing_target(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    dataset_root = tmp_path / "source"
    dataset_root.mkdir()
    store = tmp_path / "store"
    (store / "abc").mkdir(parents=True)
    dataset = SimpleNamespace(identity="abc", root=dataset_root)
    monkeypatch.setattr("market_data.partitioned_bars.resolve_dataset", lambda path: dataset)
    monkeypatch.setattr("market_data.partitioned_bars.verify_dataset", lambda resolved: None)
    monkeypatch.setattr(
        sys, "argv", ["qrl-data", "futures-export", str(dataset_root), "--store", str(store)]
    )
    with pytest.raises(SystemExit):
        cli.main()
    assert "cannot be overwritten" in capsys.readouterr().err


def test_futures_export_refuses_target_created_after_initial_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    dataset_root = tmp_path / "source"
    dataset_root.mkdir()
    (dataset_root / "payload").write_text("source bytes")
    store = tmp_path / "store"
    target = store / "abc"
    from market_data import partitioned_bars

    real_publish = partitioned_bars.publish_staged_directory_noreplace

    def create_raced_target_then_publish(source: Path, destination: Path) -> None:
        target.mkdir()
        real_publish(source, destination)

    monkeypatch.setattr(
        "market_data.partitioned_bars.resolve_dataset",
        lambda path: SimpleNamespace(identity="abc", root=dataset_root),
    )
    monkeypatch.setattr("market_data.partitioned_bars.verify_dataset", lambda resolved: None)
    monkeypatch.setattr(
        partitioned_bars,
        "publish_staged_directory_noreplace",
        create_raced_target_then_publish,
    )
    monkeypatch.setattr(
        sys, "argv", ["qrl-data", "futures-export", str(dataset_root), "--store", str(store)]
    )

    with pytest.raises(FileExistsError):
        cli.main()


def test_roll_ledger_cli_reports_unknown_provenance(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    records = tmp_path / "records.json"
    records.write_text("[]")
    monkeypatch.setattr("market_data.futures.specs.load_instrument_master", lambda path: object())
    monkeypatch.setattr(
        "market_data.partitioned_bars.publish_futures_roll_ledger_dataset",
        lambda table, store, **kwargs: SimpleNamespace(identity="d" * 64, row_count=0),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qrl-data",
            "futures-roll-ledger-publish",
            str(records),
            "--store",
            str(tmp_path / "store"),
            "--instrument-master",
            str(tmp_path / "master.yaml"),
            "--instrument-id",
            "CME.ESZ6",
            "--source-id",
            "fixture",
            "--raw-source-sha256",
            "a" * 64,
            "--request-sha256",
            "b" * 64,
            "--source-version",
            "fixture-v1",
            "--start-date",
            "2026-01-02",
            "--end-date-exclusive",
            "2026-01-03",
            "--calendar-id",
            "CME.US_INDEX.v1",
            "--calendar-revision-sha256",
            "e" * 64,
            "--expected-session-dates",
            "2026-01-02",
        ],
    )
    cli.main()

    assert json.loads(capsys.readouterr().out) == {
        "identity": "d" * 64,
        "row_count": 0,
        "provenance": "unknown",
        "verified": False,
    }


def test_futures_export_publishes_verified_copy_and_preserves_source(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    dataset_root = tmp_path / "source"
    dataset_root.mkdir()
    source_file = dataset_root / "payload"
    source_file.write_text("source bytes")
    store = tmp_path / "store"
    verified_paths: list[Path] = []

    def resolve(path: Path) -> SimpleNamespace:
        verified_paths.append(path)
        return SimpleNamespace(identity="abc", root=path)

    monkeypatch.setattr("market_data.partitioned_bars.resolve_dataset", resolve)
    monkeypatch.setattr("market_data.partitioned_bars.verify_dataset", lambda resolved: None)
    monkeypatch.setattr(
        sys, "argv", ["qrl-data", "futures-export", str(dataset_root), "--store", str(store)]
    )
    cli.main()
    target = store / "abc"
    assert target.joinpath("payload").read_text() == "source bytes"
    assert source_file.read_text() == "source bytes"
    assert len(verified_paths) == 2
    assert verified_paths[0] == dataset_root
    assert verified_paths[1].name == "abc"
    assert verified_paths[1].parent.parent == store
    assert verified_paths[1].parent.name.startswith(".futures-export-")
    assert json.loads(capsys.readouterr().out)["verified"] is True
    assert sorted(path.name for path in store.iterdir()) == ["abc"]


def test_futures_export_cleans_failed_staging_and_allows_retry(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    dataset_root = tmp_path / "source"
    dataset_root.mkdir()
    (dataset_root / "payload").write_text("source bytes")
    store = tmp_path / "store"
    verified_paths: list[Path] = []

    def resolve(path: Path) -> SimpleNamespace:
        verified_paths.append(path)
        return SimpleNamespace(identity="abc", root=path)

    def verify(resolved: SimpleNamespace) -> None:
        if resolved.root != dataset_root and len(verified_paths) == 2:
            raise ValueError("corrupt staged export")

    monkeypatch.setattr("market_data.partitioned_bars.resolve_dataset", resolve)
    monkeypatch.setattr("market_data.partitioned_bars.verify_dataset", verify)
    monkeypatch.setattr(
        sys, "argv", ["qrl-data", "futures-export", str(dataset_root), "--store", str(store)]
    )
    with pytest.raises(ValueError, match="corrupt staged export"):
        cli.main()
    assert not (store / "abc").exists()
    assert list(store.iterdir()) == []
    cli.main()
    assert (store / "abc" / "payload").read_text() == "source bytes"
    assert len(verified_paths) == 4
    assert json.loads(capsys.readouterr().out)["verified"] is True
