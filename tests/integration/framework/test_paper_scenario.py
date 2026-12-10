"""Paper-mode scenario across the layers (B11). Skipped unless ``PGDSN`` is set (disposable database).

One seeded 600-bar episode runs through the native environment. Its ledger (accepted orders and fills) is recorded
in the PostgreSQL control plane, idempotently, and counted on the metrics endpoint registry; SLO objectives are then
evaluated. A published quote partition is read back as the data-store check, when the partition directory is given by
``QUOTE_PARTS``. Output: one summary JSON in ``tmp_path``. No market values are written.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

psycopg = pytest.importorskip("psycopg")
qrl_native = pytest.importorskip("qrl_native")

DSN = os.environ.get("PGDSN")
if not DSN:
    pytest.skip(
        "PGDSN not set: paper scenario needs a disposable PostgreSQL database",
        allow_module_level=True,
    )

from tests.unit.native_environment import env_differential_cases as cases  # noqa: E402
from tests.unit.native_environment.reference_env_oracle import run_reference  # noqa: E402

from live.control_plane.migration_runner import migrate  # noqa: E402
from live.control_plane.repository import FillStore, IntentStore  # noqa: E402
from live.operability.metrics import Registry  # noqa: E402
from live.operability.slo import Objective, evaluate  # noqa: E402

EPISODE_BARS = 600


def _native_ledger() -> tuple[list[dict[str, Any]], float]:
    case = cases._walk_case("paper_scenario", cases._spec(), 11, EPISODE_BARS, None, 1)
    want = run_reference(case)
    env = qrl_native.TradingEnvironment(
        case["spec"],
        case["bars"],
        case["features"],
        case["session_ids"],
        "full",
        case.get("day_ids"),
    )
    env.reset(case["seed"])
    for record in want["records"]:
        if record["status"] == "ok":
            env.step(case["actions"][record["action_index"]])
    return env.ledger(), float(want["final_equity_cents"])


def _data_store_check() -> dict[Any, Any]:
    parts = os.environ.get("QUOTE_PARTS")
    if not parts or not Path(parts).is_dir():
        return {"checked": False, "reason": "QUOTE_PARTS not set"}
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    first = sorted(Path(parts).glob("quotes_part_*.parquet"))[0]
    rows = pq.ParquetFile(first).metadata.num_rows
    return {"checked": True, "partition": first.name, "rows": rows, "readable": rows > 0}


def test_paper_scenario_crosses_the_layers(tmp_path: Path) -> None:
    ledger, final_equity = _native_ledger()
    accepted = [e for e in ledger if e["kind"] == "accepted"]
    fills = [e for e in ledger if e["kind"] == "fill"]
    assert accepted and fills, "scenario must produce at least one accepted order and one fill"

    registry = Registry()
    intents_c = registry.counter("paper_intents_recorded_total", "intents stored once")
    fills_c = registry.counter("paper_fills_recorded_total", "fills stored once")

    with psycopg.connect(DSN) as conn:
        migrate(conn)
        conn.execute(
            "TRUNCATE intents, fills, outbox, control_leases, attempts, runs RESTART IDENTITY CASCADE"
        )
        conn.execute(
            "INSERT INTO runs (run_id, manifest_sha256) VALUES ('paper-run', %s)", ("b" * 64,)
        )
        conn.commit()
        intent_store = IntentStore(conn)
        fill_store = FillStore(conn)
        orders: dict[int, dict[str, Any]] = {}
        for entry in accepted + fills:
            orders.setdefault(int(entry["order_id"]), entry)
        for order_id, entry in sorted(orders.items()):
            side = str(entry["side"])
            if intent_store.record(
                f"order-{order_id}",
                "paper-run",
                "US100.cash",
                side,
                "market",
                int(entry["lots"]),
                None,
            ):
                intents_c.inc()
        conn.commit()
        for entry in fills:
            if fill_store.record(
                f"exec-{entry['time_ns']}-{entry['seq']}-{entry['order_id']}",
                f"order-{entry['order_id']}",
                int(entry["lots"]),
                int(entry["price_ticks"]),
                int(entry["seq"]),
            ):
                fills_c.inc()
        conn.commit()
        # Idempotency: a repeat of the whole ledger stores nothing new.
        repeated = sum(
            1
            for entry in fills
            if fill_store.record(
                f"exec-{entry['time_ns']}-{entry['seq']}-{entry['order_id']}",
                f"order-{entry['order_id']}",
                int(entry["lots"]),
                int(entry["price_ticks"]),
                int(entry["seq"]),
            )
        )
        conn.commit()
        stored = conn.execute("SELECT count(*) FROM fills").fetchone()[0]
    assert repeated == 0
    assert stored == len(fills)

    verdicts = evaluate(
        [
            Objective("no duplicate fills", "paper_fills_recorded_total", "<=", float(len(fills))),
            Objective("at least one intent", "paper_intents_recorded_total", ">=", 1.0),
        ],
        registry,
    )
    assert all(v.status == "pass" for v in verdicts), verdicts

    summary = {
        "scope": "counts and verdicts only; no prices or quotes written",
        "episode_bars": EPISODE_BARS,
        "accepted_orders": len(accepted),
        "fills": len(fills),
        "control_plane_fills_stored": stored,
        "repeat_fills_stored": repeated,
        "final_equity_cents": final_equity,
        "slo": [v.status for v in verdicts],
        "data_store": _data_store_check(),
    }
    (tmp_path / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8"
    )
