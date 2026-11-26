"""Command-line driver for the engine-reuse spike.

Two interpreters are used. The minimal engine and the record comparison run in
the repository venv. The NautilusTrader contender runs in its own venv that has
``nautilus_trader`` installed. Each run writes one JSON document of per-step
records. ``compare`` reads two such documents, so no interpreter imports both
engines.

Examples::

    python -m planning.native_modernization.engine_reuse.spike run --engine minimal --scenario micro_ambiguous_v1 --out OUT.json
    python -m planning.native_modernization.engine_reuse.spike compare --left A.json --right B.json --out REPORT.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contract import SpikeConfig, StepRecord
from .fixture import BarTape, load_bar_tape
from .tape import load_tape

REPO_FIXTURES = Path("planning/native_modernization/engine_reuse/fixtures")
MAIN_CSV = "tape_m1_120.csv"
MAIN_CSV_SHA256 = "0d1a11fb5d9ae642c42fb4f01953c3e8431ed528a1beb7f7ba3ef05b059d3d16"
FLOAT_TOL = 1e-6
REWARD_TOL = 1e-9


@dataclass(frozen=True)
class Scenario:
    """One fixed bar tape, action tape and configuration."""

    name: str
    bars_csv: str
    bars_sha256: str | None
    tape_json: str
    config: SpikeConfig


def scenarios(root: Path) -> dict[str, Scenario]:
    """Return the named scenarios.

    Args:
        root: Repository root that contains the fixtures directory.

    Returns:
        Mapping from scenario name to scenario.
    """
    fx = root / REPO_FIXTURES
    main_cfg = SpikeConfig()
    return {
        "micro_ambiguous_v1": Scenario(
            "micro_ambiguous_v1",
            str(fx / "micro_ambiguous_v1.csv"),
            None,
            str(fx / "tape_micro_ambiguous_v1.json"),
            main_cfg,
        ),
        "micro_gap_breach_v1": Scenario(
            "micro_gap_breach_v1",
            str(fx / "micro_gap_breach_v1.csv"),
            None,
            str(fx / "tape_micro_gap_breach_v1.json"),
            SpikeConfig(daily_loss_limit=20.0),
        ),
        "micro_gap_maxloss_v1": Scenario(
            "micro_gap_maxloss_v1",
            str(fx / "micro_gap_breach_v1.csv"),
            None,
            str(fx / "tape_micro_gap_breach_v1.json"),
            SpikeConfig(max_loss_limit=20.0),
        ),
        "micro_gap_stop_sibling_v1": Scenario(
            "micro_gap_stop_sibling_v1",
            str(fx / "micro_gap_stop_sibling_v1.csv"),
            None,
            str(fx / "tape_micro_gap_stop_sibling_v1.json"),
            main_cfg,
        ),
        "micro_session_gap_target_v1": Scenario(
            "micro_session_gap_target_v1",
            str(fx / "micro_session_gap_target_v1.csv"),
            None,
            str(fx / "tape_micro_session_gap_target_v1.json"),
            main_cfg,
        ),
        "main_structured_119": Scenario(
            "main_structured_119",
            str(fx / MAIN_CSV),
            MAIN_CSV_SHA256,
            str(fx / "tape_main_structured_119.json"),
            main_cfg,
        ),
        "main_random_119": Scenario(
            "main_random_119",
            str(fx / MAIN_CSV),
            MAIN_CSV_SHA256,
            str(fx / "tape_main_random_119.json"),
            main_cfg,
        ),
        "main_structured_floor18": Scenario(
            "main_structured_floor18",
            str(fx / MAIN_CSV),
            MAIN_CSV_SHA256,
            str(fx / "tape_main_structured_119.json"),
            SpikeConfig(daily_loss_limit=18.0),
        ),
    }


def record_to_json(record: StepRecord) -> dict[str, Any]:
    """Convert a record to a JSON-serialisable dict.

    Args:
        record: Step record.

    Returns:
        Plain dict with keys in a fixed order.
    """
    return {
        "valuation_bar": record.valuation_bar,
        "action": record.action,
        "mask": list(record.mask),
        "fills": [
            {
                "key": f.key.as_list(),
                "reason": f.reason,
                "direction": f.direction,
                "lots": f.lots,
                "price": f.price,
                "cost": f.cost,
            }
            for f in record.fills
        ],
        "risk": [
            {
                "key": r.key.as_list(),
                "action": r.action,
                "outcome": r.outcome,
                "requested_risk": r.requested_risk,
                "capacity": r.capacity,
            }
            for r in record.risk
        ],
        "balance": record.balance,
        "equity": record.equity,
        "open_pnl": record.open_pnl,
        "session_start_equity": record.session_start_equity,
        "breach": record.breach,
        "latched": record.latched,
        "reward": record.reward,
        "observation": list(record.observation),
        "terminated": record.terminated,
        "truncated": record.truncated,
        "keys": [k.as_list() for k in record.keys],
    }


def build_engine(name: str, tape: BarTape, cfg: SpikeConfig) -> Any:
    """Instantiate a contender by name.

    Args:
        name: ``minimal`` or ``nautilus``.
        tape: Validated bar tape.
        cfg: Shared configuration.

    Returns:
        Engine object implementing the shared contract.

    Raises:
        ValueError: For an unknown engine name.
    """
    if name == "minimal":
        from .minimal_engine import MinimalEventEngine

        return MinimalEventEngine(tape, cfg)
    if name == "nautilus":
        from .nautilus_engine import NautilusTraderEngine

        return NautilusTraderEngine(tape, cfg)
    raise ValueError(f"unknown engine {name!r}")


def run_engine(engine_name: str, scenario: Scenario) -> dict[str, Any]:
    """Run one contender over one scenario and return the document.

    Args:
        engine_name: Contender name.
        scenario: Scenario to run.

    Returns:
        Document with engine identity, input digests, records and timing.
    """
    tape = load_bar_tape(Path(scenario.bars_csv), scenario.bars_sha256)
    actions = load_tape(Path(scenario.tape_json))
    engine = build_engine(engine_name, tape, scenario.config)
    t0 = time.perf_counter()
    first = engine.reset()
    records = [record_to_json(first)]
    for action in actions:
        rec = engine.step(action)
        records.append(record_to_json(rec))
        if rec.truncated:
            break
    elapsed = time.perf_counter() - t0
    return {
        "schema_version": "engine-reuse-run.v1",
        "engine": engine.name,
        "scenario": scenario.name,
        "bars_sha256": tape.sha256,
        "tape_sha256": _sha256(Path(scenario.tape_json)),
        "config": scenario.config.__dict__,
        "n_steps": len(records) - 1,
        "step_seconds_total": elapsed,
        "records": records,
    }


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_documents(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Compare two run documents field by field.

    Exact fields (bars, actions, keys, reasons, outcomes, masks, flags) must match
    exactly. Money, price and observation fields use the tolerances in this module.

    Args:
        left: Document from one contender.
        right: Document from another contender.

    Returns:
        Report with the counts of matching and differing steps and the first
        differences per field.
    """
    mismatches: dict[str, list[dict[str, Any]]] = {}
    n = min(len(left["records"]), len(right["records"]))

    def note(field: str, step: int, a: Any, b: Any) -> None:
        mismatches.setdefault(field, []).append({"step": step, "left": a, "right": b})

    if len(left["records"]) != len(right["records"]):
        note("length", -1, len(left["records"]), len(right["records"]))
    for i in range(n):
        a, b = left["records"][i], right["records"][i]
        for field in ("valuation_bar", "action", "mask", "breach", "latched", "truncated", "keys"):
            if a[field] != b[field]:
                note(field, i, a[field], b[field])
        if [(f["key"], f["reason"], f["direction"]) for f in a["fills"]] != [
            (f["key"], f["reason"], f["direction"]) for f in b["fills"]
        ]:
            note("fills_identity", i, a["fills"], b["fills"])
        for fa, fb in zip(a["fills"], b["fills"], strict=False):
            if not math.isclose(fa["price"], fb["price"], rel_tol=0.0, abs_tol=1e-9):
                note("fill_price", i, fa["price"], fb["price"])
        if [(r["key"], r["outcome"]) for r in a["risk"]] != [
            (r["key"], r["outcome"]) for r in b["risk"]
        ]:
            note("risk", i, a["risk"], b["risk"])
        for field in ("balance", "equity", "open_pnl", "session_start_equity"):
            if not math.isclose(a[field], b[field], rel_tol=0.0, abs_tol=FLOAT_TOL):
                note(field, i, a[field], b[field])
        if not math.isclose(a["reward"], b["reward"], rel_tol=0.0, abs_tol=REWARD_TOL):
            note("reward", i, a["reward"], b["reward"])
        if any(
            not math.isclose(x, y, rel_tol=0.0, abs_tol=REWARD_TOL)
            for x, y in zip(a["observation"], b["observation"], strict=True)
        ):
            note("observation", i, a["observation"], b["observation"])
    return {
        "left_engine": left["engine"],
        "right_engine": right["engine"],
        "scenario": left["scenario"],
        "steps_compared": n,
        "steps_identical": n
        - len({s["step"] for rows in mismatches.values() for s in rows if s["step"] >= 0}),
        "field_mismatch_counts": {k: len(v) for k, v in sorted(mismatches.items())},
        "first_mismatches": {k: v[:3] for k, v in sorted(mismatches.items())},
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Argument vector. Defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="engine_reuse.spike")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--engine", choices=["minimal", "nautilus"], required=True)
    run_p.add_argument("--scenario", required=True)
    run_p.add_argument("--root", default=".")
    run_p.add_argument("--out", required=True)
    cmp_p = sub.add_parser("compare")
    cmp_p.add_argument("--left", required=True)
    cmp_p.add_argument("--right", required=True)
    cmp_p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "run":
        root = Path(args.root).resolve()
        scen = scenarios(root)
        if args.scenario not in scen:
            raise SystemExit(f"unknown scenario {args.scenario!r}; choose from {sorted(scen)}")
        doc = run_engine(args.engine, scen[args.scenario])
        Path(args.out).write_text(
            json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {args.out}: {doc['n_steps']} steps, engine {doc['engine']}")
        return 0
    left = json.loads(Path(args.left).read_text(encoding="utf-8"))
    right = json.loads(Path(args.right).read_text(encoding="utf-8"))
    report = compare_documents(left, right)
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("steps_compared", "field_mismatch_counts")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
