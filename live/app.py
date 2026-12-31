"""Command-line application for the live runtime (FINAL-PRODUCT-APPLICATION).

Commands:

- ``paper``: Run the live contract against the mock broker from a quote file and an intent file,
  write the event log and metrics, and print the SLO verdicts.
- ``status``: Verify an event log and summarise it by record kind.
- ``halt``: Raise the operator emergency halt with a reason.
- ``resume``: Clear the operator emergency halt file.
- ``product-gate``: Check that every required artifact of the product gate is present.
- ``watchdog``: Evaluate one timestamped health snapshot against an explicit policy file.

Paper mode is the only mode in this application: it uses the mock broker and never connects to a
broker. Live activation is a separate operator decision outside this program.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from live.contract.event_log import EventLog, EventLogError
from live.contract.mock_broker import MockBroker
from live.contract.risk_gate import RiskGate, RiskLimits
from live.contract.runtime import LiveExecutionRuntime
from live.contract.value_objects import MarketQuote, OrderIntent, OrderKind, Side
from live.operability.halt import EmergencyHalt
from live.operability.logging import StructuredLogger
from live.operability.metrics import Registry
from live.operability.slo import Objective, evaluate
from live.operability.watchdog import (
    DriftStatus,
    HealthSnapshot,
    TimedEvidence,
    WatchdogPolicy,
    evaluate_watchdog,
)

REPO = Path(__file__).resolve().parents[1]
REQUIRED_RUNBOOKS = (
    "broker_disconnect.md",
    "broker_outage.md",
    "data_gap.md",
    "corrupt_checkpoint.md",
    "database_restore.md",
    "emergency_halt.md",
)


def _read_quotes(path: Path) -> list[MarketQuote]:
    """Read market quotes from a CSV file, one quote per row.

    Args:
        path: CSV file of quotes.

    Returns:
        Quotes in file order.
    """
    quotes: list[MarketQuote] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            quotes.append(
                MarketQuote(
                    symbol=row["symbol"],
                    bid_ticks=int(row["bid_ticks"]),
                    ask_ticks=int(row["ask_ticks"]),
                    source_ns=int(row["time_ns"]),
                    receive_ns=int(row["time_ns"]),
                    sequence=index,
                )
            )
    return quotes


def _read_intents(path: Path) -> list[tuple[int, OrderIntent]]:
    """Read timestamped order intents from a JSON file.

    Args:
        path: JSON file holding a list of intent rows.

    Returns:
        Pairs of (timestamp in nanoseconds, order intent) in file order.
    """
    rows = json.loads(path.read_text(encoding="utf-8"))
    intents: list[tuple[int, OrderIntent]] = []
    for row in rows:
        intents.append(
            (
                int(row["at_ns"]),
                OrderIntent(
                    client_order_id=row["client_order_id"],
                    symbol=row["symbol"],
                    side=Side(row["side"]),
                    kind=OrderKind(row["kind"]),
                    lots=int(row["lots"]),
                    limit_ticks=row.get("limit_ticks"),
                    created_ns=int(row["at_ns"]),
                    expires_ns=int(row.get("expires_ns", 0)),
                ),
            )
        )
    return intents


def run_paper(args: argparse.Namespace) -> int:
    """Run the paper session and print the SLO verdicts. Returns the exit status.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Process exit status.
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logger = StructuredLogger(stream=(out / "runtime.log").open("a", encoding="utf-8"))
    registry = Registry()
    sent = registry.counter("qrl_orders_sent_total", "Orders admitted and sent to the broker.")
    refused = registry.counter("qrl_orders_refused_total", "Orders refused by the risk gate.")
    lag = registry.histogram(
        "qrl_quote_lag_ns",
        "Receive minus source time of market quotes, in nanoseconds.",
        (1e6, 1e7, 1e8, 1e9),
    )
    lag_gauge = registry.gauge("qrl_breach_latched", "1 when the daily-loss breach latch is set.")
    broker = MockBroker(fill_at_limit=True)
    broker.set_balance(args.start_equity_cents)
    gate = RiskGate(
        RiskLimits(
            max_lots=args.max_lots,
            min_lots=1,
            max_quote_age_ns=args.max_quote_age_ns,
            max_clock_skew_ns=args.max_clock_skew_ns,
            tick_size_ticks=args.tick_size_ticks,
            max_orders_per_minute=args.max_orders_per_minute,
        )
    )
    runtime = LiveExecutionRuntime.open(
        broker=broker,
        gate=gate,
        log_path=out / "events.jsonl",
        session_start_equity_cents=args.start_equity_cents,
        daily_loss_limit_cents=args.daily_loss_limit_cents,
        max_heartbeat_gap_ns=args.max_heartbeat_gap_ns,
    )
    runtime.halt_switch = EmergencyHalt(out / "HALT")
    try:
        runtime.process(0)  # first reconciliation clears the start-up halt when clean
        quotes = _read_quotes(Path(args.quotes))
        intents = _read_intents(Path(args.intents))
        for quote in quotes:
            broker.now_ns = quote.receive_ns
            lag.observe(float(quote.receive_ns - quote.source_ns))
            broker.feed_quote(quote)
            runtime.state.latest_quote[quote.symbol] = quote
            runtime.process(quote.receive_ns)
            for at_ns, intent in intents:
                if at_ns == quote.receive_ns:
                    # The paper intent-file schema has no trusted action class or
                    # timestamped OMS/drift health source. Keep it explicitly
                    # unclassified so the runtime refuses it before broker dispatch.
                    result = runtime.submit(intent, quote.receive_ns, dispatch_action=None)
                    if result.outcome == "sent":
                        sent.inc()
                    else:
                        refused.inc()
                    logger.event(
                        "submit",
                        client_order_id=intent.client_order_id,
                        outcome=result.outcome,
                        reason=result.reason,
                    )
            lag_gauge.set(1.0 if gate.breached else 0.0)
        runtime.process(quotes[-1].receive_ns if quotes else 0)
    finally:
        runtime.close()
    (out / "metrics.prom").write_text(registry.render(), encoding="utf-8")
    verdicts = evaluate(
        [
            Objective("refusals_bounded", "qrl_orders_refused_total", "<=", args.max_refusals),
            Objective("quote_lag_bounded", "qrl_quote_lag_ns", "<=", args.max_mean_quote_lag_ns),
        ],
        registry,
    )
    print(json.dumps([asdict(v) for v in verdicts], sort_keys=True))
    return 0 if all(v.status == "pass" for v in verdicts) else 2


def run_status(args: argparse.Namespace) -> int:
    """Verify the log and print its record counts. Returns 0 when the log verifies.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Process exit status; 0 when the log verifies.
    """
    try:
        log = EventLog(Path(args.log))
    except EventLogError as exc:
        print(json.dumps({"verified": False, "reason": str(exc)}))
        return 3
    counts: dict[str, int] = {}
    for record in log.records:
        counts[record.kind] = counts.get(record.kind, 0) + 1
    print(
        json.dumps({"verified": True, "records": len(log.records), "kinds": counts}, sort_keys=True)
    )
    return 0


def run_halt(args: argparse.Namespace) -> int:
    """Raise the operator halt file.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Process exit status.
    """
    EmergencyHalt(Path(args.halt_file)).raise_halt(args.reason)
    print(json.dumps({"halted": True, "reason": args.reason}))
    return 0


def run_resume(args: argparse.Namespace) -> int:
    """Clear the operator halt file.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Process exit status.
    """
    EmergencyHalt(Path(args.halt_file)).clear()
    print(json.dumps({"halted": False}))
    return 0


def run_product_gate(args: argparse.Namespace) -> int:
    """Check that the required product artifacts exist. Returns 0 only when all are present.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Process exit status; 0 only when every required artifact is present.
    """
    missing: list[str] = []
    for name in REQUIRED_RUNBOOKS:
        if not (REPO / "docs" / "operations" / "runbooks" / name).is_file():
            missing.append(f"runbook:{name}")
    for required in (
        "live/contract/runtime.py",
        "live/contract/risk_gate.py",
        "live/contract/reconcile.py",
        "live/control_plane/migrations/0001_init.sql",
        "live/operability/slo.py",
    ):
        if not (REPO / required).is_file():
            missing.append(required)
    report = {"ready": not missing, "missing": missing}
    print(json.dumps(report, sort_keys=True))
    return 0 if not missing else 4


def _parse_timed_evidence(raw: Any) -> TimedEvidence | None:
    """Decode one optional timed health observation from a JSON mapping.

    Args:
        raw: JSON object with ``source_id``, ``value``, and ISO-8601 ``observed_at``, or ``None``.

    Returns:
        Decoded ``TimedEvidence``, or ``None`` when ``raw`` is ``None``.

    Raises:
        ValueError: If ``raw`` is not a valid mapping or contains invalid fields.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("timed evidence entry must be a JSON object")
    source_id = raw.get("source_id")
    value = raw.get("value")
    observed_at = raw.get("observed_at")
    if (
        not isinstance(source_id, str)
        or not isinstance(value, bool)
        or not isinstance(observed_at, str)
    ):
        raise ValueError("timed evidence requires string source_id, bool value, and observed_at")
    return TimedEvidence(
        source_id=source_id,
        value=value,
        observed_at=datetime.fromisoformat(observed_at),
    )


def run_watchdog(args: argparse.Namespace) -> int:
    """Evaluate one timestamped health snapshot in a separate fail-closed process.

    Never synthesizes timestamps or thresholds, never clears hard latches, and never
    issues broker or risk-mutation actions.

    Args:
        args: Parsed command-line arguments containing ``policy`` and ``snapshot`` JSON paths.

    Returns:
        ``0`` only when ``entry_dispatch_allowed`` is ``True``; ``2`` otherwise.
    """
    try:
        policy_raw = json.loads(Path(args.policy).read_text(encoding="utf-8"))
        snapshot_raw = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
        if not isinstance(policy_raw, dict) or not isinstance(snapshot_raw, dict):
            raise ValueError("policy and snapshot files must contain JSON objects")
        policy = WatchdogPolicy(
            heartbeat_max_age_seconds=policy_raw["heartbeat_max_age_seconds"],
            market_data_max_age_seconds=policy_raw["market_data_max_age_seconds"],
            oms_max_age_seconds=policy_raw["oms_max_age_seconds"],
        )
        evaluated_at_raw = snapshot_raw.get("evaluated_at")
        if not isinstance(evaluated_at_raw, str):
            raise ValueError("snapshot requires an ISO-8601 evaluated_at string")
        drift_raw = snapshot_raw.get("drift_status")
        drift_status = None if drift_raw is None else DriftStatus(drift_raw)
        hard_latch_raw = snapshot_raw.get("hard_latch_active")
        if hard_latch_raw is not None and not isinstance(hard_latch_raw, bool):
            raise ValueError("hard_latch_active must be boolean or null")
        snapshot = HealthSnapshot(
            evaluated_at=datetime.fromisoformat(evaluated_at_raw),
            heartbeat=_parse_timed_evidence(snapshot_raw.get("heartbeat")),
            market_data=_parse_timed_evidence(snapshot_raw.get("market_data")),
            oms_ready=_parse_timed_evidence(snapshot_raw.get("oms_ready")),
            hard_latch_active=hard_latch_raw,
            drift_status=drift_status,
        )
        decision = evaluate_watchdog(snapshot, policy)
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        print(
            json.dumps(
                {
                    "entry_dispatch_allowed": False,
                    "reasons": ["invalid_watchdog_input"],
                    "heartbeat_age_seconds": None,
                    "market_data_age_seconds": None,
                    "oms_age_seconds": None,
                },
                sort_keys=True,
            )
        )
        return 2
    print(json.dumps(asdict(decision), sort_keys=True))
    return 0 if decision.entry_dispatch_allowed else 2


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for every command.

    Returns:
        Parser with every command registered.
    """
    parser = argparse.ArgumentParser(prog="qrl-live", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    paper = sub.add_parser("paper", help="run the paper session against the mock broker")
    paper.add_argument("--quotes", required=True)
    paper.add_argument("--intents", required=True)
    paper.add_argument("--out", required=True)
    paper.add_argument("--start-equity-cents", type=int, required=True)
    paper.add_argument("--daily-loss-limit-cents", type=int, required=True)
    paper.add_argument("--max-lots", type=int, required=True)
    paper.add_argument("--max-quote-age-ns", type=int, required=True)
    paper.add_argument("--max-clock-skew-ns", type=int, required=True)
    paper.add_argument("--max-heartbeat-gap-ns", type=int, required=True)
    paper.add_argument("--tick-size-ticks", type=int, default=1)
    paper.add_argument("--max-orders-per-minute", type=int, required=True)
    paper.add_argument("--max-refusals", type=int, required=True)
    paper.add_argument("--max-mean-quote-lag-ns", type=float, required=True)
    paper.set_defaults(func=run_paper)

    status = sub.add_parser("status", help="verify and summarise an event log")
    status.add_argument("--log", required=True)
    status.set_defaults(func=run_status)

    halt = sub.add_parser("halt", help="raise the operator emergency halt")
    halt.add_argument("--halt-file", required=True)
    halt.add_argument("--reason", required=True)
    halt.set_defaults(func=run_halt)

    resume = sub.add_parser("resume", help="clear the operator emergency halt file")
    resume.add_argument("--halt-file", required=True)
    resume.set_defaults(func=run_resume)

    gate = sub.add_parser("product-gate", help="check the required product artifacts")
    gate.set_defaults(func=run_product_gate)

    watchdog = sub.add_parser(
        "watchdog", help="evaluate one timestamped health snapshot against an explicit policy"
    )
    watchdog.add_argument("--policy", required=True)
    watchdog.add_argument("--snapshot", required=True)
    watchdog.set_defaults(func=run_watchdog)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command named on the command line.

    Args:
        argv: Arguments without the program name; defaults to ``sys.argv[1:]``.

    Returns:
        The process exit status.
    """
    args = build_parser().parse_args(argv)
    result: Any = args.func(args)
    return int(result)


if __name__ == "__main__":
    sys.exit(main())
