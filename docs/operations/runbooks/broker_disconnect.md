# Runbook: broker disconnect

**Trigger.** `broker_error` or `heartbeat_lost` in the event log, `qrl_breach_latched` unchanged while
no status reports arrive, or the runtime reports `operator_halt`/`no_market_data` refusals.

**Automatic behaviour.** The runtime halts the risk gate on any broker error or on silence longer than
`max_heartbeat_gap_ns`. It sends nothing while halted and keeps reconciling when the broker returns.

**Steps.**
1. Check the log: `qrl-live status --log <out>/events.jsonl`. Confirm the verification passes.
2. Confirm the broker connection from the broker's own console. Do not infer order state from the
   runtime while the connection is down.
3. Reconnect. The next `process` call polls reports, executions and positions. Reconciliation must
   report no mismatch and no orphan execution before the halt clears.
4. Review `order_violation`, `orphan_report` and `reconciliation_failed` records added during the
   outage. Each one is a decision for the operator, not an automatic fix.
5. Record the outage duration and the number of refused intents in the run notes.

**Do not.** Replay intents by hand. Each intent has a client order id; a replayed id is refused as a
duplicate, which is correct.
