# Runbook: broker outage (prolonged)

**Trigger.** A disconnect that lasts beyond the operator's tolerance, or the broker announces an outage.

**Steps.**
1. Raise the emergency halt so no new risk can be sent even if the connection returns mid-decision:
   `qrl-live halt --halt-file <out>/HALT --reason "broker outage"`.
2. Cancel nothing blind. When the broker is reachable, list open orders from its console and compare
   with `qrl-live status`. The broker is the source of truth for every order and fill.
3. Once the broker reports reconcile cleanly, clear the halt file with `qrl-live resume`, then wait for
   one clean `process` cycle before any new intent is considered.
4. If positions differ from the local view and cannot be explained by the log, keep the halt in force
   and escalate to the operator. Never adjust the local ledger to match the broker by hand.
