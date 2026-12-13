# Runbook: emergency halt

**Purpose.** Stop all new risk immediately, from any shell, with no running process needed.

**Raise.** `qrl-live halt --halt-file <out>/HALT --reason "<why>"`. The runtime checks this file before
every submit and on every reconciliation, so no new order leaves while it exists.

**What the halt does not do.** It does not cancel resting orders and it does not flatten positions.
Those actions need an operator decision against the broker, taken on the broker's console, and are
recorded in the run notes.

**Clear.** `qrl-live resume --halt-file <out>/HALT` removes the file. A halt raised by the broker's
own reconciliation stays until the runtime's next clean reconciliation.

**Drill.** Once per release: raise the halt in paper mode, confirm that a submit is refused with
`operator_halt`, clear it, and confirm the next submit is admitted.
