"""Reconciliation against the broker, which is the source of truth.

The local ledger never invents a fill. ``reconcile`` compares the net lots the runtime derived from
applied executions with the broker's positions. Any difference is a mismatch, and the runtime halts
on it. Executions the broker reports for an order the runtime does not know are reported as orphans
and are not applied to any position until an operator reviews them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from live.contract.value_objects import PositionSnapshot


@dataclass(frozen=True, slots=True)
class PositionMismatch:
    """One symbol whose local and broker net lots differ."""

    symbol: str
    local_lots: int
    broker_lots: int


@dataclass(slots=True)
class ReconciliationReport:
    """Result of one reconciliation pass.

    Attributes:
        mismatches: Symbols whose positions differ.
        orphan_execution_ids: Broker fills for orders the runtime does not know.
    """

    mismatches: list[PositionMismatch] = field(default_factory=list)
    orphan_execution_ids: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        """True when there is no mismatch and no orphan execution.

        Returns:
            True when there is no mismatch and no orphan execution.
        """
        return not self.mismatches and not self.orphan_execution_ids


def reconcile(
    local_net_lots: dict[str, int],
    broker_positions: list[PositionSnapshot],
    orphan_execution_ids: list[str],
) -> ReconciliationReport:
    """Compare local and broker positions and report every difference.

    Args:
        local_net_lots: Signed lots per symbol, derived from applied executions only.
        broker_positions: The broker's positions.
        orphan_execution_ids: Fill identifiers the runtime could not attribute to an order.

    Returns:
        The reconciliation report, sorted by symbol.
    """
    broker = {position.symbol: position.net_lots for position in broker_positions}
    report = ReconciliationReport(orphan_execution_ids=sorted(orphan_execution_ids))
    for symbol in sorted(set(local_net_lots) | set(broker)):
        local = local_net_lots.get(symbol, 0)
        remote = broker.get(symbol, 0)
        if local != remote:
            report.mismatches.append(PositionMismatch(symbol, local, remote))
    return report
