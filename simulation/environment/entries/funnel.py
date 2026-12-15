"""Focused simulation transition service."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..market_view import FeatureRow
from ..mixin_base import RuntimeMixinBase


class EntryFunnelRuntimeMixin(RuntimeMixinBase):
    """Track entry-gate outcomes and funnel counters for diagnostics."""

    def _update_entry_funnel(
        self,
        feat_row: FeatureRow | pd.Series,
        entry_machine: Any,
        entry_diag_before: dict[str, int],
    ) -> dict[str, int]:
        """Advance the entry state machine and return this step's funnel indicators.

        Observes the step's entry evidence, marks the machine closed when it is IN_POSITION without
        a position, and reports ``bars_seen`` plus, when a state machine exists, flags for context
        availability, evidence, candidate creation, arming, trigger request, low-intensity /
        no-context / risk-floor holds (counter increases since ``entry_diag_before``), rejection and
        opened position.

        Args:
            feat_row: Feature values for the current market bar.
            entry_machine: Entry state machine, or ``None`` when disabled.
            entry_diag_before: Snapshot of the entry diagnostic counters before this step.

        Returns:
            Dict of integer indicators for this step.
        """
        entry_funnel: dict[str, int] = {"bars_seen": 1}
        if entry_machine is not None:
            prior_state = entry_machine.state
            prior_candidates = entry_machine.candidate_created
            evidence = self.entry_evidence_context(feat_row)
            entry_machine.observe(evidence)
            if entry_machine.state == "IN_POSITION" and self.position is None:
                entry_machine.mark_closed()
            entry_funnel.update(
                {
                    "strategy_context_available": int(evidence.direction in (-1, 1)),
                    "entry_evidence": int(evidence.evidence_detected),
                    "candidate_created": int(entry_machine.candidate_created > prior_candidates),
                    "candidate_armed": int(
                        entry_machine.state == "ARMED" and prior_state != "ARMED"
                    ),
                    "trigger_requested": int(self._trigger_requested_this_step),
                    "hold_low_intensity": int(
                        self._entry_diag["hold_low_intensity"]
                        > entry_diag_before.get("hold_low_intensity", 0)
                    ),
                    "hold_no_context": int(
                        self._entry_diag["hold_no_context"]
                        > entry_diag_before.get("hold_no_context", 0)
                    ),
                    "hold_risk_floor": int(
                        self._entry_diag["hold_risk_floor"]
                        > entry_diag_before.get("hold_risk_floor", 0)
                    ),
                    "entry_rejected": int(bool(self._entry_rejection_reason)),
                    "position_opened": int(self._opened_this_step),
                }
            )
        return entry_funnel


__all__ = ["EntryFunnelRuntimeMixin"]
