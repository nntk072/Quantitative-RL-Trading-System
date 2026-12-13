"""Classify the selectable variants for the native facade (NATIVE-ENVIRONMENT, plan section 15).

Every resolvable variant of ``config/variant_catalog.yaml`` gets its named refusals from its design
overrides and the production defaults (``simulation.environment.native_facade.variant_refusals``). A
variant with no refusal would be a parity candidate; none exists yet, so the table records every variant as
refused with its names. Variants that do not resolve (the VAE variant needs a checkpoint) are recorded as
unresolved. Run: ``python planning/native_modernization/build_facade_classification.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from simulation.environment.native_facade import variant_refusals
from training.configuration.variant_resolution import load_experiments, resolve_effective_variant

OUT = Path(__file__).resolve().parent / "facade_classification.json"


def build() -> dict[str, object]:
    rows: list[dict[str, object]] = []
    catalog: list[dict[str, Any]] = load_experiments()["variants"]
    for variant in catalog:
        name = variant["name"]
        try:
            effective = resolve_effective_variant(name)
        except Exception as exc:  # the variant needs an input that is not available here
            rows.append(
                {
                    "variant": name,
                    "status": "unresolved",
                    "reason": type(exc).__name__,
                    "refusals": [],
                }
            )
            continue
        named = variant_refusals(effective.design_overrides)
        rows.append(
            {
                "variant": name,
                "status": "refused" if named else "parity_candidate",
                "reason": None,
                "refusals": named,
            }
        )
    counts: dict[str, int] = {}
    for row in rows:
        status = str(row["status"])
        counts[status] = counts.get(status, 0) + 1
    return {"version": 1, "counts": counts, "variants": rows}


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
