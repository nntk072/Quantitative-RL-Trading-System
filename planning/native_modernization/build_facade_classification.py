"""Classify the selectable variants for the native facade (NATIVE-ENVIRONMENT, plan section 15).

Every variant of ``config/variant_catalog.yaml`` gets its named refusals from two sources: its design overrides
and the production defaults (``simulation.environment.native_facade.variant_refusals``), and the native
construction probe (``probe_variant_native._probe_one``), which builds the real native environment. A variant
is refused when either source names a feature. A variant that neither refuses nor is named is a parity
candidate: it constructs natively but has not yet passed a step-level parity run. Variants that do not
resolve are recorded as unresolved. Run: ``python planning/native_modernization/build_facade_classification.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from planning.native_modernization.probe_variant_native import PROBE_VAE_PATH, _probe_one

from configuration.configuration_loader import load_config
from simulation.environment.native_facade import variant_refusals
from training.configuration.variant_resolution import (
    DEFAULT_BASE,
    PROJECT_ROOT,
    load_experiments,
    resolve_effective_variant,
)

OUT = Path(__file__).resolve().parent / "facade_classification.json"


def build() -> dict[str, object]:
    rows: list[dict[str, object]] = []
    catalog: list[dict[str, Any]] = load_experiments()["variants"]
    for variant in catalog:
        name = variant["name"]
        try:
            effective = resolve_effective_variant(name, vae_path=PROBE_VAE_PATH)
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
        overrides = [f"{key}={value}" for key, value in effective.design_overrides.items()]
        base = str(effective.parameters.get("base_config", {}).get("path", DEFAULT_BASE))
        cfg = load_config(overrides, config_path=PROJECT_ROOT / base)
        named = variant_refusals(
            effective.design_overrides,
            observation_schema_version=str(cfg.env.get("observation_schema_version")),
            entry_state_observation=bool(cfg.env.get("entry_state_observation", True)),
        )
        probe = _probe_one(name)
        named = list(dict.fromkeys([*named, *probe["named"]]))
        if named:
            status = "refused"
        elif probe["outcome"] == "constructed":
            status = "parity_candidate"
        else:
            status = "unresolved"
        rows.append(
            {
                "variant": name,
                "status": status,
                "reason": None
                if status != "unresolved"
                else f"{probe['outcome']}: {probe['detail']}",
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
