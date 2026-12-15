# Training configuration

`training/configuration/` parses training CLI arguments, resolves experiment
variants, loads quality settings, and applies variant-specific configuration
overrides. `config/` remains the single source of truth for runtime settings;
this package validates and resolves those settings for a run.

Resolved configuration should make effective defaults and overrides explicit
in the run artifacts. Keep variant identity and resource assumptions aligned
with the experiment catalog. Focused checks are in `tests/unit/training/` and
`tests/unit/configuration/`.

`variant_registry.py` holds the typed component registry: selection from resolved
facts, compatibility predicates, composition of settings, identity digests and
manifest expansion. It is pure Python and loads no configuration; the resolver
performs the configuration checks.

## Module size exceptions

| Module | Reason |
| --- | --- |
| `variant_registry.py` | The typed registry, identity digests and manifest expansion read the same resolved facts; splitting them changes digest inputs and needs a separate review. |
| `survival_gate.py` | Holds the survival evidence gate: qualification identity, per-seed evidence checks, and portfolio-gate validation share one definition of the qualified configuration and must fail closed together. |
