# Variant resolution and catalog

Variant resolution combines a declared experiment entry with the appropriate
configuration files and validates the result against supported algorithms,
encoders, risk settings, and action/observation options.

Catalog metadata describes family, research question, comparison role, and
changed factors. It must not duplicate hyperparameters or become another
settings source. Resolved settings belong in configuration and frozen run
records. A listed variant is selectable only when it exists in the configured
matrix and its required configuration validates.

The component registry in `config/variant_catalog.yaml` (`components`) registers
each dimension component once with a selection rule, compatibility predicates
and a content-addressed implementation identity. `resolve_effective_variant` in
`training/configuration/variant_resolution.py` reuses the legacy overrides and
returns the immutable effective variant with design, run and resume identities.
Runs are deduplicated only on identical full run identities
(`plan_comparison_runs`); `run_graph.run_task_graph` maps each unique run to one
EXECUTION-DAG `train` node. There is no Cartesian product: manifest axes are
explicit and filtered by the compatibility predicates.

The generated [model and experiment catalog](../../docs/reference/model_variants.md)
must be checked after resolver or catalog metadata changes. See
[`experiments/README.md`](../README.md).

## UML module view

```mermaid
classDiagram
    class CatalogModule
    class VariantAblationRunnerModule
    class ExperimentMatrix
    class VariantConfig
    class ResolvedVariant
    CatalogModule ..> ExperimentMatrix : classifies comparison roles
    VariantAblationRunnerModule ..> VariantConfig : reads selected definition
    VariantConfig ..> ResolvedVariant : resolves through configuration
    ResolvedVariant ..> ExperimentMatrix : must belong to configured matrix
```
