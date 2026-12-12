# Experiments module

## Purpose

Experiments organize model comparisons so that a result answers a clear
research question. A variant is a configured model or policy choice; an
experiment defines the arms, shared conditions, training budget, and
evaluation procedure used to compare them.

## Inputs and outputs

| Receives | Produces |
|---|---|
| Research question, comparison arms, shared conditions, and budget | Named run definitions, comparable results, and a bounded finding with caveats |

## Comparison design

```mermaid
flowchart LR
    Question[Research question] --> Control[Control policy]
    Question --> Treatment[Treatment policy]
    Shared[Shared data, seed, execution, budget, and evaluation] --> Control
    Shared --> Treatment
    Control --> Compare[Compare outcomes and uncertainty]
    Treatment --> Compare
    Compare --> Finding[Bounded finding and limitations]
```

The [model and experiment catalog](../model_variants.md) identifies selectable
models and their comparison roles. It does not create settings or declare a
variant successful. Results belong to the report and evidence for the actual
run.

## Comparison discipline

- State the question and expected contrast before interpreting outcomes.
- Match unrelated settings so that a result can be attributed to the declared
  change.
- Preserve failed, low-trade, and incomplete runs as evidence; do not silently
  discard unfavorable arms.
- Distinguish a smoke check, throughput benchmark, pilot, full training run,
  and final evaluation.
- Do not tune on a period already described as final test data.

## Public API

The [public API reference](../reference/public_api.md) lists each documented
symbol in this package with its signature and source location. Console command:
`qrl-experiment` (`experiments.cli:main`).

## Configuration

Owns no section of `default.yaml`. Study designs are registered under
[`config/studies/`](../../config/studies/README.md). Keys and defaults are in
the [configuration reference](../reference/configuration.md). Ownership follows
the owner column there; a shared section is listed under each owner.

## Invariants

- Each comparison uses a frozen design and registered configuration; a changed
  design is a new registered study ([AGENTS.md](../../AGENTS.md)).
- Study identities and frozen designs stay in registered study artifacts, not in
  shared package code ([AGENTS.md](../../AGENTS.md)).

## Failure modes

Code in `experiments/` raises `ValueError`, `RuntimeError`, `CatalogError`,
`SystemExit`, most common first.

## Tests

Unit tests are in `tests/unit/experiments/`. Run them with:

```bash
python -m pytest tests/unit/experiments -q
```

## Limitations

One seed or one market interval is weak evidence for generalization. A catalog
entry means the system can select the configuration, not that it has been
trained, evaluated, or independently validated.

## Diagrams

This UML distinguishes a scientific question, its matched arms, the run
specification, and the evidence used to form a bounded finding.

```mermaid
classDiagram
    class ResearchQuestion {
      +statement
      +primary_outcome
    }
    class ComparisonDesign {
      +shared_conditions
      +declared_factor
    }
    class ExperimentArm {
      +role
      +variant_id
      +seed
    }
    class RunSpec {
      +config
      +budget
      +resources
    }
    class BatchSpec
    class WeeklyOrchestrator {
      +schedule()
      +collect_results()
    }
    class RunRecord
    class EvaluationReport
    class Finding {
      +observed_result
      +uncertainty
      +limitations
    }
    ResearchQuestion --> ComparisonDesign
    ComparisonDesign o-- ExperimentArm
    ExperimentArm --> RunSpec : resolves to
    BatchSpec o-- RunSpec
    WeeklyOrchestrator --> RunSpec : dispatches
    RunSpec --> RunRecord : produces
    RunRecord --> EvaluationReport
    EvaluationReport --> Finding : supports
```

## Implementation reference

The `experiments/` module owns variant selection and run lifecycle. Result
storage and report output are handled by `artifacts/` and `evaluation/`.
