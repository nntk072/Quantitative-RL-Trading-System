# Artifacts module

## Purpose

Artifacts preserve the outputs needed to understand and reproduce a software
run: model checkpoints, configuration snapshots, metrics, ledgers, figures,
and machine-readable manifests.

## Inputs and outputs

| Receives | Produces |
|---|---|
| Training/evaluation outputs and run context | Safely stored checkpoints, reports, ledgers, plots, and machine-readable records |

## Human report and machine record

The human report explains the question, setup, observed result, and caveats in
readable terms. The machine record stores exact settings and file identities
needed for automated verification. These serve different audiences: internal
identifiers belong in machine records, not conceptual guides or ordinary
report prose.

```mermaid
flowchart LR
    Run[Training or evaluation] --> Manifest[Machine-readable run record]
    Run --> Outputs[Checkpoint, metrics, ledger, figures]
    Manifest --> Verify[Automated provenance and consistency checks]
    Outputs --> Report[Readable result summary]
    Manifest -. exact identity when needed .-> Verify
```

## Retention

Keep the source needed to support a reported conclusion. Remove only artifacts
shown to be redundant or outside the agreed retention scope. A file’s size or
age alone is not enough reason to delete research evidence.

## Public API

The [public API reference](../reference/public_api.md) lists each documented
symbol in this package with its signature and source location. The package
defines no console command.

## Configuration

Owns `output`, which is shared with evaluation. Keys and defaults are in the
[configuration reference](../reference/configuration.md). Ownership follows the
owner column there; a shared section is listed under each owner.

## Invariants

- Research claims trace to run identity and immutable artifacts
  ([AGENTS.md](../../AGENTS.md)).
- Invalid, negative, breached, no-trade, and incomplete outcomes are recorded,
  not dropped ([AGENTS.md](../../AGENTS.md)).

## Failure modes

Code in `artifacts/` raises `ValueError`, `FileNotFoundError`,
`FileExistsError`, `KeyError`, most common first.

## Tests

Unit tests are in `tests/unit/artifacts/`. Run them with:

```bash
python -m pytest tests/unit/artifacts -q
```

## Limitations

A manifest can prove which files a run declared; it cannot prove that the
underlying data or execution assumptions are realistic. A checkpoint without
its compatible model schema, configuration, and data context may not be
reproducible.

## Diagrams

This UML separates stable identity and storage layout from the manifest and
human-facing report.

```mermaid
classDiagram
    class ArtifactRef {
      +kind
      +path
      +digest
    }
    class ArtifactId {
      +algorithm
      +digest
    }
    class ArtifactLayout {
      +root
      +resolve_path()
    }
    class ExperimentRunArtifactLayout
    class ArtifactManifest {
      +run_id
      +inputs
      +outputs
      +write()
    }
    class AtomicWriter {
      +write_json()
      +write_bytes()
    }
    class BaselineValidation {
      +checks
      +passed
    }
    class RetentionClass
    class HumanReport
    ArtifactLayout <|-- ExperimentRunArtifactLayout
    ArtifactRef --> ArtifactId : identified by
    ArtifactManifest o-- ArtifactRef : records
    ArtifactManifest --> ArtifactLayout : locates artifacts
    AtomicWriter --> ArtifactManifest : persists safely
    ArtifactManifest --> BaselineValidation : checked before promotion
    ArtifactRef --> RetentionClass : assigned
    ArtifactManifest --> HumanReport : supplies verified facts
```

## Implementation reference

The `artifacts/` module owns layouts, manifests, identities, safe writes, and
retention helpers. Exact machine identities are verified by automated tools.
