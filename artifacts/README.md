# Artifacts

`artifacts/` defines durable identity and storage contracts for configurations,
checkpoints, evaluations, reports, and run manifests. It separates what an
artifact means from which workflow created it.

| Component | Responsibility |
|---|---|
| `identity.py`, `contracts.py` | Stable artifact identity, typed references, and the canonical JSON line used by logical digests. |
| `dataset_fingerprint.py` | Logical SHA-256 of a validated normalized table, defined over its DATA-SCHEMAS validator; chunk layout does not change it. Not re-exported from `__init__`, so Arrow is not loaded with the package. |
| `manifest.py`, `config_snapshot.py` | Provenance and resolved configuration metadata. |
| `atomic.py` | Safe write/replace behavior, with directory and tree flushes. |
| `integrity.py` | Per-file SHA-256 index with typed missing, checksum, and unlisted-file errors. |
| `blobs.py` | Write-once content-addressed blob store keyed by SHA-256. |
| `mirror.py` | Verified copy of a local run tree onto durable storage before it is published. |
| `layout.py`, `retention.py` | Directory conventions and retention policy. |
| `inventory.py` | Read-only retention inventory: ownership, symlink state, hashes, index and manifest validity. |
| `promotion.py` | Explicit handling of artifacts selected for downstream use. |

Runs should record enough information to recover data, configuration, source,
checkpoint, and evaluation identity. A manifest establishes provenance; it
does not establish scientific validity. Keep run-specific evidence separate
from generated caches and transient logs.

See the [artifact guide](../docs/reference/packages/artifacts.md) and
[artifact reference](../docs/reference/README.md).

## Lifecycle and ownership

```mermaid
flowchart LR
    Inputs[Data, config, source revision] --> Identity[Artifact identity]
    Identity --> Manifest[Run manifest]
    Manifest --> Checkpoint[Checkpoint or result]
    Checkpoint --> Evaluation[Evaluation record]
    Evaluation --> Report[Human report]
    Store[Atomic storage] -. writes .-> Manifest
    Store -. writes .-> Checkpoint
```

The producing workflow owns the meaning of an artifact; this package owns
shared identity, manifest, path, and safe-write contracts. Consumers should
use typed artifact references rather than infer identity from a folder's
display name. Retention helpers express policy inputs; they do not authorize
deleting research evidence without checking its lineage.

## Extension and verification

When adding a manifest field, define its schema/version behavior and test old
and new readers. Keep fingerprints deterministic and distinguish identity
fields from incidental runtime metadata. Atomic replacement protects against
partially written metadata but does not make a multi-file experiment
transactional. Tests are under `tests/unit/artifacts/`; workflow-specific
manifest tests live with training, evaluation, and experiment runs.

## Purpose

The artifacts package defines persisted run outputs and the metadata needed to identify and inspect them.

## Public API

Use the artifact schemas, writers, and readers in this package; callers should preserve the recorded run and source identities.

## Invariants

Keep artifact provenance with its output, preserve negative and incomplete outcomes, and do not silently overwrite immutable evidence.
