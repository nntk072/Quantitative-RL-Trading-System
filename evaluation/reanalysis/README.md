# Evaluation reanalysis

`evaluation/reanalysis/` loads preserved run/checkpoint artifacts and rebuilds
selected evaluation outputs without training the policy. It is useful for
correcting a report generator or inspecting an existing checkpoint, provided
the original run identity and compatible schema remain available.

Reanalysis must record which checkpoint, evaluation configuration, source
revision, and output directory were used. It must not overwrite the original
run record or imply that an altered replay was part of the original training
attempt. Historical checkpoint compatibility is handled explicitly at the
loading boundary.

## Behaviour identity

A replay is judged by what it does. After the replay runs, its metrics for the
scored window are compared with the metrics the source run recorded for the same
window (`evaluations/stages.json` or `evaluations/test_report_only.json`). The
verdict is written to `reanalysis_manifest.json` under `behaviour_identity`:

- `unchanged`: trade counts match exactly and each float metric is within 0.1%
  relative tolerance (replays on other hardware or feature builds drift slightly).
- `changed`: at least one metric differs; the differing values are recorded and
  a warning is logged. The replay is still written.
- `no_reference`: the source run recorded no outcome for that exact window.

Commit identity, config text, and file hashes are recorded facts, not gates.
A checkpoint SHA-256, feature-cache hash, or exact-cache byte mismatch is logged
and the replay continues. The config difference from current defaults is
informational, because the replay uses the source run's own snapshot. Structural
checks still stop a replay: missing files, unsupported schemas, and the
historical-holdout opt-in `--allow-historical`.

Focused coverage is under `tests/unit/evaluation/`; the CLI-level path is
exercised by evaluation integration tests. See
[checkpoint compatibility](../../docs/reference/checkpoint_compatibility.md)
and [evaluate a checkpoint](../../docs/how-to/evaluate_checkpoint.md).

## UML module view

```mermaid
classDiagram
    class CliModule
    class CheckpointModule
    class DatasetsModule
    class ValidationModule
    class ProvenanceModule
    class LegacySb3Module
    class CheckpointReanalysisModule
    CliModule ..> CheckpointReanalysisModule : builds request
    CheckpointReanalysisModule ..> CheckpointModule : resolves source
    CheckpointReanalysisModule ..> ValidationModule : checks compatibility
    CheckpointReanalysisModule ..> DatasetsModule : rebuilds selected input split
    CheckpointReanalysisModule ..> ProvenanceModule : records replay lineage
    CheckpointReanalysisModule ..> LegacySb3Module : loads historical policy
```
