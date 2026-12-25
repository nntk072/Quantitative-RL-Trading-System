# Result registry

`experiments/registry/` is a rebuildable DuckDB projection of the canonical
run outputs. Canonical publications and blobs are the offline truth. The
database is a disposable read model: it is never repaired in place, and it is
rebuilt from the publications whenever it is missing, stale, corrupt, or
recorded under another schema version.

| Module | Responsibility |
|---|---|
| `schema.py` | Logical tables, keys, foreign-key equivalents, closed vocabularies, and DDL. |
| `catalog.py` | Metric dictionary: names and units, with definitions read from `EpisodeMetrics`. |
| `records.py` | Publication files, row validation, the version 0 backfill, and the storage layout. |
| `publish.py` | Worker-side builders from variant plans, committed episode ledgers, and resolved datasets. |
| `baseline_promotion.py` | Validates, stores, and replays immutable baseline promotion decisions and evidence. |
| `code_identity.py` | Source closure digest of the producing code, and the check that a declared code identity matches it. |
| `projection.py` | Reconciliation, arm and outcome checks, blob verification, and the atomic rebuild. |
| `run_completion.py` | Completed attempt publication and optional immutable lifecycle start/terminal events. |
| `queries.py` | Read-only queries, lineage through verified references, and CSV, JSON, and Markdown rendering. |
| `reports.py` | Writes every CSV, JSON, and Markdown report from the read-only queries. |
| `cli.py` | `python -m experiments.registry.cli --root DIR <command>`, including `report --out DIR`. |

## Writer model

Workers never write the database. Each stage publishes one immutable
publication file named by the SHA-256 of its canonical bytes, and stores its
configuration and ledger objects in the blob store. Only the projection writes
the read model. It holds the same non-blocking exclusive lock that
`market_data.dataset_sql` uses, builds a staging file, and publishes it with one
atomic rename. A second writer is refused. Readers open the file read-only.

The lock is an advisory `flock` on `<database>.lock`. Two real processes on the
`/scratch` Lustre mount, which is mounted with the `flock` option, were checked by
`test_result_registry_writer_lock.py`: a second rebuild is refused while the first
holds the lock and succeeds after release. Advisory locks are still only as
reliable as the filesystem and its mount options, and no test covers two hosts.
Keep the read model on one writer host.

## Reconciliation

- A row stated identically by two publications is counted once. A row stated
  differently for the same key is a conflict and refuses the rebuild.
- Each study's arm-seed memberships and unique runs must equal its declared
  expectations. Each membership must name a registered run with the same seed.
- An attempt with one distinct evaluation status records that exact status. An
  attempt with multiple distinct per-arm statuses records ``mixed``; each
  evaluation retains its own exact outcome. An attempt with no evaluations must
  record ``not_evaluated``. Every evaluation must carry one metric row per
  catalogued metric.
- An attempt id is `<resume_id>/attempt-NNN`, the key `attempt_key` returns. The
  attempt's `resume_id` must be the resume identity of the run it names in
  `run_specs`. `run_specs` stays keyed by `run_id`, the design-plus-seed
  deduplication key.
- Every referenced blob is re-hashed on rebuild. Every declared reference must
  resolve in the staged database before it is published.

## Attempt lifecycle

Lifecycle-aware callers publish a `run_attempt_events` start row before work and
one terminal row after success or a caught failure. The rows are immutable and
keyed by attempt id and phase. A retry uses a new attempt number; a second start
with the same number is refused, and repeating the same terminal result is
idempotent. Terminal events preserve both the invocation-input digest captured at
start and, when a canonical attempt row exists, the config digest stored by that
attempt. The attempt config artifact may be the invocation envelope when failure
happens before config resolution. Rebuild checks that the lifecycle digest matches
`run_attempts.config_sha256`.

An attempt with a start but no terminal event appears in the `incomplete` query
as `unresolved`. The registry cannot tell whether its process is still running
or exited before completion, so it leaves that distinction open. An unresolved
start preserves evidence across process loss without rewriting an immutable
attempt row.

## Missing and failed outcomes

A missing metric value stays null with a validity state: `missing`,
`unavailable` (with the reason the ledger gave), `non_finite` (NaN or infinity),
or `not_evaluated` (the episode was invalid). A missing value is never written as
zero. Failed, interrupted, and blocked attempts keep their engineering state and
reason. No-trade, breached, incomplete, and invalid evaluations are retained.

## Lineage

A metric resolves to its evaluation, attempt, run, comparison arms, frozen
configuration blob, code identity, engine and metric-definition versions, and the
ledger event rows. The rows are read from verified blobs and checked against the
recorded row counts and order.

`code_identity` is the verified source identity of the attempt (see below).

## Code identity

A publisher declares `code_identity`. The attempt builders in `publish.py` refuse
it unless it equals `current_code_identity()`: the `source-closure-sha256:` digest
of the registry source seeds (`REGISTRY_SEED_DIRS`) and every project module they
import, computed by `features.source_identity.code_digest`. Paths are relative to
the project root, so the digest does not depend on the checkout location. Editing
any module on the closure, committed or not, changes the digest. A mismatch raises
`CodeIdentityMismatchError`, a `RegistryIntegrityError`, and no row is built.

Attempt ids are unchanged. They name the resume identity and do not include the
code identity. The digest is not computed by the projection, so a later rebuild
does not depend on the source tree being present.

## Schema versions

- `result-registry.v5` is the read-model schema. A model with another version is
  rebuilt.
- Publication version 9 is the current form. Version 2 added
  `run_attempts.resume_id` and names attempt ids by the resume identity. Version 7
  added optional model artifact identity to evaluations. Version 8 adds the
  attempt-level `mixed` outcome for a multi-arm attempt whose evaluations have
  distinct statuses; it does not rewrite the per-evaluation statuses. Version 9
  adds immutable attempt lifecycle start and terminal events.
- Migration note: a publication of version 0 or 1 that holds `run_attempts` rows is
  refused, because those rows have no `resume_id` column and their attempt ids name
  run ids. The fields cannot be filled in from that document alone, since the
  resume identity is in `run_specs`, which can sit in another publication. Such
  files are regenerated by their producer, not migrated in place. The experiment-run
  executor is the run-completion producer: `run_completion.record_run_completion`
  writes one publication per finished attempt under `<experiment run>/registry/`.
  Checkpoint, resource, finding and feature-set producers are not wired yet, so no
  such rows are written by a producer. Version 0 and 1 publications without attempts
  still read.
- Version 0 has no metric validity fields. Its metric rows are backfilled from their
  values: a null value becomes `missing`, and a non-finite value becomes
  `non_finite`. It cannot state an unavailability reason, so those rows are
  backfilled as `missing`. Unknown versions are refused.

## Scope

The registry does not run training or evaluation, and it is not on the
environment-step path. `tests/integration/parity/test_result_registry_queries.py`
checks that nothing under `simulation`, `compute`, `trading`, or `decisioning`
imports it.
