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
| `projection.py` | Reconciliation, arm and outcome checks, blob verification, and the atomic rebuild. |
| `queries.py` | Read-only queries, lineage through verified references, and CSV, JSON, and Markdown rendering. |
| `cli.py` | `python -m experiments.registry.cli --root DIR <command>`. |

## Writer model

Workers never write the database. Each stage publishes one immutable
publication file named by the SHA-256 of its canonical bytes, and stores its
configuration and ledger objects in the blob store. Only the projection writes
the read model. It holds the same non-blocking exclusive lock that
`market_data.dataset_sql` uses, builds a staging file, and publishes it with one
atomic rename. A second writer is refused. Readers open the file read-only.

Advisory locks are reliable only on a local filesystem. Keep the read model on
local disk, with one writer host.

## Reconciliation

- A row stated identically by two publications is counted once. A row stated
  differently for the same key is a conflict and refuses the rebuild.
- Each study's arm-seed memberships and unique runs must equal its declared
  expectations. Each membership must name a registered run with the same seed.
- An attempt's outcome must equal the status of every evaluation it has. Every
  evaluation must carry one metric row per catalogued metric.
- Every referenced blob is re-hashed on rebuild. Every declared reference must
  resolve in the staged database before it is published.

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

`code_identity` is the non-empty source identity the publisher declares. The
registry records and returns it. It does not verify it against the source tree;
that needs the source-tree identity from the artifact store.

## Schema versions

- `result-registry.v1` is the read-model schema. A model with another version is
  rebuilt.
- Publication version 1 is the current form. Version 0 has no metric validity
  fields. Its metric rows are backfilled from their values: a null value becomes
  `missing`, and a non-finite value becomes `non_finite`. It cannot state an
  unavailability reason, so those rows are backfilled as `missing`. Unknown
  versions are refused.

## Scope

The registry does not run training or evaluation, and it is not on the
environment-step path. `tests/unit/experiments/test_result_registry_queries.py`
checks that nothing under `simulation`, `compute`, `trading`, or `decisioning`
imports it.
