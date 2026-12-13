# Slurm resource adapters

`compute/slurm/` turns a declared resource request into scheduler-facing
capacity checks, allocation continuation, and worker-dispatch inputs. It is an
adapter for the compute package; policy training and experiment semantics
remain in their owning packages.

## Resource lifecycle

The capacity and resource helpers inspect scheduler inventory and form a
resource request. Continuation helpers preserve job dependencies. Worker
dispatch maps an approved allocation to configured worker capacity. The
operator-facing allocation sequence and safety rules are in the
[Triton runbook](../../docs/operations/triton.md).

```mermaid
flowchart LR
    Request[Resource profile] --> Capacity[Inspect live Slurm inventory]
    Capacity --> Eligible{Compatible capacity?}
    Eligible -->|yes| Allocation[Bounded allocation request]
    Eligible -->|no| Pending[Preserve pending request or wait]
    Allocation --> Continuation[Dependency-aware continuation]
    Continuation --> Dispatch[Worker dispatch]
    Dispatch --> Training[Training runner]
```

## Contracts and limits

Availability is time-dependent; a resource profile is a request, not proof of
an allocation. A running Slurm job is not proof that its GPUs are utilized.
Do not create one scheduler step per worker or variant. Keep dependency and
resource-shape metadata with the run record so a resumed run is distinguishable
from a fresh run.

`ResourceRequest` carries three schema fields for the task graph:
`depends_on` (task identifiers, unique), `expected_wall_time_s`, and
`checkpoint_margin_s` (which must be shorter than the wall time when one is
given). Admission does not read them. Dependency ordering and wall-time
enforcement are owned by the DAG controller. Per-request scratch bandwidth is
not modelled here and needs an on-node measurement.

The node manager admits each queued request before it launches a child. A request
whose CPUs overlap a running child waits, so granted cores are never shared. A
request that exports `EXPERIMENT_RUN_WORKER_MEMORY_BYTES` also reserves that RAM
budget: it waits while measured cgroup usage plus running budgets leave less than
the request inside the limit minus the admission headroom, and it is refused when
the budget can never fit or the limit or usage is unmeasured. Requests without a
budget keep the previous behaviour. Scheduler-facing limits are read from the
cgroup and affinity mask only; host totals are never used as capacity.

## Extension and verification

Keep node-family details and scheduler command syntax inside this adapter.
Test parsing and request shaping against explicit inventory fixtures; inspect
live scheduler state only through the operator workflow. Relevant coverage is
under `tests/unit/compute/` and `tests/architecture/`. See the
[compute module guide](../../docs/reference/packages/compute.md).

## UML module view

```mermaid
classDiagram
    class CapacityModule
    class ResourcesModule
    class ContinuationModule
    class WorkerResourcesModule
    class WorkerDispatchModule
    class LiveInventory
    class ResourceRequest
    class WorkerAssignment
    CapacityModule ..> LiveInventory : reads
    ResourcesModule ..> ResourceRequest : resolves shape
    ContinuationModule ..> ResourceRequest : preserves dependency
    WorkerResourcesModule ..> WorkerAssignment : bounds workers
    WorkerDispatchModule ..> WorkerAssignment : dispatches
```
