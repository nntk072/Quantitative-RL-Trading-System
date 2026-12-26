# Operations

Operations pages cover running work on shared compute and the commands used to
do it. Deployment, delivery, environments, and the paper-to-live gates are in
the [deployment section](../deployment/README.md).

Research methods and evidence status live in the
[research section](../research/README.md); study-specific decisions belong with
their registered run configuration and artifacts.

- [Triton environment and resource workflow](triton.md)
- [Command reference](RUNNING_COMMANDS.md)
- [Performance engineering](performance.md)
- [Futures implementation specification](AGENT_IMPLEMENTATION_PLAN.md)

```{toctree}
:maxdepth: 1
:caption: Operations guides

triton
RUNNING_COMMANDS
performance
AGENT_IMPLEMENTATION_PLAN
```

```{toctree}
:maxdepth: 1
:caption: Runbooks

runbooks/broker_disconnect
runbooks/broker_outage
runbooks/corrupt_checkpoint
runbooks/data_gap
runbooks/database_restore
runbooks/emergency_halt
```

Check current command help and scheduler state before acting. Historical run
records are evidence, not live scheduler status.
