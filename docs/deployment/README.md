# Deployment

This section answers three operator questions: what a release delivers, how to
run each part in its environment, and what must be true before a trained policy
can touch a broker. Command names, environment variables, image stages, and
workflow triggers come from the repository and are listed in the
[deployment reference](reference.md), which is generated and checked by the
documentation gate.

## Choose a path

| Goal | Read | Gate or boundary |
|---|---|---|
| Install and check the code on a workstation | [Environments](environments.md) | `./tools/check fast` |
| Know what a release contains and how it is built | [Delivery](delivery.md) | Release tags run `./tools/check full` before images are pushed |
| Run a published container image | [Delivery](delivery.md#running-an-image) | The image runs as a non-root user and has no data or credentials |
| Check the documentation website | [Delivery](delivery.md#documentation-website) | Built on pull requests; deployed from `main` only |
| Train or evaluate on the cluster | [Triton operations](../operations/triton.md) | Slurm allocation and storage rules |
| Run paper trading on the MetaTrader host | [Paper to live](paper-to-live.md) | Paper is the default; trial criteria apply |
| Enable real orders | [Paper to live](paper-to-live.md#current-status) | Blocked in code until account guardrails exist |
| Look up a variable, command, or workflow | [Reference](reference.md) | Generated from source |

## Deployment contexts

Four places run this code:

- **Developer workstation.** Installs the project, runs quality gates, and
  builds the documentation. Nothing here trades.
- **Triton cluster.** Runs data preparation, training, and evaluation inside
  Slurm allocations. The login shell launches and observes work only.
- **Container runtime.** Runs images built by the release workflow. Model
  checkpoints, market data, and broker credentials are mounted or supplied at
  run time; they are never baked into an image.
- **MetaTrader host.** A Windows machine with the MetaTrader 5 terminal. Only
  this host can run the MT5 entrypoints. It is the only place a broker session
  exists.

The [architecture deployment view](../architecture/deployment.md) draws these
contexts and their data flow.

## Current status

This table describes the code on this branch. It is not evidence of profitable
trading or of broker-equivalent fills.

| Capability | State | Basis |
|---|---|---|
| Local install and quality gates | Supported | `./tools/check fast`, `docs`, and `full` profiles |
| Container images | Built on release tags and manual runs | [Delivery](delivery.md#container-images); the runtime image installs CUDA-enabled torch wheels |
| Documentation website | Deployed from `main` | Pages workflow |
| RL policy on MetaTrader, paper mode | Available; paper by default | `PAPER_TRADING` defaults to `true` in each entrypoint |
| Rule-based strategies on MetaTrader, paper mode | Available; paper only | `live_trading.py` raises when `PAPER_TRADING=false` |
| Real-order trading | Blocked | The RL robot and the multi-symbol robot refuse non-paper startup unless the risk manager reports training-equivalent account-loss guardrails; the bundled risk manager does not |
| PyPI package | Not published | The release workflow's PyPI job is commented out as out of scope |

```{toctree}
:maxdepth: 1
:caption: Deployment guides

environments
delivery
paper-to-live
reference
```
