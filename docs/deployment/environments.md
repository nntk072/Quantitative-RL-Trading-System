# Environments

Choose an environment whose operating-system architecture and accelerator
backend match the installed Python environment. A device name in configuration
is not proof that a kernel runs on that device; verify it with a real operation
on the target host.

## Local install and checks

```bash
uv sync --extra dev
./tools/check fast
./tools/check docs
```

- `fast` runs the dependency, architecture, and contract checks.
- `docs` runs the documentation gates and the Sphinx build with warnings treated
  as errors. The documentation website is built the same way.
- `full` runs the complete gate that the release workflow runs before it builds
  images.

The `docs` profile adds the documentation extra itself, so the first command is enough to run it.

## Environment matrix

| Platform | Python environment | Setup | Notes |
|---|---|---|---|
| ARM64 Triton, GH200 | `.venv-arm` | `tools/setup-venv` with an ARM64 `uv` | Keep data and compute on the allocated node; login hosts are for inspection and launch only |
| x86_64 Triton, H100 or H200 | `.venv-x86` | `tools/setup-venv-x86` | Use architecture-matched wheels and check device capability |
| x86_64 Triton, V100 | `.venv-v100` | `tools/setup-venv-v100` | Verify `sm_70` support and run a real CUDA operation; the x86 CUDA 13 build does not support it |
| x86_64 Triton, MI210 | `.venv-mi210` | `tools/setup-venv-mi210` | Outside current project research policy; consult the operations guide before any non-research use |
| Local CPU | Local `.venv` | `uv sync` | For bounded documentation, unit tests, and CPU-only evaluation |
| MetaTrader host (Windows) | Local `.venv` with the MetaTrader5 package | `uv sync` on Windows | Required for every MT5 entrypoint |

The matrix is a selection guide, not an availability report. Check current
inventory, allocation, and memory before submitting work, and follow the
[Triton operations guide](../operations/triton.md) for Slurm rules.

## Configuration sources

- **Defaults.** `config/base/default.yaml` is the only source of default
  settings. Each run saves the configuration it used, and that saved copy is the
  one an evaluation or a live entrypoint must match.
- **Environment variables.** Used only by the entrypoints for runtime values:
  broker login, the terminal path, the paper switch, the model path, and symbol
  and strategy choices. The [reference](reference.md) lists every variable each
  command reads, with its default and the line that reads it.
- **Secrets.** Broker credentials never go in YAML or code. Supply them in the
  environment. The `.env` file is git-ignored and excluded from container images.

## MetaTrader host

The MT5 entrypoints import the `MetaTrader5` package, which exists only on
Windows. Run them from the repository root on a host with the MetaTrader 5
terminal installed and logged in to the broker account.

- `LOGIN`, `PASSWORD`, and `SERVER` identify the broker account. The RL
  entrypoint requires all three; the rule-based entrypoints default them to empty.
- The terminal path has different names by entrypoint. The RL entrypoint reads
  `TERMINAL_PATH`; the rule-based entrypoints read `MT5_TERMINAL_PATH`. Setting
  one does not set the other, so check the name in the [reference](reference.md)
  for the command you run. Both default to the standard install path.
- `--once` runs one cycle and exits. Use it for the first run on any host.

```bash
python live_trading_rl.py --once --model "$RL_MODEL_PATH"
python live_trading.py --once
python demo_trading.py --once
```

Each command defaults to paper mode. Before any run, confirm that
`PAPER_TRADING` is unset or `true`, and read [paper to live](paper-to-live.md).
