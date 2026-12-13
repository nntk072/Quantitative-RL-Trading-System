# Command reference

This page lists the command-discovery and bounded-check commands. The
installed executables use the `qrl-*` prefix. The discovery commands were run
with `--help` against the current source; the smoke command below was not run
when this page was written. The [deployment reference](../deployment/reference.md)
lists the console scripts and the variables each command reads.

## Environment

Use the Python environment that matches the host architecture. On Triton,
`.venv-arm` is for ARM64 and GH200 nodes, and `.venv-x86` is for x86_64 nodes.
See the [Triton operations guide](triton.md) for setup, storage, resource
checks, and Slurm rules.

## Discover commands

```bash
uv run qrl-data --help
uv run qrl-train --help
uv run qrl-evaluate --help
uv run qrl-experiment --help
uv run qrl-compute --help
```

Command help is read-only and does not start a run. Use the active
environment's executable directly when `uv` does not match the compute-node
architecture.

Each command group has subcommands. Read the group's help first, then the
subcommand's help:

- `qrl-data` takes `prepare`, `discover`, or `prebuild-experiment-run-cache`.
- `qrl-evaluate` takes `reanalyze`.
- `qrl-compute` takes `capacity`, `resources`, `continuation`, or `worker`.
- `qrl-train` takes no subcommand. Its options and overrides go directly after
  the command name, for example `uv run qrl-train --help`.

## Bounded checks

```bash
# Run the documentation gates and the Sphinx build with warnings as errors.
./tools/check docs

# Check that the generated variant page matches its source metadata.
uv run qrl-experiment catalog --check

# Inspect checkpoint evaluation without retraining.
uv run qrl-evaluate reanalyze --help
```

## Software smoke path

`qrl-train --mvp` runs the configured short software path. It uses the first
30 days of data and checks that the wiring works. It creates outputs and uses
compute, so inspect the resolved configuration and output paths first, and run
it only inside a compute allocation, never on a login host.

```bash
uv run qrl-train --mvp --seed 42
```

A smoke result is not a completed experiment or an economic result. Research
comparisons must follow the registered protocol and keep run provenance; see
the [research methods](../research/README.md).

## Configuration overrides

Training accepts resolved configuration inputs and command-line overrides.
Inspect `--help`, then verify the effective configuration saved with the run.
An override string on the command line does not prove that the value was
accepted or used.

## Compute and live operations

Follow the [Triton operations guide](triton.md) before allocating shared
compute. Do not start training, cache construction, or evaluation from a login
shell when repository rules require an allocation. Paper and live operation
are governed by the [deployment section](../deployment/README.md); a historical
backtest is not authorization to submit orders.
