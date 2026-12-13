# Command-line interfaces

`qrl` is the single entry point. It forwards each command path to the surface that
owns it, and every argument after the path reaches that surface unchanged, so
`qrl train backtest …` and `qrl-train backtest …` are equivalent.

| `qrl` command | Owns |
|---|---|
| `qrl data` | Market data preparation, discovery, and experiment-run cache preparation. |
| `qrl train` | Training, baseline, backtest, and VAE operations. |
| `qrl evaluate` | Checkpoint reanalysis. |
| `qrl experiment` | Variant catalog, run resolution, and experiment-run operations. |
| `qrl compute` | Device, resource, Slurm capacity, and worker operations. |
| `qrl study` | Register, validate, plan, and run configured repository studies and audits. |
| `qrl plot --run <dir>` | Regenerate order charts for an existing run directory (needs bars and features from the data pipeline). |
| `qrl plot report --run <dir>` | Build every standard plot that the run's files support, into `<run>/plots/`. Plots with missing inputs are skipped and listed with the reason. `--out` overrides the output directory. Exit 1 only when a builder raised. |
| `qrl doctor` | Environment check: configuration loads, interpreter and venv architecture, heavy packages, data and cache paths, Slurm tools. Exit 1 only when a required check fails; `--json` for machine output. |
| `qrl artifacts verify <manifest>` | Verify a result manifest and its artifact hashes. |
| `qrl artifacts final --manifest M --source-commit C --output O` | Verify final research outputs against a manifest and commit. |
| `qrl artifacts release --release-root R --verdict V --output O` | Build the research release bundle. |
| `qrl config validate` | Validate the default configuration, registered studies, agent profiles, and agent rules in one run. `--json` for machine output. |
| `qrl live demo`, `qrl live multi` | MT5 single-symbol demo and multi-symbol trading loops. Need the `MetaTrader5` package. |
| `qrl live rl` | RL live trading loop. Needs a source checkout. |
| `qrl check <gate>` | Run a `tools/check` gate. Needs a source checkout. |
| `qrl docs check`, `qrl docs public-api`, `qrl docs api-usage` | Documentation checks and generated-page writers. Need a source checkout. |

`qrl --help` prints the full table. The `qrl-*` commands remain installed with the
same behavior:

| Command | Owns |
|---|---|
| `qrl-data` | Market data preparation, discovery, and experiment-run cache preparation. |
| `qrl-train` | Training, baseline, and backtest operations. |
| `qrl-evaluate` | Checkpoint evaluation and report/reanalysis commands. |
| `qrl-experiment` | Variant catalog, run resolution, and experiment-run operations. |
| `qrl-compute` | Device and resource diagnostics. |
| `qrl-study` | Register, validate, plan, and run configured repository studies and audits. |

The `qrl-*` prefixes identify the repository command family. Inspect available
operations with `--help`. A help check does not launch training or allocate a
compute resource. Triton allocation requirements are documented separately in
[operations](../operations/triton.md).
