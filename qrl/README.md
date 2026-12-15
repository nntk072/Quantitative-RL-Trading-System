# qrl

`qrl` is the single command-line entry point for the repository. Each command
path maps to the package that owns the behavior, and the arguments after the path
are forwarded to that package unchanged, so `qrl train backtest …` and
`qrl-train backtest …` are equivalent.

| Module | Responsibility |
|---|---|
| `cli.py` | Command table, longest-path matching, argument forwarding, exit status. |
| `doctor.py` | Environment check: configuration, interpreter, packages, data paths, Slurm tools. |
| `plot_report.py` | Builds the existing run plots for one run directory and records skipped plots with reasons. |
| `config_validate.py` | Aggregates configuration, study, profile, and rule validation into one status. |

`qrl` adds no domain behavior. Commands that need `tools/` or the root-level
scripts run only from a source checkout and report that clearly otherwise.

The command reference is [docs/reference/cli.md](../docs/reference/cli.md).
