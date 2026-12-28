# Thesis run specs

Run specs and variant lists of the thesis experiments. Variant settings come
from `config/experiments.yaml`. Results are not stored here.

```bash
python -m experiments.runs.execution \
  --experiment-run-spec config/experiments/thesis/<spec>.yaml --dry-run
```

## Reported runs

| Spec | Content |
|---|---|
| `four_arm_validation_testing_stages_fresh.yaml` | The four reinforcement learning models, seeds 42 to 47 |
| `policy_ladder_validation_testing_stages.yaml` | The control stages, seeds 42 to 44 |
| `policy_ladder_retry_a.yaml` to `..._e.yaml` | Reruns of control-stage keys that did not finish |

The supervised selectors and the reference replays run from scripts and have no
spec.

## Development runs

The other specs are earlier designs and single-seed runs; none of them produced
a reported number. These use an older `split` block that the current runner
refuses, so they are a record only:

- `four_arm_bounded_report.yaml`
- `four_arm_day_risk_report.yaml`
- `four_arm_envelope_report.yaml`
- `four_arm_report.yaml`
- `four_arm_seedmajor_report.yaml`
- `four_arm_seedmajor_lr1e4_report.yaml`
- `four_arm_warmup_lr1e4_report.yaml`

Run identifiers here are shorter than the folder names of the original local
runs, which also carry a version tag. The settings are unchanged.
