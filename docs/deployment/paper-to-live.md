# Paper to live

This page sets the gates a trained checkpoint must pass before real capital is
at risk. The gates are written down now so that "go live" is a stated criterion,
not a judgment made after a good backtest. The criteria below are a process
proposal. Meeting them is not evidence that a trial completed or that live
trading is authorized.

## Current status

Real-order trading is blocked in code. Paper trading is the only supported mode.

- **RL policy (`live_trading_rl.py`).** Passes `PAPER_TRADING` to the RL robot.
  The robot refuses non-paper startup unless the risk manager reports
  training-equivalent daily and maximum account-loss guardrails. The bundled
  risk manager reports `False`.
- **Multi-symbol rule-based trading (`live_trading.py`).** Raises a runtime
  error when `PAPER_TRADING=false`. The multi-symbol robot also checks the
  guardrail capability.
- **Single-symbol demo (`demo_trading.py`).** Raises a runtime error when
  `PAPER_TRADING=false`.
- **Execution parity.** The RL bridge emits direction-only signals and the robot
  applies a fixed `stop_loss_pips`. Training uses structure-derived exits and
  can enable policy-controlled stop and target modes. The live path does not
  enforce the training daily and maximum-loss guardrails.

These limits come from the code, not from the operating procedure. Lifting one
requires a reviewed change with broker-compatible integration tests, not a
change to this page.

## Gate 1: paper trial

Before a checkpoint is run with `PAPER_TRADING=false`, the exact promoted
checkpoint must meet every criterion below. A failed criterion means fixing the
cause and restarting the trial clock. Do not average across failed trials.

| Criterion | RL checkpoint | Rule-based strategy |
|---|---|---|
| Trial length | At least 20 trading days of continuous paper execution | At least 10 trading days of continuous paper execution |
| Trade count | At least 30 closed paper trades on the trial symbol | At least 20 closed paper trades across the selected symbols |
| Performance | Paper Sharpe within 0.5 of the backtested out-of-sample Sharpe for the same checkpoint | Not applicable; there is no learned model to promote |
| Guardrails | No daily-loss or maximum-drawdown breach that did not also occur in the out-of-sample backtest | No breach of the daily-loss, maximum-drawdown, or per-trade risk limits |
| Operations | No data-feed gap over 5 minutes; no unresolved exception in the logs | Same |

The out-of-sample backtest referenced here is research evidence. Its validity
rules are in the [research section](../research/README.md).

## Model promotion

The checkpoint the RL entrypoint loads must be explicit and must never be a
mutable output directory.

1. Copy the trained model and its saved configuration into a model store outside
   the source checkout. `MODEL_STORE` is a shell variable for this copy; no code
   reads it.

   ```bash
   export MODEL_STORE=/path/to/persistent/model-store
   mkdir -p "$MODEL_STORE/production"
   cp -r "outputs/<run>/model" "$MODEL_STORE/production/<run>_ppo_final"
   cp "outputs/<run>/config.yaml" "$MODEL_STORE/production/<run>_config.yaml"
   echo "promoted <run> on <date>; trial: <dates>; report: <path>" \
       >> "$MODEL_STORE/production/PROMOTIONS.log"
   ```

2. Point `RL_MODEL_PATH` at `$MODEL_STORE/production/<run>_ppo_final` in the
   deployment environment. The entrypoint reads `RL_MODEL_PATH`, or `--model`
   when given, and fails closed when the run's feature normalization state is
   missing.
3. Rollback repoints `RL_MODEL_PATH` at the previous production copy and restarts.
   The `PROMOTIONS.log` line is the audit trail.
4. Never overwrite an existing `$MODEL_STORE/production/<run>_*` directory.
   Promote a retrained model under a new run identifier.

## Go-live checklist

Real-order mode is blocked by the code in [Current status](#current-status), so
this checklist applies only after that change is merged. Until then, every item
below is unreachable and the system stays in paper mode.

- [ ] Gate 1 passes for the exact promoted checkpoint.
- [ ] `PAPER_TRADING=false` is set only in the deployment environment, never in the repository.
- [ ] The live account matches the sizing assumptions. The defaults use
      `account.initial_balance` of 100000 and cap per-symbol stop risk at
      `ftmo.risk_sizing_limit_usd` of 900 USD. Re-derive both for the actual account.
- [ ] Kill-switch limits in the `ftmo:` block are re-checked against the broker's rules.
- [ ] The first live session is supervised from start to finish and reviewed
      before any unattended run.

## Known gaps

- The terminal path has two names: the RL entrypoint reads `TERMINAL_PATH`, and
  the rule-based entrypoints read `MT5_TERMINAL_PATH`. Setting only one of them
  leaves the other entrypoint on its default path. Check the
  [reference](reference.md) for the variable each command reads.
- The runtime image's torch build is CUDA-enabled whatever the `TORCH_DEVICE`
  argument says. See [delivery](delivery.md#known-build-defect-the-cpu-build-argument-has-no-effect).
- Execution parity and account-guardrail parity are open. Paper signals are not
  evidence of a promoted policy.
