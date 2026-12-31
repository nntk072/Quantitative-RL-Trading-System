# Model and Experiment Variant Catalog

Generated from `config/variant_catalog.yaml` and resolved experiment settings.
Regenerate with `qrl-experiment catalog --write`; validate with `--check`.
Settings stay in their source YAML files; A/B labels are local to each family.

## Policy algorithms

| ID | Algorithm | Description |
|---|---|---|
| `ppo` | Proximal Policy Optimization | On-policy policy-gradient algorithm. |
| `sac` | Soft Actor-Critic | Off-policy maximum-entropy actor-critic algorithm. |

## Encoder architectures

Algorithm/encoder pairs below are shown only when a selectable variant uses them.
A registered encoder with no listed pair currently has no matrix variant.

| Encoder ID | Architecture | Description | Configured algorithms | Selectable variant count |
|---|---|---|---|---|
| `tcn` | Temporal Convolutional Network | Convolutional encoder for a single ordered market sequence. | ppo, sac | 43 |
| `tcn_regime` | Regime-conditioned TCN | TCN encoder with explicit market-regime context. | ppo | 1 |
| `lite_tcn` | Lightweight TCN | Compact temporal convolutional encoder. | — | 0 |
| `gru` | Gated Recurrent Unit | Recurrent encoder for ordered market observations. | ppo, sac | 3 |
| `transformer` | Transformer encoder | Attention-based encoder for ordered market observations. | ppo | 1 |
| `mtf` | Multi-timeframe encoder | Encodes correlated observations from multiple timeframes. | ppo | 1 |
| `mtf_empty_stream_masked_v1` | Empty-stream-masked multi-timeframe encoder | Preserves MTF weights while excluding timeframes with no valid rows. | — | 0 |
| `mtf_reasoning` | Multi-timeframe reasoning encoder | Multi-timeframe encoder with cross-timeframe reasoning. | ppo | 7 |
| `mtf_shared_tcn_reasoning` | Shared-TCN multi-timeframe reasoning | Shares temporal convolutional processing across timeframes. | — | 0 |
| `mtf_m1_tcn_htf_lite_reasoning` | M1 TCN with lightweight higher-timeframe reasoning | Uses a dedicated M1 TCN and a compact higher-timeframe path. | — | 0 |
| `mtf_m1_tcn_htf_snapshot_reasoning` | M1 TCN with higher-timeframe snapshots | Combines M1 temporal features with higher-timeframe snapshots. | — | 0 |

## Core-6 P/A/B/C candidate matrix

**Family:** `core_matrix`

**Research domain:** `trading`

**Research question:** How do the registered information sets compare under the fixed account and training protocol?

**Comparison type:** `descriptive`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| P | `price_only_m1` | Selectable | reference | `ppo` | `tcn` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | M1 price history and account state with direction-only actions and fixed protection. Changes: None declared. | — |
| A | `setup_m1` | Selectable | candidate | `ppo` | `tcn` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | M1 history with M1 setup metadata and setup actions. Changes: M1 setup information and action interface. | — |
| B | `setup_mtf_masked_history` | Selectable | candidate | `ppo` | `mtf_reasoning` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | MTF setup metadata and reasoning policy with completed HTF numeric history masked. Changes: MTF setup information and reasoning policy. | — |
| C | `setup_mtf_completed_history` | Selectable | candidate | `ppo` | `mtf_reasoning` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Same MTF setup and policy contract as B with completed HTF numeric history available. Changes: completed HTF numeric history. | — |

## Core-6 completed HTF history contrast

**Family:** `completed_history`

**Research domain:** `representation`

**Research question:** Does completed HTF numeric history change results when the MTF setup, action, risk, and architecture contracts are held fixed?

**Comparison type:** `matched`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| B | `setup_mtf_masked_history` | Selectable | control | `ppo` | `mtf_reasoning` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | MTF setup metadata and reasoning policy with completed HTF numeric history masked. Changes: None declared. | — |
| C | `setup_mtf_completed_history` | Selectable | treatment | `ppo` | `mtf_reasoning` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Matched B policy with completed HTF numeric history available. Changes: completed HTF numeric history. | — |

## Policy-selected entry execution

**Family:** `entry_execution_choice`

**Research domain:** `environment`

**Research question:** Does allowing the policy to choose resting limits change outcomes versus market entries?

**Comparison type:** `matched`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `entry_execution_market_control` | Selectable | control | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Selects eligible setups and uses market entry execution. Changes: None declared. | — |
| B | `entry_execution_policy_market_limit` | Selectable | treatment | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Selects eligible setups and learns market versus bounded limit entry. Changes: entry execution choice. | — |

## Core policy capability ladder

**Family:** `policy_ladder`

**Research domain:** `trading`

**Research question:** What does each added trading-control capability change from the baseline?

**Comparison type:** `ladder`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | `ladder_a0_flat` | Selectable | reference | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Baseline action behavior without learned stop selection. Changes: None declared. | — |
| A1 | `ladder_a1_sl` | Selectable | rung | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Adds agent-selected stop-loss behavior. Changes: agent stop selection. | — |
| A2 | `ladder_a2_tp` | Selectable | rung | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Adds agent-selected take-profit behavior. Changes: agent take-profit selection. | — |
| A3 | `ladder_a3_multi_tp` | Selectable | rung | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Adds multiple partial take-profit levels. Changes: multiple take-profit levels. | — |
| A4b | `ladder_a4b_entry_fsm` | Selectable | rung | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Adds an observed entry-state machine. Changes: entry-state machine, observed entry state. | — |
| A4a | `ladder_a4a_entry_fsm_hidden` | Selectable | rung | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Adds an entry-state machine with latent state. Changes: entry-state machine, hidden entry state. | — |

## Quarter-point price grid with observed entry state

**Family:** `price_grid_a4b`

**Research domain:** `trading`

**Research question:** Does quarter-point price discretization change the A4b policy result?

**Comparison type:** `matched`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `ladder_a4b_entry_fsm` | Selectable | control | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Continuous-price A4b reference. Changes: None declared. | — |
| B | `ladder_a4b_entry_fsm_qgrid025` | Selectable | treatment | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | A4b with quarter-point price discretization. Changes: quarter-point price grid. | — |

## Quarter-point price grid with hidden entry state

**Family:** `price_grid_a4a`

**Research domain:** `trading`

**Research question:** Does quarter-point price discretization change the A4a policy result?

**Comparison type:** `matched`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `ladder_a4a_entry_fsm_hidden` | Selectable | control | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Continuous-price A4a reference. Changes: None declared. | — |
| B | `ladder_a4a_entry_fsm_hidden_qgrid025` | Selectable | treatment | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | A4a with quarter-point price discretization. Changes: quarter-point price grid. | — |

## Dollar-band risk constraint

**Family:** `dollar_band_q5`

**Research domain:** `trading`

**Research question:** Does the learned Q5 constraint help with dollar-band risk sizing?

**Comparison type:** `matched`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `ladder_a4a_dollar_band_q5_off` | Selectable | control | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Dollar-band sizing with Q5 disabled. Changes: None declared. | — |
| B | `ladder_a4a_dollar_band_q5_on` | Selectable | treatment | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Same dollar-band sizing with Q5 enabled. Changes: Q5 constrained learning. | — |

## Single-timeframe versus multi-timeframe encoder

**Family:** `mtf_encoder`

**Research domain:** `representation`

**Research question:** Does the multi-timeframe encoder improve on the matched TCN control?

**Comparison type:** `matched`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `rq_mtf_control_tcn` | Selectable | control | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Single-window TCN control. Changes: None declared. | — |
| B | `rq_mtf_treatment_mtf` | Selectable | treatment | `ppo` | `mtf` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Correlated multi-timeframe encoder treatment. Changes: encoder architecture. | — |

## Core and setup-conditioned multi-timeframe PPO models

**Family:** `mtf_reasoning_models`

**Research domain:** `representation`

**Research question:** How do the matched core TCN, multi-timeframe encoder, and setup-conditioned policies compare?

**Comparison type:** `matched`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `rq_mtf_control_tcn` | Selectable | control | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Core PPO with the single-window TCN and shared dollar-band controls. Changes: None declared. | — |
| B | `rq_mtf_treatment_mtf` | Selectable | treatment | `ppo` | `mtf` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | PPO with correlated multi-timeframe encoding. Changes: multi-timeframe encoder. | — |
| C | `rq_mtf_treatment_reasoning` | Selectable | treatment | `ppo` | `mtf_reasoning` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | PPO with a multi-timeframe reasoning encoder and a trade-setup action distribution. Changes: multi-timeframe reasoning encoder, setup selection, setup-aware action distribution. | — |

## A4b strategy overlays

**Family:** `a4b_strategy_overlay`

**Research domain:** `trading`

**Research question:** How do the configured strategy overlays behave under the A4b policy?

**Comparison type:** `descriptive`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `ladder_a4b_po3_ifvg` | Selectable | candidate | `ppo` | `tcn` | `pnl` | `po3_ifvg` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | A4b with the PO3 and IFVG strategy overlay. Changes: PO3 and IFVG strategy. | — |
| B | `ladder_a4b_distribution` | Selectable | candidate | `ppo` | `tcn` | `pnl` | `distribution` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | A4b with the distribution strategy overlay. Changes: distribution strategy. | — |

## PO3 strategy capability ladder

**Family:** `po3_policy_ladder`

**Research domain:** `trading`

**Research question:** What does each added action capability change with the PO3 strategy?

**Comparison type:** `ladder`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | `ladder_a0_flat_po3` | Selectable | reference | `ppo` | `tcn` | `pnl` | `po3_ifvg` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | PO3 strategy with the baseline action capability. Changes: PO3 strategy. | — |
| A1 | `ladder_a1_sl_po3` | Selectable | rung | `ppo` | `tcn` | `pnl` | `po3_ifvg` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | PO3 strategy with agent-selected stops. Changes: agent stop selection. | — |
| A2 | `ladder_a2_tp_po3` | Selectable | rung | `ppo` | `tcn` | `pnl` | `po3_ifvg` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | PO3 strategy with agent-selected stops and targets. Changes: agent take-profit selection. | — |
| A3 | `ladder_a3_multi_tp_po3` | Selectable | rung | `ppo` | `tcn` | `pnl` | `po3_ifvg` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | PO3 strategy with multiple take-profit levels. Changes: multiple take-profit levels. | — |
| A4a | `ladder_a4a_entry_fsm_hidden_po3` | Selectable | rung | `ppo` | `tcn` | `pnl` | `po3_ifvg` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | PO3 strategy with hidden entry-state-machine state. Changes: entry-state machine. | — |

## Distribution strategy capability ladder

**Family:** `distribution_policy_ladder`

**Research domain:** `trading`

**Research question:** What does each added action capability change with the distribution strategy?

**Comparison type:** `ladder`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | `ladder_a0_flat_dist` | Selectable | reference | `ppo` | `tcn` | `pnl` | `distribution` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Distribution strategy with the baseline action capability. Changes: distribution strategy. | — |
| A1 | `ladder_a1_sl_dist` | Selectable | rung | `ppo` | `tcn` | `pnl` | `distribution` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Distribution strategy with agent-selected stops. Changes: agent stop selection. | — |
| A2 | `ladder_a2_tp_dist` | Selectable | rung | `ppo` | `tcn` | `pnl` | `distribution` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Distribution strategy with agent-selected stops and targets. Changes: agent take-profit selection. | — |
| A3 | `ladder_a3_multi_tp_dist` | Selectable | rung | `ppo` | `tcn` | `pnl` | `distribution` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Distribution strategy with multiple take-profit levels. Changes: multiple take-profit levels. | — |
| A4a | `ladder_a4a_entry_fsm_hidden_dist` | Selectable | rung | `ppo` | `tcn` | `pnl` | `distribution` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Distribution strategy with hidden entry-state-machine state. Changes: entry-state machine. | — |

## Entry retest setting

**Family:** `entry_retest_control`

**Research domain:** `environment`

**Research question:** What changes when the entry retest requirement is enabled?

**Comparison type:** `descriptive`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| B | `knob_retest_true` | Selectable | candidate | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Enables the entry retest requirement. Changes: entry retest. | — |

## Entry candidate lifetime

**Family:** `entry_candidate_age`

**Research domain:** `environment`

**Research question:** How does the configured candidate age affect entry behavior?

**Comparison type:** `descriptive`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `knob_age_20` | Selectable | candidate | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Uses a 20-bar candidate lifetime. Changes: candidate maximum age. | — |
| B | `knob_age_60` | Selectable | candidate | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Uses a 60-bar candidate lifetime. Changes: candidate maximum age. | — |

## Existing model and policy ablations

**Family:** `model_and_policy_ablations`

**Research domain:** `representation`

**Research question:** How do the recorded architecture and policy ablations differ from the reference?

**Comparison type:** `screening`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `ablation_baseline_unconditional` | Selectable | reference | `ppo` | `gru` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Unconditional baseline reference. Changes: None declared. | — |
| B | `ablation_conditional_narrative` | Selectable | candidate | `ppo` | `gru` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Conditional narrative input variant. Changes: conditional narrative input. | — |
| C | `ablation_transformer_encoder` | Selectable | candidate | `ppo` | `transformer` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Transformer encoder variant. Changes: encoder architecture. | — |
| D | `ablation_sac_agent` | Selectable | candidate | `sac` | `gru` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | SAC algorithm variant. Changes: policy algorithm. | — |
| E | `ablation_discrete_actions` | Selectable | candidate | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Discrete action representation variant. Changes: action representation. | — |
| F | `ablation_pd_context` | Selectable | candidate | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Premium/discount context variant. Changes: premium/discount context. | — |
| G | `ablation_po3_ifvg` | Selectable | candidate | `ppo` | `tcn` | `pnl` | `po3_ifvg` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | PO3 and IFVG strategy variant. Changes: PO3 and IFVG strategy. | — |
| H | `ablation_distribution` | Selectable | candidate | `ppo` | `tcn` | `pnl` | `distribution` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Distribution strategy variant. Changes: distribution strategy. | — |

## Sustainable growth reward objective

**Family:** `sustainable_growth_reward`

**Research domain:** `learning`

**Research question:** Does log-equity growth reward improve on the DSR objective?

**Comparison type:** `matched`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `sustainable_growth_ppo_dsr` | Selectable | control | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | PPO with the DSR objective. Changes: None declared. | — |
| B | `sustainable_growth_ppo_log` | Selectable | treatment | `ppo` | `tcn` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | PPO with the log-equity-growth objective. Changes: reward objective. | — |

## Regime context

**Family:** `regime_context`

**Research domain:** `representation`

**Research question:** Does the regime-conditioned TCN change results versus the TCN control?

**Comparison type:** `matched`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `regime_d1_norm_tcn_control` | Selectable | control | `ppo` | `tcn` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | TCN control without the regime treatment. Changes: None declared. | — |
| B | `regime_d1_norm_tcn_regime` | Selectable | treatment | `ppo` | `tcn_regime` | `dsr` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | TCN with daily-normalized regime context. Changes: regime context. | — |

## EOD drawdown policy

**Family:** `log_growth_eod_drawdown`

**Research domain:** `learning`

**Research question:** What changes when a 10,000 EOD trailing drawdown policy is enabled?

**Comparison type:** `matched`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `sustainable_growth_ppo_log` | Selectable | control | `ppo` | `tcn` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Log-growth PPO with peak trailing drawdown disabled. Changes: None declared. | — |
| B | `sustainable_growth_ppo_log_eod_dd10k` | Selectable | treatment | `ppo` | `tcn` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Log-growth PPO with the 10,000 EOD drawdown policy. Changes: EOD trailing drawdown policy. | — |

## Log-growth Q5 constraint

**Family:** `log_growth_q5_constraint`

**Research domain:** `learning`

**Research question:** Does Q5 constrained learning change the log-growth PPO result?

**Comparison type:** `matched`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `sustainable_growth_ppo_log` | Selectable | control | `ppo` | `tcn` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Log-growth PPO with Q5 disabled. Changes: None declared. | — |
| B | `sustainable_growth_ppo_log_q5` | Selectable | treatment | `ppo` | `tcn` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Log-growth PPO with Q5 enabled. Changes: Q5 constrained learning. | — |

## Log-growth policy algorithm

**Family:** `log_growth_algorithm`

**Research domain:** `learning`

**Research question:** Does SAC change the result relative to PPO under log-growth reward?

**Comparison type:** `matched`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `sustainable_growth_ppo_log` | Selectable | control | `ppo` | `tcn` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | PPO with log-equity-growth reward. Changes: None declared. | — |
| B | `sustainable_growth_sac_log` | Selectable | treatment | `sac` | `tcn` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | SAC with log-equity-growth reward. Changes: policy algorithm. | — |

## Independently tuned P/A/B/C arms

**Family:** `tuned_arms`

**Research domain:** `trading`

**Research question:** How does each arm behave when its own setup, action and reward settings are tuned without moving the other arms?

**Comparison type:** `descriptive`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| P | `price_only_m1_tuned` | Selectable | reference | `ppo` | `tcn` | `equity_log_growth_drawdown` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | Price-only arm with its own tuned settings. Changes: None declared. | — |
| A | `setup_m1_tuned` | Selectable | candidate | `ppo` | `tcn` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | M1 setup arm with its own tuned settings. Changes: arm-specific tuned settings. | — |
| B | `setup_mtf_masked_history_tuned` | Selectable | candidate | `ppo` | `mtf_reasoning` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | MTF setup arm with masked HTF history and its own tuned settings. Changes: arm-specific tuned settings. | — |
| C | `setup_mtf_completed_history_tuned` | Selectable | candidate | `ppo` | `mtf_reasoning` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | MTF setup arm with completed HTF history and its own tuned settings. Changes: arm-specific tuned settings. | — |

## Setup arms with an orderable-setup mask

**Family:** `orderable_mask_arms`

**Research domain:** `environment`

**Research question:** Does masking setups that cannot be ordered reduce rejected decisions for the setup arms?

**Comparison type:** `descriptive`

| Arm | Variant | Status | Role | Algorithm | Encoder | Reward | Strategy | Risk policy | Description / changed factors | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `setup_m1_orderable_mask` | Selectable | candidate | `ppo` | `tcn` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | M1 setup arm with setups that cannot be ordered masked out. Changes: orderable-setup mask. | — |
| B | `setup_mtf_masked_history_orderable_mask` | Selectable | candidate | `ppo` | `mtf_reasoning` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | MTF setup arm with masked HTF history and the orderable-setup mask. Changes: orderable-setup mask. | — |
| C | `setup_mtf_completed_history_orderable_mask` | Selectable | candidate | `ppo` | `mtf_reasoning` | `equity_log_growth` | `baseline` | percent_equity; trade $1,000; daily 5.0% of initial balance from session-open equity; max 10.0% of initial balance (static); size cap $900 | MTF setup arm with completed HTF history and the orderable-setup mask. Changes: orderable-setup mask. | — |

## Component registry

Each component is registered once in `config/variant_catalog.yaml`. A variant selects exactly one component per dimension from its resolved facts; the compatibility columns are checked for every selection.

| Dimension | Component | Description | Selection rule | Requires | Requires one of | Excludes | Selectable variants |
|---|---|---|---|---|---|---|---|
| `dataset` | `dataset/continuous_price_dataset` | Market prices without a price grid. | `override.data.price_discretization.enabled` is absent | — | — | — | 52 |
| `dataset` | `dataset/quarter_point_price_grid_dataset` | Prices discretized to a quarter-point grid. | `override.data.price_discretization.increment` = `0.25` | — | — | — | 4 |
| `fold` | `fold/holdout_2025_12_31` | Training through 2025-12-31 and reporting from 2026-01-01. | always | — | — | — | 56 |
| `fit_scope` | `fit_scope/train_only` | Feature state fitted on training rows only. | always | — | — | — | 56 |
| `feature_set` | `feature_set/default_features` | Default feature stack without strategy overlays. | `feature_profile` = `default` and `include_pd_context` = `false` | `fit_scope/train_only` | — | — | 8 |
| `feature_set` | `feature_set/default_features_pd_context` | Default feature stack with premium/discount context. | `feature_profile` = `default` and `include_pd_context` = `true` | `fit_scope/train_only` | — | — | 1 |
| `feature_set` | `feature_set/full_po3_features` | Full PO3 feature stack with baseline strategy. | `feature_profile` = `full_po3` and `include_pd_context` = `false` and `override.features.normalize_d1_technical_on_source` is absent and `strategy` = `baseline` | `fit_scope/train_only` | — | — | 31 |
| `feature_set` | `feature_set/full_po3_features_d1_normalized` | Full PO3 feature stack with daily-normalized technical features. | `feature_profile` = `full_po3` and `include_pd_context` = `false` and `override.features.normalize_d1_technical_on_source` = `true` and `strategy` = `baseline` | `fit_scope/train_only` | — | — | 2 |
| `feature_set` | `feature_set/full_po3_pd_po3_ifvg_features` | Full PO3 feature stack, premium/discount context, and the PO3/IFVG strategy overlay. | `feature_profile` = `full_po3` and `include_pd_context` = `true` and `strategy` = `po3_ifvg` | `fit_scope/train_only` | — | — | 7 |
| `feature_set` | `feature_set/full_po3_pd_distribution_features` | Full PO3 feature stack, premium/discount context, and the distribution strategy overlay. | `feature_profile` = `full_po3` and `include_pd_context` = `true` and `strategy` = `distribution` | `fit_scope/train_only` | — | — | 7 |
| `observation` | `observation/base_observation` | Observation without entry-state fields. | `override.env.entry_state_machine` is absent | — | — | `execution/entry_state_exits` | 33 |
| `observation` | `observation/entry_state_observed` | Entry-state machine state is observed by the policy. | `override.env.entry_state_machine` = `true` and `override.env.entry_state_observation` = `true` | — | one of `execution/entry_state_exits` | — | 7 |
| `observation` | `observation/entry_state_latent` | Entry-state machine state is hidden from the policy. | `override.env.entry_state_machine` = `true` and `override.env.entry_state_observation` = `false` | — | one of `execution/entry_state_exits` | — | 16 |
| `action_schema` | `action_schema/discrete_legacy_actions` | Discrete action representation without strategy actions. | `strategy_actions` = `false` | — | — | — | 11 |
| `action_schema` | `action_schema/strategy_overlay_actions` | Policy actions on a strategy overlay with no trade-setup distribution. | `strategy_actions` = `true` and `trade_setup_actions` = `false` | — | one of `feature_set/full_po3_features`, `feature_set/full_po3_features_d1_normalized`, `feature_set/full_po3_pd_po3_ifvg_features`, `feature_set/full_po3_pd_distribution_features` | — | 33 |
| `action_schema` | `action_schema/trade_setup_hybrid_actions` | Categorical trade-setup distribution with market entries. | `agent_entry_execution` = `false` and `candidate_geometry_actions` = `false` and `trade_setup_actions` = `true` | — | one of `feature_set/full_po3_features`, `feature_set/full_po3_features_d1_normalized`, `feature_set/full_po3_pd_po3_ifvg_features`, `feature_set/full_po3_pd_distribution_features` | — | 11 |
| `action_schema` | `action_schema/trade_setup_agent_entry_actions` | Trade-setup distribution where the policy selects market or limit entry. | `agent_entry_execution` = `true` and `candidate_geometry_actions` = `false` and `trade_setup_actions` = `true` | — | one of `feature_set/full_po3_features`, `feature_set/full_po3_features_d1_normalized`, `feature_set/full_po3_pd_po3_ifvg_features`, `feature_set/full_po3_pd_distribution_features` | — | 1 |
| `action_schema` | `action_schema/trade_setup_candidate_geometry_actions` | Trade-setup distribution with candidate geometry choice. | `candidate_geometry_actions` = `true` and `trade_setup_actions` = `true` | `execution/setup_agent_entry_exits` | one of `feature_set/full_po3_features`, `feature_set/full_po3_features_d1_normalized`, `feature_set/full_po3_pd_po3_ifvg_features`, `feature_set/full_po3_pd_distribution_features` | — | 0 |
| `encoder` | `encoder/tcn` | Convolutional encoder for a single ordered market sequence. | `arch` = `tcn` | — | — | — | 43 |
| `encoder` | `encoder/tcn_regime` | TCN encoder with explicit market-regime context. | `arch` = `tcn_regime` | — | — | — | 1 |
| `encoder` | `encoder/lite_tcn` | Compact temporal convolutional encoder. | `arch` = `lite_tcn` | — | — | — | 0 |
| `encoder` | `encoder/gru` | Recurrent encoder for ordered market observations. | `arch` = `gru` | — | — | — | 3 |
| `encoder` | `encoder/transformer` | Attention-based encoder for ordered market observations. | `arch` = `transformer` | — | — | — | 1 |
| `encoder` | `encoder/mtf` | Encodes correlated observations from multiple timeframes. | `arch` = `mtf` | — | — | — | 1 |
| `encoder` | `encoder/mtf_empty_stream_masked_v1` | Preserves MTF weights while excluding timeframes with no valid rows. | `arch` = `mtf_empty_stream_masked_v1` | — | — | — | 0 |
| `encoder` | `encoder/mtf_reasoning` | Multi-timeframe encoder with cross-timeframe reasoning. | `arch` = `mtf_reasoning` | — | — | — | 7 |
| `encoder` | `encoder/mtf_shared_tcn_reasoning` | Shares temporal convolutional processing across timeframes. | `arch` = `mtf_shared_tcn_reasoning` | — | — | — | 0 |
| `encoder` | `encoder/mtf_m1_tcn_htf_lite_reasoning` | Uses a dedicated M1 TCN and a compact higher-timeframe path. | `arch` = `mtf_m1_tcn_htf_lite_reasoning` | — | — | — | 0 |
| `encoder` | `encoder/mtf_m1_tcn_htf_snapshot_reasoning` | Combines M1 temporal features with higher-timeframe snapshots. | `arch` = `mtf_m1_tcn_htf_snapshot_reasoning` | — | — | — | 0 |
| `algorithm` | `algorithm/ppo` | On-policy policy-gradient algorithm. | `algo` = `ppo` | — | — | — | 54 |
| `algorithm` | `algorithm/sac` | Off-policy maximum-entropy actor-critic algorithm. | `algo` = `sac` | — | — | — | 2 |
| `reward` | `reward/dsr` | DSR reward objective. | `reward_mode` = `dsr` | — | — | — | 27 |
| `reward` | `reward/pnl` | Realized profit and loss reward. | `reward_mode` = `pnl` | — | — | — | 14 |
| `reward` | `reward/rr` | Reward in units of initial risk. | `reward_mode` = `rr` | — | — | — | 0 |
| `reward` | `reward/equity_delta_r` | Equity change in units of risk. | `reward_mode` = `equity_delta_r` | — | — | — | 0 |
| `reward` | `reward/equity_log_growth` | Log-equity growth objective. | `reward_mode` = `equity_log_growth` | — | — | — | 14 |
| `reward` | `reward/equity_log_growth_drawdown` | Log-equity growth with drawdown-room and entry-friction shaping. | `reward_mode` = `equity_log_growth_drawdown` | — | — | — | 1 |
| `reward` | `reward/survival` | Survival-gated reward objective. | `reward_mode` = `survival` | — | — | — | 0 |
| `execution` | `execution/legacy_discrete_exits` | Fixed exits with the legacy discrete action representation. | `strategy_actions` = `false` | `action_schema/discrete_legacy_actions` | — | — | 11 |
| `execution` | `execution/strategy_flat_exits` | Strategy overlay with no agent stop selection. | `override.env.allow_agent_sl_mode` = `false` and `strategy_actions` = `true` and `trade_setup_actions` = `false` | — | one of `action_schema/strategy_overlay_actions` | — | 2 |
| `execution` | `execution/agent_sl_exits` | Agent selects stop-loss behavior. | `override.env.allow_agent_sl_mode` = `true` and `override.env.allow_agent_tp_mode` is absent and `strategy_actions` = `true` and `trade_setup_actions` = `false` | — | one of `action_schema/strategy_overlay_actions` | — | 3 |
| `execution` | `execution/agent_sl_tp_exits` | Agent selects stop-loss and take-profit behavior. | `override.env.allow_agent_tp_mode` = `true` and `override.env.allow_multi_tp` is absent and `strategy_actions` = `true` and `trade_setup_actions` = `false` | — | one of `action_schema/strategy_overlay_actions` | — | 3 |
| `execution` | `execution/agent_sl_tp_multi_exits` | Agent selects multiple take-profit levels. | `override.env.allow_multi_tp` = `true` and `override.env.entry_state_machine` is absent and `strategy_actions` = `true` and `trade_setup_actions` = `false` | — | one of `action_schema/strategy_overlay_actions` | — | 3 |
| `execution` | `execution/entry_state_exits` | Entry-state machine governs entry and exit behavior. | `override.env.entry_state_machine` = `true` | — | one of `action_schema/strategy_overlay_actions`, `action_schema/trade_setup_hybrid_actions`, `action_schema/trade_setup_agent_entry_actions`, `action_schema/trade_setup_candidate_geometry_actions` | — | 23 |
| `execution` | `execution/setup_market_entry_exits` | Trade-setup policy with market entries. | `agent_entry_execution` = `false` and `override.env.entry_state_machine` is absent and `trade_setup_actions` = `true` | `action_schema/trade_setup_hybrid_actions` | — | — | 10 |
| `execution` | `execution/setup_agent_entry_exits` | Trade-setup policy selects market or limit entry. | `agent_entry_execution` = `true` and `trade_setup_actions` = `true` | — | one of `action_schema/trade_setup_agent_entry_actions`, `action_schema/trade_setup_candidate_geometry_actions` | — | 1 |
| `risk` | `risk/static_ftmo_risk` | Per-variant FTMO loss limits with static sizing. | `override.env.risk_mode` is absent | — | — | — | 44 |
| `risk` | `risk/dollar_band_ftmo_risk` | Per-variant FTMO loss limits with dollar-band sizing. | `override.env.risk_mode` = `dollar_band` | — | — | — | 12 |
| `backend` | `backend/backend_auto` | Device resolved by the configuration default. | `override.device` is absent | — | — | — | 56 |
| `backend` | `backend/backend_cpu` | Forces the CPU device. | `override.device` = `cpu` | — | — | — | 0 |
| `performance_profile` | `performance_profile/vector_subproc` | Default subprocess vector backend. | `override.env.vector_backend` is absent | — | — | — | 45 |
| `performance_profile` | `performance_profile/vector_serial` | Serial vector backend in one process. | `override.env.vector_backend` = `serial` | — | — | — | 11 |
| `performance_profile` | `performance_profile/vector_sharded_bundle` | Sharded bundle vector backend. | `override.env.vector_backend` = `sharded_bundle` | — | — | — | 0 |

## Compatibility: `action_schema` by `execution`

`ok` means some selection of the other dimensions that the predicates refer to satisfies every predicate; `rejected` means no such selection exists. Dimensions without predicates are held at the `ladder_a4b_entry_fsm` selection.

| `action_schema` \ `execution` | `legacy_discrete_exits` | `strategy_flat_exits` | `agent_sl_exits` | `agent_sl_tp_exits` | `agent_sl_tp_multi_exits` | `entry_state_exits` | `setup_market_entry_exits` | `setup_agent_entry_exits`
|---|---|---|---|---|---|---|---|---|
| `discrete_legacy_actions` | ok | rejected | rejected | rejected | rejected | rejected | rejected | rejected |
| `strategy_overlay_actions` | rejected | ok | ok | ok | ok | ok | rejected | rejected |
| `trade_setup_hybrid_actions` | rejected | rejected | rejected | rejected | rejected | ok | ok | rejected |
| `trade_setup_agent_entry_actions` | rejected | rejected | rejected | rejected | rejected | ok | rejected | ok |
| `trade_setup_candidate_geometry_actions` | rejected | rejected | rejected | rejected | rejected | rejected | rejected | ok |

## Compatibility: `feature_set` by `action_schema`

`ok` means some selection of the other dimensions that the predicates refer to satisfies every predicate; `rejected` means no such selection exists. Dimensions without predicates are held at the `ladder_a4b_entry_fsm` selection.

| `feature_set` \ `action_schema` | `discrete_legacy_actions` | `strategy_overlay_actions` | `trade_setup_hybrid_actions` | `trade_setup_agent_entry_actions` | `trade_setup_candidate_geometry_actions`
|---|---|---|---|---|---|
| `default_features` | ok | rejected | rejected | rejected | rejected |
| `default_features_pd_context` | ok | rejected | rejected | rejected | rejected |
| `full_po3_features` | ok | ok | ok | ok | ok |
| `full_po3_features_d1_normalized` | ok | ok | ok | ok | ok |
| `full_po3_pd_po3_ifvg_features` | ok | ok | ok | ok | ok |
| `full_po3_pd_distribution_features` | ok | ok | ok | ok | ok |

## Variant component selection

| Variant | `dataset` | `fold` | `fit_scope` | `feature_set` | `observation` | `action_schema` | `encoder` | `algorithm` | `reward` | `execution` | `risk` | `backend` | `performance_profile` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `price_only_m1` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `default_features` | `base_observation` | `discrete_legacy_actions` | `tcn` | `ppo` | `equity_log_growth` | `legacy_discrete_exits` | `static_ftmo_risk` | `backend_auto` | `vector_serial` |
| `setup_m1` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `trade_setup_hybrid_actions` | `tcn` | `ppo` | `equity_log_growth` | `setup_market_entry_exits` | `static_ftmo_risk` | `backend_auto` | `vector_serial` |
| `setup_mtf_masked_history` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `trade_setup_hybrid_actions` | `mtf_reasoning` | `ppo` | `equity_log_growth` | `setup_market_entry_exits` | `static_ftmo_risk` | `backend_auto` | `vector_serial` |
| `setup_mtf_completed_history` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `trade_setup_hybrid_actions` | `mtf_reasoning` | `ppo` | `equity_log_growth` | `setup_market_entry_exits` | `static_ftmo_risk` | `backend_auto` | `vector_serial` |
| `setup_m1_orderable_mask` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `trade_setup_hybrid_actions` | `tcn` | `ppo` | `equity_log_growth` | `setup_market_entry_exits` | `static_ftmo_risk` | `backend_auto` | `vector_serial` |
| `setup_mtf_masked_history_orderable_mask` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `trade_setup_hybrid_actions` | `mtf_reasoning` | `ppo` | `equity_log_growth` | `setup_market_entry_exits` | `static_ftmo_risk` | `backend_auto` | `vector_serial` |
| `setup_mtf_completed_history_orderable_mask` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `trade_setup_hybrid_actions` | `mtf_reasoning` | `ppo` | `equity_log_growth` | `setup_market_entry_exits` | `static_ftmo_risk` | `backend_auto` | `vector_serial` |
| `price_only_m1_tuned` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `default_features` | `base_observation` | `discrete_legacy_actions` | `tcn` | `ppo` | `equity_log_growth_drawdown` | `legacy_discrete_exits` | `static_ftmo_risk` | `backend_auto` | `vector_serial` |
| `setup_m1_tuned` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `trade_setup_hybrid_actions` | `tcn` | `ppo` | `equity_log_growth` | `setup_market_entry_exits` | `static_ftmo_risk` | `backend_auto` | `vector_serial` |
| `setup_mtf_masked_history_tuned` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `trade_setup_hybrid_actions` | `mtf_reasoning` | `ppo` | `equity_log_growth` | `setup_market_entry_exits` | `static_ftmo_risk` | `backend_auto` | `vector_serial` |
| `setup_mtf_completed_history_tuned` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `trade_setup_hybrid_actions` | `mtf_reasoning` | `ppo` | `equity_log_growth` | `setup_market_entry_exits` | `static_ftmo_risk` | `backend_auto` | `vector_serial` |
| `entry_execution_market_control` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `trade_setup_hybrid_actions` | `tcn` | `ppo` | `dsr` | `setup_market_entry_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `entry_execution_policy_market_limit` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `trade_setup_agent_entry_actions` | `tcn` | `ppo` | `dsr` | `setup_agent_entry_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a0_flat` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `default_features` | `base_observation` | `discrete_legacy_actions` | `tcn` | `ppo` | `dsr` | `legacy_discrete_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a1_sl` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `agent_sl_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a2_tp` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `agent_sl_tp_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a3_multi_tp` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `base_observation` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `agent_sl_tp_multi_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a4b_entry_fsm` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_observed` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `entry_state_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a4a_entry_fsm_hidden` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_latent` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `entry_state_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a4b_entry_fsm_qgrid025` | `quarter_point_price_grid_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_observed` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `entry_state_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a4a_entry_fsm_hidden_qgrid025` | `quarter_point_price_grid_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_latent` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `entry_state_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a4a_dollar_band_q5_off` | `quarter_point_price_grid_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_latent` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `entry_state_exits` | `dollar_band_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a4a_dollar_band_q5_on` | `quarter_point_price_grid_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_latent` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `entry_state_exits` | `dollar_band_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `rq_mtf_control_tcn` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_latent` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `entry_state_exits` | `dollar_band_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `rq_mtf_treatment_mtf` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_latent` | `strategy_overlay_actions` | `mtf` | `ppo` | `dsr` | `entry_state_exits` | `dollar_band_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `rq_mtf_treatment_reasoning` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_latent` | `trade_setup_hybrid_actions` | `mtf_reasoning` | `ppo` | `dsr` | `entry_state_exits` | `dollar_band_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a4b_po3_ifvg` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_po3_ifvg_features` | `entry_state_observed` | `strategy_overlay_actions` | `tcn` | `ppo` | `pnl` | `entry_state_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a4b_distribution` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_distribution_features` | `entry_state_observed` | `strategy_overlay_actions` | `tcn` | `ppo` | `pnl` | `entry_state_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a0_flat_po3` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_po3_ifvg_features` | `base_observation` | `strategy_overlay_actions` | `tcn` | `ppo` | `pnl` | `strategy_flat_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a1_sl_po3` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_po3_ifvg_features` | `base_observation` | `strategy_overlay_actions` | `tcn` | `ppo` | `pnl` | `agent_sl_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a2_tp_po3` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_po3_ifvg_features` | `base_observation` | `strategy_overlay_actions` | `tcn` | `ppo` | `pnl` | `agent_sl_tp_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a3_multi_tp_po3` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_po3_ifvg_features` | `base_observation` | `strategy_overlay_actions` | `tcn` | `ppo` | `pnl` | `agent_sl_tp_multi_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a4a_entry_fsm_hidden_po3` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_po3_ifvg_features` | `entry_state_latent` | `strategy_overlay_actions` | `tcn` | `ppo` | `pnl` | `entry_state_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a0_flat_dist` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_distribution_features` | `base_observation` | `strategy_overlay_actions` | `tcn` | `ppo` | `pnl` | `strategy_flat_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a1_sl_dist` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_distribution_features` | `base_observation` | `strategy_overlay_actions` | `tcn` | `ppo` | `pnl` | `agent_sl_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a2_tp_dist` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_distribution_features` | `base_observation` | `strategy_overlay_actions` | `tcn` | `ppo` | `pnl` | `agent_sl_tp_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a3_multi_tp_dist` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_distribution_features` | `base_observation` | `strategy_overlay_actions` | `tcn` | `ppo` | `pnl` | `agent_sl_tp_multi_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ladder_a4a_entry_fsm_hidden_dist` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_distribution_features` | `entry_state_latent` | `strategy_overlay_actions` | `tcn` | `ppo` | `pnl` | `entry_state_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `knob_retest_true` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_observed` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `entry_state_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `knob_age_20` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_observed` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `entry_state_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `knob_age_60` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_observed` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `entry_state_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ablation_baseline_unconditional` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `default_features` | `base_observation` | `discrete_legacy_actions` | `gru` | `ppo` | `dsr` | `legacy_discrete_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ablation_conditional_narrative` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `default_features` | `base_observation` | `discrete_legacy_actions` | `gru` | `ppo` | `dsr` | `legacy_discrete_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ablation_transformer_encoder` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `default_features` | `base_observation` | `discrete_legacy_actions` | `transformer` | `ppo` | `dsr` | `legacy_discrete_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ablation_sac_agent` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `default_features` | `base_observation` | `discrete_legacy_actions` | `gru` | `sac` | `dsr` | `legacy_discrete_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ablation_discrete_actions` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `default_features` | `base_observation` | `discrete_legacy_actions` | `tcn` | `ppo` | `dsr` | `legacy_discrete_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ablation_pd_context` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `default_features_pd_context` | `base_observation` | `discrete_legacy_actions` | `tcn` | `ppo` | `dsr` | `legacy_discrete_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ablation_po3_ifvg` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_po3_ifvg_features` | `base_observation` | `discrete_legacy_actions` | `tcn` | `ppo` | `pnl` | `legacy_discrete_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `ablation_distribution` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_pd_distribution_features` | `base_observation` | `discrete_legacy_actions` | `tcn` | `ppo` | `pnl` | `legacy_discrete_exits` | `static_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `sustainable_growth_ppo_dsr` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_latent` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `entry_state_exits` | `dollar_band_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `regime_d1_norm_tcn_control` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features_d1_normalized` | `entry_state_latent` | `strategy_overlay_actions` | `tcn` | `ppo` | `dsr` | `entry_state_exits` | `dollar_band_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `regime_d1_norm_tcn_regime` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features_d1_normalized` | `entry_state_latent` | `strategy_overlay_actions` | `tcn_regime` | `ppo` | `dsr` | `entry_state_exits` | `dollar_band_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `sustainable_growth_ppo_log` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_latent` | `strategy_overlay_actions` | `tcn` | `ppo` | `equity_log_growth` | `entry_state_exits` | `dollar_band_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `sustainable_growth_ppo_log_eod_dd10k` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_latent` | `strategy_overlay_actions` | `tcn` | `ppo` | `equity_log_growth` | `entry_state_exits` | `dollar_band_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `sustainable_growth_ppo_log_q5` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_latent` | `strategy_overlay_actions` | `tcn` | `ppo` | `equity_log_growth` | `entry_state_exits` | `dollar_band_ftmo_risk` | `backend_auto` | `vector_subproc` |
| `sustainable_growth_sac_log` | `continuous_price_dataset` | `holdout_2025_12_31` | `train_only` | `full_po3_features` | `entry_state_latent` | `strategy_overlay_actions` | `tcn` | `sac` | `equity_log_growth` | `entry_state_exits` | `dollar_band_ftmo_risk` | `backend_auto` | `vector_subproc` |

No retired variant IDs were found in the preserved frozen run configurations.
Retired rows require a non-selectable variant and a verifiable source record.
