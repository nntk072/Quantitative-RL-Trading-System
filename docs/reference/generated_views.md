# Generated views

These diagrams are rendered from the repository's declarations by `tools/documentation/code_diagrams.py`. They are regenerated, not drawn by hand, so `tools/check docs` fails when they stop matching the code.

## Command surface

Installed commands from `pyproject.toml`, the repository entrypoints the deployment procedure uses, and the module each one runs.

```mermaid
flowchart LR
    subgraph installed["Installed commands"]
        cmd_qrl["qrl"]
        cmd_qrl_compute["qrl-compute"]
        cmd_qrl_data["qrl-data"]
        cmd_qrl_evaluate["qrl-evaluate"]
        cmd_qrl_experiment["qrl-experiment"]
        cmd_qrl_study["qrl-study"]
        cmd_qrl_train["qrl-train"]
    end
    subgraph entry["Repository entrypoints"]
        script_live_trading_rl_py["live_trading_rl.py"]
        script_live_trading_py["live_trading.py"]
        script_demo_trading_py["demo_trading.py"]
    end
    subgraph code["Code they run"]
        target_compute_cli_main["compute.cli:main"]
        target_evaluation_cli_main["evaluation.cli:main"]
        target_experiments_cli_main["experiments.cli:main"]
        target_integrations_mt5_cli_multi_symbol_trading_py["integrations/mt5/cli/multi_symbol_trading.py"]
        target_integrations_mt5_cli_single_symbol_demo_py["integrations/mt5/cli/single_symbol_demo.py"]
        target_live_trading_rl_py["live_trading_rl.py"]
        target_market_data_cli_main["market_data.cli:main"]
        target_qrl_cli_main["qrl.cli:main"]
        target_research_tools_studies_study_cli_main["research_tools.studies.study_cli:main"]
        target_training_cli_main["training.cli:main"]
    end
    cmd_qrl --> target_qrl_cli_main
    cmd_qrl_compute --> target_compute_cli_main
    cmd_qrl_data --> target_market_data_cli_main
    cmd_qrl_evaluate --> target_evaluation_cli_main
    cmd_qrl_experiment --> target_experiments_cli_main
    cmd_qrl_study --> target_research_tools_studies_study_cli_main
    cmd_qrl_train --> target_training_cli_main
    script_live_trading_rl_py --> target_live_trading_rl_py
    script_live_trading_py --> target_integrations_mt5_cli_multi_symbol_trading_py
    script_demo_trading_py --> target_integrations_mt5_cli_single_symbol_demo_py
```

## Configuration sections

The top-level sections of `config/base/default.yaml`, the single source of runtime settings, with the number of leaf keys under each. The [configuration reference](configuration.md) lists every key.

```mermaid
mindmap
  root((default.yaml))
    data, 103 keys
    session, 4 keys
    account, 5 keys
    evaluation, 156 keys
    costs, 7 keys
    execution, 18 keys
    trading_policy, 21 keys
    studio, 2 keys
    ftmo, 13 keys
    futures_account_policy, 29 keys
    live_risk_overrides, 4 keys
    features, 165 keys
    env, 93 keys
    ppo, 32 keys
    constrained_rl, 6 keys
    quality_execution, 3 keys
    sac, 9 keys
    encoder, 8 keys
    agent, 71 keys
    resources, 2 keys
    compute, 2 keys
    device, 1 key
    quality_diagnostics, 1 key
    output, 11 keys
    backtest, 4 keys
    risk, 20 keys
    training, 46 keys
    auxiliary, 4 keys
    strategy, 41 keys
    broker_providers, 26 keys
```

## Contract model

Dataclasses that define the observation, action, and trade-setup contracts. An arrow means one contract holds another as a field. The [action schemas](action_schemas.md) and [observation schemas](observation_schemas.md) pages give the serialized meaning.

```mermaid
classDiagram
    class DiscreteActionSchema {
        +tuple~str, ...~ names
        +str version
    }
    class ActionSchema {
        +tuple~str, ...~ names
        +bool has_direction
        +bool has_sl_mode
        +bool has_tp_mode
        +bool has_multi_tp
        +bool has_simplex
        +str version
    }
    class ActionSchemaRef {
        +str version
        +str key
        +tuple~str, ...~ coordinates
        +str kind
    }
    class DecisionInput {
        +Mapping~str, ObservationValue~ observation
        +str schema_version
    }
    class DiscreteAction {
        +int index
        +str name
    }
    class ContinuousAction {
        +float value
    }
    class StructuredAction {
        +Mapping~str, float~ coordinates
    }
    class Decision {
        +DecisionAction action
        +ActionSchemaRef action_schema
    }
    class PredictorMetadata {
        +str provider_id
        +str model_family
        +str training_paradigm
        +str input_schema_version
        +ActionSchemaRef action_schema
    }
    class DecisionArtifactRef {
        +str uri
        +str format
        +str or None version
    }
    class ObservationSchema {
        +str version
        +tuple~str, ...~ coordinates
        +bool entry_state_visibility
    }
    class TradeSetupCandidate {
        +int candidate_id
        +str or None idea
        +str or None setup_timeframe
        +int direction
    }
    class TradeSetupExecutionChoice {
        +str order_type
        +float limit_offset_atr
        +int ttl_bars
    }
    class TradeSetupGeometryChoice {
        +float stop_anchor_fraction
        +float target_fraction
        +tuple~float, float, float~ or None target_selections
        +tuple~float, float~ or None simplex_logits
        +str exit_mode
        +str sl_mode
        +bool sl_mode_explicit
        +bool has_sl_mode
        +str tp_mode
        +bool tp_mode_explicit
        +bool has_tp_mode
    }
    class TradeSetupActionSchema {
        +tuple~str, ...~ names
        +bool has_sl_mode
        +bool has_tp_mode
        +bool has_multi_tp
        +bool has_simplex
        +bool has_entry_execution
        +str version
    }
    Decision --> ActionSchemaRef : action_schema
    PredictorMetadata --> ActionSchemaRef : action_schema
```
