# Model and policy architecture

An agent is assembled from several independent decisions. Keeping them
separate prevents an encoder name from being mistaken for an algorithm or an
experiment arm.

```mermaid
flowchart LR
    Obs[Versioned observation] --> Encoder[Encoder]
    Encoder --> Features[Latent representation]
    Features --> Policy[Policy distribution/head]
    Features --> Value[Value head when algorithm uses it]
    Policy --> Action[Action schema and distribution]
    Action --> Decode[Decision adapter and environment decoder]
    Reward[Environment reward] --> Algorithm[PPO/SAC learner]
    Value --> Algorithm
    Policy --> Algorithm
    Algorithm --> Encoder
    Algorithm --> Policy
```

| Choice | Answers | Examples |
|---|---|---|
| Algorithm | How parameters are updated from transitions | PPO, SAC |
| Encoder | How input sequences/context become latent features | TCN, GRU, transformer, MTF encoders |
| Policy/distribution | How output values or categories are represented | Diagonal Gaussian, categorical setup head, hybrid policy |
| Action schema | What ordered outputs mean to trading logic | Discrete menu, overlay coordinates, setup-conditioned overlay |
| Experiment variant | Which declared settings are compared | A resolved configuration in the experiment matrix |

Current registered encoder identifiers are declared in
`models/architecture_ids.py` and resolved against the model factory. The
repository registers `tcn`, `tcn_regime`, `lite_tcn`, `gru`, `transformer`,
`mtf`, `mtf_reasoning`, `mtf_shared_tcn_reasoning`,
`mtf_m1_tcn_htf_lite_reasoning`, and
`mtf_m1_tcn_htf_snapshot_reasoning`. Registration alone does not mean every
algorithm/encoder/action combination is selectable. The generated
[variant catalog](../reference/model_variants.md) lists only combinations present in
configured variants.

## Runtime responsibilities

The encoder consumes only keys expected by its declared observation schema.
The policy produces a distribution over that run's action schema. PPO stores
and evaluates sampled actions against the same distribution contract; masks
that remove invalid categorical choices must remain identical between
selection and `evaluate_actions`. Checkpoints must retain policy class,
encoder identity, observation metadata, action metadata, and relevant
constructor settings.

## Comparison rule

To attribute an outcome to an encoder, algorithm, reward, or action change,
change one comparison factor at a time where feasible. Keep data, execution,
account limits, seeds, and training geometry matched or document the mismatch.
The catalog describes comparison roles; resolved YAML remains the settings
source.

## Data path and ownership

1. `simulation/environment` constructs a structured observation from the current market window and account state.
2. `decisioning/contracts.py` defines the observation/action envelope and provider contract. The schema version is part of compatibility; a shape-compatible vector with different semantics is still a different policy input.
3. `models/encoders/` combines modality-specific representations. Encoders own representation only; they do not own order validation, position sizing, fills, or reward.
4. `learning/rl/agent.py` adapts PPO/SAC construction and checkpoint loading to the supported backend. The adapter owns algorithm-specific policy construction, not market semantics.
5. Training persists the resolved configuration and artifact identity; evaluation loads a policy through the same declared schema.

```mermaid
flowchart LR
    M[Market sequences] -->|values| E[Observation encoder]
    A[Account and position state] -->|values| E
    K[Observation validity mask] -->|validity| E
    E --> R[Shared representation]
    R --> D[Policy distribution]
    Q[Action eligibility mask] -->|masks choices| D
    R --> V[Value or Q estimate, when required]
    D --> S[Sampled action]
    S --> C[Versioned action schema]
```

The observation mask describes which input values are valid; the action mask
limits which choices are eligible. The diagram shows where those contracts
enter inference without prescribing one encoder architecture or policy head.

## Contract and compatibility

Treat observation keys, dimensions, normalization, action meanings, and schema version as a single compatibility boundary. When changing one, update the contract and its tests, then assess checkpoint compatibility before claiming an old checkpoint remains usable. Keep encoder modules independent of SB3-specific classes so architecture code can be inspected and tested without coupling the public representation to one trainer.



The exact constructor fields are intentionally owned by the generated contract reference; use the declared schema object rather than recreating its wire format in application code.

## Extension workflow

Start with the [custom encoder tutorial](../tutorials/notebooks/advanced/custom_encoder.ipynb). Define the input contract first, implement the encoder against that contract, then register and exercise it through the learner adapter. Compare parameter counts and tensor shapes before training. A smoke run verifies construction and forward flow only; it does not demonstrate learning quality.

See [model and policy architecture](model_and_policy_architecture), [observation and action concepts](../concepts/observations_and_actions), [model architecture reference](../reference/model_architectures), and the curated [Models API guide](../api/domains/models), which links to generated model and learning references.
