from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
from omegaconf import OmegaConf

from learning.rl import callbacks
from training.setup import environments as training_environments
from training.setup.callbacks import _early_abort_callback


def test_best_checkpoint_callback_uses_deterministic_policy_actions(
    tmp_path: Path, monkeypatch: Any
) -> None:
    class Env:
        account = SimpleNamespace(equity=100_000.0)
        trade_log = [{"type": "close"}]
        breach_events: list[dict[str, Any]] = []

        def reset(self) -> tuple[int, dict[str, Any]]:
            return 0, {}

        def step(self, _action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
            return 1, 0.0, True, False, {}

    class Model:
        num_timesteps = 1

        def predict(self, _obs: int, *, deterministic: bool) -> tuple[int, None]:
            assert deterministic is True
            return 0, None

    monkeypatch.setattr(callbacks, "save_ppo_checkpoint", lambda *_args, **_kwargs: None)
    callback = callbacks.BestCheckpointEvalCallback(
        eval_env_factory=Env,
        eval_freq=1,
        best_model_path=tmp_path / "ppo_best",
        n_eval_episodes=1,
    )
    callback.model = cast(Any, Model())

    callback._run_eval()

    assert callback.best_end_equity == 100_000.0
    assert callback.best_checkpoint_status == "ACTIVE_CHECKPOINT_AVAILABLE"
    assert callback.best_n_trades == 1


def test_development_selection_keeps_safe_no_trade_checkpoint_and_restores_it(
    tmp_path: Path, monkeypatch: Any
) -> None:
    class Env:
        account = SimpleNamespace(equity=100_000.0)
        trade_log: list[dict[str, Any]] = []
        breach_events: list[dict[str, Any]] = []

        def reset(self) -> tuple[int, dict[str, Any]]:
            return 0, {}

        def step(self, _action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
            return 1, 0.0, True, False, {}

    class Model:
        num_timesteps = 250

        def __init__(self) -> None:
            self.restored: str | None = None

        def predict(self, _obs: int, *, deterministic: bool) -> tuple[int, None]:
            assert deterministic is True
            return 0, None

        def set_parameters(self, path: str, *, exact_match: bool) -> None:
            assert exact_match is True
            self.restored = path

    best_path = tmp_path / "ppo_best"

    def save_checkpoint(_model: Any, path: str | Path) -> None:
        Path(f"{path}.zip").write_bytes(b"selected-development-checkpoint")

    monkeypatch.setattr(callbacks, "save_ppo_checkpoint", save_checkpoint)
    model = Model()
    callback = callbacks.BestCheckpointEvalCallback(
        eval_env_factory=Env,
        eval_freq=100,
        best_model_path=best_path,
        allow_no_trade=True,
        restore_best_model=True,
    )
    callback.model = cast(Any, model)

    callback._run_eval()
    callback._on_training_end()

    assert callback.best_end_equity == 100_000.0
    assert callback.best_n_trades == 0
    assert callback.best_checkpoint_status == "ACTIVE_CHECKPOINT_AVAILABLE"
    assert model.restored == str(best_path.with_suffix(".zip"))


def test_inactive_checkpoint_is_not_saved(tmp_path: Path, monkeypatch: Any) -> None:
    class Env:
        account = SimpleNamespace(equity=100_000.0)
        trade_log: list[dict[str, Any]] = []
        breach_events: list[dict[str, Any]] = []

        def reset(self) -> tuple[int, dict[str, Any]]:
            return 0, {}

        def step(self, _action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
            return 1, 0.0, True, False, {}

    class Model:
        num_timesteps = 1

        def predict(self, _obs: int, *, deterministic: bool) -> tuple[int, None]:
            assert deterministic is True
            return 0, None

    saved: list[Path] = []
    monkeypatch.setattr(
        callbacks, "save_ppo_checkpoint", lambda _model, path: saved.append(Path(path))
    )
    callback = callbacks.BestCheckpointEvalCallback(
        eval_env_factory=Env,
        eval_freq=1,
        best_model_path=tmp_path / "ppo_best",
        n_eval_episodes=1,
    )
    callback.model = cast(Any, Model())

    callback._run_eval()

    assert saved == []
    assert callback.best_checkpoint_status == "NO_ACTIVE_CHECKPOINT"
    assert callback.best_end_equity == float("-inf")


def test_survival_failed_checkpoint_is_not_saved(tmp_path: Path, monkeypatch: Any) -> None:
    class Env:
        account = SimpleNamespace(equity=100_000.0)
        trade_log = [{"type": "close"}]
        breach_events = [{"time": "2025-01-01"}]

        def reset(self) -> tuple[int, dict[str, Any]]:
            return 0, {}

        def step(self, _action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
            return 1, 0.0, True, False, {}

    class Model:
        num_timesteps = 1

        def predict(self, _obs: int, *, deterministic: bool) -> tuple[int, None]:
            assert deterministic is True
            return 0, None

    saved: list[Path] = []
    monkeypatch.setattr(
        callbacks, "save_ppo_checkpoint", lambda _model, path: saved.append(Path(path))
    )
    callback = callbacks.BestCheckpointEvalCallback(
        eval_env_factory=Env,
        eval_freq=1,
        best_model_path=tmp_path / "ppo_best",
        n_eval_episodes=1,
    )
    callback.model = cast(Any, Model())

    callback._run_eval()

    assert saved == []
    assert callback.best_checkpoint_status == "NO_ACTIVE_CHECKPOINT"


def test_deterministic_inactivity_stops_only_after_two_five_million_checks(
    tmp_path: Path, monkeypatch: Any
) -> None:
    class Env:
        account = SimpleNamespace(equity=100_000.0)
        trade_log: list[dict[str, Any]] = []
        breach_events: list[dict[str, Any]] = []

        def reset(self) -> tuple[int, dict[str, Any]]:
            return 0, {}

        def step(self, _action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
            return 1, 0.0, True, False, {}

    class Model:
        num_timesteps = 1_000_000

        def predict(self, _obs: int, *, deterministic: bool) -> tuple[int, None]:
            assert deterministic is True
            return 0, None

    monkeypatch.setattr(callbacks, "save_ppo_checkpoint", lambda *_args, **_kwargs: None)
    callback = callbacks.BestCheckpointEvalCallback(
        eval_env_factory=Env,
        eval_freq=5_000_000,
        best_model_path=tmp_path / "ppo_best",
        n_eval_episodes=1,
    )
    model = cast(Any, Model())
    callback.model = model

    callback.num_timesteps = model.num_timesteps
    assert callback._on_step() is True
    model.num_timesteps = 5_000_000
    callback.num_timesteps = model.num_timesteps
    assert callback._on_step() is True
    assert callback.viability_failure_reason is None
    model.num_timesteps = 10_000_000
    callback.num_timesteps = model.num_timesteps
    assert callback._on_step() is False
    assert callback.viability_failure_reason is not None
    assert callback.viability_failure_reason.startswith("FAIL_POLICY_COLLAPSE")


def test_full_training_viability_uses_its_own_factory_and_crossed_thresholds(
    tmp_path: Path,
) -> None:
    class FullTrainingEnv:
        account = SimpleNamespace(equity=100_000.0)
        trade_log: list[dict[str, Any]] = []
        breach_events: list[dict[str, Any]] = []

        def reset(self) -> tuple[int, dict[str, Any]]:
            return 0, {}

        def step(self, _action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
            return 1, 0.0, True, False, {}

        def entry_state_diagnostics(self) -> dict[str, Any]:
            return {
                "entry_state_machine": True,
                "candidate_created": 1,
                "armed_bars": 1,
            }

    class Model:
        def predict(self, _obs: int, *, deterministic: bool) -> tuple[int, None]:
            assert deterministic is True
            return 0, None

    calls = 0

    def full_training_factory() -> FullTrainingEnv:
        nonlocal calls
        calls += 1
        return FullTrainingEnv()

    callback = callbacks.BestCheckpointEvalCallback(
        eval_env_factory=FullTrainingEnv,
        eval_freq=0,
        best_model_path=tmp_path / "ppo_best",
        viability_eval_env_factory=full_training_factory,
        viability_eval_freq=5_000_000,
    )
    callback.model = cast(Any, Model())

    callback.num_timesteps = 5_000_007
    assert callback._on_step() is True
    assert calls == 1
    assert callback.consecutive_inactive_viability_evals == 1
    assert callback.viability_eval_history[0]["timestep"] == 5_000_007

    callback.num_timesteps = 10_000_009
    assert callback._on_step() is False
    assert calls == 2
    assert callback.viability_failure_reason is not None
    assert callback.viability_failure_reason.startswith("FAIL_POLICY_COLLAPSE")


def test_survival_qualification_does_not_rank_profit_or_abort_inactivity(
    tmp_path: Path, monkeypatch: Any
) -> None:
    class ZeroTradeEnv:
        account = SimpleNamespace(equity=100_000.0)
        trade_log: list[dict[str, Any]] = []
        breach_events: list[dict[str, Any]] = []

        def reset(self) -> tuple[int, dict[str, Any]]:
            return 0, {}

        def step(self, _action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
            return 1, 0.0, True, False, {}

        def entry_state_diagnostics(self) -> dict[str, Any]:
            return {"entry_state_machine": True, "candidate_created": 0}

    class Model:
        num_timesteps = 10_000_000

        def predict(self, _obs: int, *, deterministic: bool) -> tuple[int, None]:
            assert deterministic is True
            return 0, None

    calls: list[str] = []

    def prefix_factory() -> ZeroTradeEnv:
        calls.append("prefix")
        return ZeroTradeEnv()

    def full_train_factory() -> ZeroTradeEnv:
        calls.append("full_train")
        return ZeroTradeEnv()

    monkeypatch.setattr(
        callbacks, "save_ppo_checkpoint", lambda *_args, **_kwargs: calls.append("save")
    )
    callback = callbacks.BestCheckpointEvalCallback(
        eval_env_factory=prefix_factory,
        eval_freq=1,
        best_model_path=tmp_path / "ppo_best",
        viability_eval_env_factory=full_train_factory,
        viability_eval_freq=5_000_000,
        survival_objective=True,
    )
    callback.model = cast(Any, Model())

    callback.num_timesteps = 5_000_000
    assert callback._on_step() is True
    callback.num_timesteps = 10_000_000
    assert callback._on_step() is True

    assert calls == ["full_train", "full_train"]
    assert callback.viability_failure_reason is None
    assert callback.consecutive_inactive_viability_evals == 2
    assert callback.best_checkpoint_status == "SURVIVAL_FINAL_CHECKPOINT"


def test_survival_training_ignores_activity_and_equity_abort_settings() -> None:
    cfg = OmegaConf.create(
        {
            "env": {"reward_mode": "survival"},
            "training": {
                "early_abort": {
                    "enabled": True,
                    "stop_on_nonfinite": True,
                    "stop_on_no_trades": True,
                    "stop_on_equity_gate": True,
                }
            },
        }
    )
    callback = _early_abort_callback(cfg)
    assert callback is not None
    assert callback.stop_on_nonfinite is True
    assert callback.stop_on_no_trades is False
    assert callback.stop_on_equity_gate is False


def test_full_training_viability_records_action_coordinates_and_rejections(
    tmp_path: Path,
) -> None:
    class Schema:
        def to_dict(self) -> dict[str, Any]:
            return {"coordinates": ["direction", "risk"]}

    class FullTrainingEnv:
        action_schema = Schema()
        account = SimpleNamespace(equity=100_000.0)
        trade_log: list[dict[str, Any]] = []
        breach_events: list[dict[str, Any]] = []
        _entry_diag = {"rejected_gate": 3, "rejected_rr": 1}

        def __init__(self) -> None:
            self.steps = 0
            self.closed = False

        def reset(self) -> tuple[int, dict[str, Any]]:
            self.steps = 0
            return 0, {}

        def step(self, _action: Any) -> tuple[int, float, bool, bool, dict[str, Any]]:
            self.steps += 1
            return self.steps, 0.0, self.steps == 2, False, {}

        def close(self) -> None:
            self.closed = True

        def entry_state_diagnostics(self) -> dict[str, Any]:
            return {
                "entry_state_machine": True,
                "candidate_created": 1,
                "armed_bars": 1,
            }

    class Model:
        def predict(self, obs: int, *, deterministic: bool) -> tuple[np.ndarray[Any, Any], None]:
            assert deterministic is True
            return np.asarray([float(obs), float(1 - obs)], dtype=np.float32), None

    envs: list[FullTrainingEnv] = []

    def factory() -> FullTrainingEnv:
        env = FullTrainingEnv()
        envs.append(env)
        return env

    callback = callbacks.BestCheckpointEvalCallback(
        eval_env_factory=factory,
        eval_freq=0,
        best_model_path=tmp_path / "ppo_best",
        viability_eval_env_factory=factory,
        viability_eval_freq=5_000_000,
    )
    callback.model = cast(Any, Model())
    callback.num_timesteps = 5_000_000

    assert callback._on_step() is True
    row = callback.viability_eval_history[0]
    assert row["action_coordinate_schema"] == ["direction", "risk"]
    assert row["action_coordinate_schema_mismatch"] is False
    assert row["action_coordinate_diagnostics"]["direction"]["n"] == 2
    assert row["action_coordinate_diagnostics"]["direction"]["mean"] == 0.5
    assert row["action_coordinate_diagnostics"]["direction"]["std"] == 0.5
    assert row["action_coordinate_diagnostics"]["risk"]["mean"] == 0.5
    assert row["entry_funnel_diagnostics"] == {"rejected_gate": 3, "rejected_rr": 1}
    assert envs[0].closed is True


def test_full_training_viability_stops_on_missing_entry_candidates(
    tmp_path: Path,
) -> None:
    class FullTrainingEnv:
        account = SimpleNamespace(equity=100_000.0)
        trade_log: list[dict[str, Any]] = []
        breach_events: list[dict[str, Any]] = []

        def reset(self) -> tuple[int, dict[str, Any]]:
            return 0, {}

        def step(self, _action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
            return 1, 0.0, True, False, {}

        def entry_state_diagnostics(self) -> dict[str, Any]:
            return {"entry_state_machine": True, "candidate_created": 0}

    class Model:
        def predict(self, _obs: int, *, deterministic: bool) -> tuple[int, None]:
            assert deterministic is True
            return 0, None

    callback = callbacks.BestCheckpointEvalCallback(
        eval_env_factory=FullTrainingEnv,
        eval_freq=0,
        best_model_path=tmp_path / "ppo_best",
        viability_eval_env_factory=FullTrainingEnv,
        viability_eval_freq=5_000_000,
    )
    callback.model = cast(Any, Model())
    callback.num_timesteps = 5_000_000

    assert callback._on_step() is False
    assert callback.viability_failure_reason is not None
    assert callback.viability_failure_reason.startswith("FAIL_ENTRY_PATH")


def test_final_split_evaluation_preserves_stochastic_action_mode(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    def fake_evaluate_model(model: object, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"model": model}

    monkeypatch.setattr(training_environments, "evaluate_model", fake_evaluate_model)
    model = object()

    result = training_environments._evaluate_final_split(model, deterministic=False, bars=None)

    assert result == {"model": model}
    assert captured["deterministic"] is False


def test_final_evaluation_mode_uses_experiment_run_override(monkeypatch: Any) -> None:
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"evaluation": {"deterministic": True}})
    monkeypatch.setenv("QUANT_RL_EVALUATION_DETERMINISTIC", "false")

    assert training_environments.final_evaluation_deterministic(cfg) is False


def test_final_evaluation_mode_defaults_to_sampled_policy_actions(monkeypatch: Any) -> None:
    from omegaconf import OmegaConf

    monkeypatch.delenv("QUANT_RL_EVALUATION_DETERMINISTIC", raising=False)

    assert training_environments.final_evaluation_deterministic(OmegaConf.create({})) is False


def test_final_evaluation_mode_preserves_legacy_deterministic_experiment_runs(
    monkeypatch: Any,
) -> None:
    from omegaconf import OmegaConf

    monkeypatch.delenv("QUANT_RL_EVALUATION_DETERMINISTIC", raising=False)

    cfg = OmegaConf.create({"evaluation": {"deterministic": True}})
    assert training_environments.final_evaluation_deterministic(cfg) is True
