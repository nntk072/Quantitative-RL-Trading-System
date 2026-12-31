"""SB3 training callbacks for progress logging and best-checkpoint eval."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from artifacts.atomic import write_json_atomic
from artifacts.checkpoint_resume import (
    copy_checkpoint_artifact,
    write_checkpoint_receipt,
    write_fit_stop_latch,
)
from artifacts.identity import file_sha256
from learning.rl.callback_action_stats import (
    _action_coordinate_names as _action_coordinate_names,
)
from learning.rl.callback_action_stats import (
    _record_action_coordinates as _record_action_coordinates,
)
from learning.rl.callback_action_stats import (
    _summarize_action_coordinates as _summarize_action_coordinates,
)
from learning.rl.checkpoint_runtime import (
    collection_steps,
    serialize_training_runtime,
    training_runtime_path,
    write_training_runtime_payload,
)
from learning.rl.learner import save_sb3_checkpoint
from learning.rl.ppo import clip_policy_log_std
from learning.rl.stopping import decide_early_abort

log = logging.getLogger(__name__)


def save_ppo_checkpoint(model: Any, path: str | Path) -> None:
    """Save a model through ``save_sb3_checkpoint``, for callers that import it from this module.

    Args:
        model: SB3 model to save.
        path: Checkpoint path. See ``save_sb3_checkpoint`` for the file that is written.
    """
    save_sb3_checkpoint(model, path)


try:
    from stable_baselines3.common.callbacks import BaseCallback as _Base

    _SB3_AVAILABLE = True
except ImportError:
    _Base = object  # type: ignore[assignment,misc]
    _SB3_AVAILABLE = False
else:
    from learning.rl.callback_diagnostics import (
        LearningDiagnosticsCallback as LearningDiagnosticsCallback,
    )
    from learning.rl.lagrangian_callback import LagrangianRiskCallback as LagrangianRiskCallback


if _SB3_AVAILABLE:

    class TrainingProgressCallback(_Base):
        """Log a cheap step and FPS heartbeat, with an ETA estimate, at a fixed timestep interval."""

        def __init__(self, log_every: int, total_timesteps: int, verbose: int = 0) -> None:
            """Store the logging interval and the planned total timestep count.

            Args:
                log_every: Log when the timestep count reaches each multiple of this value. 0
                    disables logging.
                total_timesteps: Planned total timesteps, used for the ETA. Negative values are
                    treated as 0.
                verbose: SB3 verbosity level.
            """
            super().__init__(verbose=verbose)
            self.log_every = max(0, int(log_every))
            self.total_timesteps = max(0, int(total_timesteps))
            self._started_at = 0.0
            self._started_step = 0
            self._last_logged_at = 0.0
            self._last_logged_step = 0
            self._next_log = self.log_every

        def _on_training_start(self) -> None:
            """Record the start time and timestep used for the throughput estimates."""
            self._started_at = time.monotonic()
            self._started_step = int(self.num_timesteps)
            self._last_logged_at = self._started_at
            self._last_logged_step = self._started_step

        def _on_step(self) -> bool:
            """Log a ``TRAIN_PROGRESS`` line when the timestep count reaches the next threshold.

            The line gives the recent FPS (since the last line), and the ETA from the average FPS
            since training started.

            Returns:
                Always True, so training continues.
            """
            step = int(self.num_timesteps)
            if self.log_every <= 0 or step < self._next_log:
                return True
            now = time.monotonic()
            interval_seconds = max(now - self._last_logged_at, 1e-9)
            interval_steps = max(step - self._last_logged_step, 0)
            recent_fps = interval_steps / interval_seconds
            total_seconds = max(now - self._started_at, 1e-9)
            average_fps = max(step - self._started_step, 0) / total_seconds
            remaining_steps = max(self.total_timesteps - step, 0)
            eta_seconds = remaining_steps / average_fps if average_fps > 0 else float("inf")
            log.info(
                "TRAIN_PROGRESS step=%d/%d recent_fps=%.1f eta_seconds=%.0f",
                step,
                self.total_timesteps,
                recent_fps,
                eta_seconds,
            )
            self._last_logged_at = now
            self._last_logged_step = step
            self._next_log = self.log_every * (1 + step // self.log_every)
            return True

    class ProgressLoggerCallback(_Base):
        """Record the SB3 logger's values once per rollout and save them to a CSV.

        Captures ``model.logger.name_to_value`` after each rollout collection.
        Note: ``train/*`` metrics in a given row reflect the *previous* training
        step (they are computed after rollout collection, not before); this
        one-rollout lag is negligible for visualisation purposes.

        The CSV is written to *log_path* when training ends.
        """

        def __init__(
            self,
            log_path: str | Path,
            verbose: int = 0,
            *,
            live_seed: int | None = None,
            target_steps: int | None = None,
        ) -> None:
            """Configure the final CSV and optional rollout-level live progress.

            Args:
                log_path: Path to the training progress log.
                verbose: Verbosity level for progress output.
                live_seed: Seed whose progress is reported to the local interface.
                target_steps: Total training transitions requested for the run.
            """
            super().__init__(verbose=verbose)
            self._log_path = Path(log_path)
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._rows: list[dict[str, Any]] = []
            self._episode_rewards: list[float] = []
            self._live_seed = live_seed
            self._target_steps = target_steps
            self._previous_sample: tuple[int, str] | None = None

        def _publish_progress(self, stage: str) -> None:
            """Publish measured model steps for the current seed while fitting.

            Args:
                stage: Current stage or progress event.
            """
            if self._live_seed is None or not self._target_steps:
                return
            steps = int(self.num_timesteps)
            stamp = datetime.now(UTC).isoformat()
            previous = self._previous_sample
            payload = {
                "schema": "training-progress-v1",
                "seed": self._live_seed,
                "stage": stage,
                "steps": steps,
                "target_steps": self._target_steps,
                "device_actual": str(self.model.device)
                if getattr(self.model, "device", None) is not None
                else None,
                "observed_at_utc": stamp,
                "previous_steps": previous[0] if previous else None,
                "previous_at_utc": previous[1] if previous else None,
            }
            try:
                write_json_atomic(
                    self._log_path.with_name("training_progress.json"), payload, default=None
                )
            except OSError:
                log.warning("Could not publish training progress", exc_info=True)
            self._previous_sample = (steps, stamp)

        def _on_training_start(self) -> None:
            """Record the starting timestep for resumed and new fits."""
            self._publish_progress("training")

        def _on_step(self) -> bool:
            """Collect the reward sum of each episode that finished this step.

            SB3 fills ``rollout/ep_rew_mean`` only from ``info["episode"]``, which this
            environment does not provide; the reward sums come from ``episode_equity`` instead.

            Returns:
                Always True, so training continues.
            """
            dones = self.locals.get("dones")
            infos = self.locals.get("infos") or []
            if dones is None:
                return True
            for i, done in enumerate(np.asarray(dones).reshape(-1)):
                if not done or i >= len(infos) or not isinstance(infos[i], dict):
                    continue
                ep = infos[i].get("episode_equity")
                if ep and "reward_sum" in ep:
                    self._episode_rewards.append(float(ep["reward_sum"]))
            return True

        def _on_rollout_end(self) -> None:
            """Append one row holding the timestep, every numeric logger value, and the episode reward mean."""
            row: dict[str, Any] = {"timestep": self.num_timesteps}
            for k, v in self.model.logger.name_to_value.items():
                with contextlib.suppress(TypeError, ValueError):
                    row[k] = float(v)
            if self._episode_rewards:
                row["ep_rew_mean"] = float(np.mean(self._episode_rewards))
            self._episode_rewards = []
            self._rows.append(row)
            self._publish_progress("training")

        def _on_training_end(self) -> None:
            """Write the recorded rows to the CSV when there are any."""
            self._publish_progress("training_complete")
            if self._rows:
                pd.DataFrame(self._rows).to_csv(self._log_path, index=False)

    class EpisodeEquityCallback(_Base):
        """Write one row per finished training episode to ``episode_equity.csv``.

        Warns when the shaped reward sum is positive while end equity is
        below the episode start. That is the reward/equity mismatch.
        """

        def __init__(self, log_path: str | Path, verbose: int = 0) -> None:
            """Create the output directory and fix the CSV column order.

            Args:
                log_path: CSV file to append episode rows to. Parent directories are created now.
                verbose: SB3 verbosity level.
            """
            super().__init__(verbose=verbose)
            self._log_path = Path(log_path)
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._columns = [
                "timestep",
                "environment_index",
                "end_equity",
                "start_equity",
                "equity_delta",
                "reward_sum",
                "n_trades",
                "episode_steps",
                "completed_data_split",
                "episode_end_reason",
                "breach_reason",
            ]

        def _on_step(self) -> bool:
            """Append one CSV row for each environment that finished an episode this step.

            Episodes are read from the step info under ``episode_equity``. A warning is logged when
            an episode's reward sum is positive but its equity fell. The header is written only when
            the file does not yet exist.

            Returns:
                Always True, so training continues.
            """
            dones = self.locals.get("dones")
            infos = self.locals.get("infos") or []
            if dones is None:
                return True
            rows: list[dict[str, Any]] = []
            for i, done in enumerate(np.asarray(dones).reshape(-1)):
                if not done or i >= len(infos):
                    continue
                ep = infos[i].get("episode_equity") if isinstance(infos[i], dict) else None
                if not ep:
                    continue
                end_equity: float = float(ep["end_equity"])
                start_equity: float = float(ep["start_equity"])
                reward_sum: float = float(ep["reward_sum"])
                equity_delta = end_equity - start_equity
                row = {
                    "timestep": int(self.num_timesteps),
                    "environment_index": int(i),
                    "end_equity": end_equity,
                    "start_equity": start_equity,
                    "equity_delta": equity_delta,
                    "reward_sum": reward_sum,
                    "n_trades": int(ep["n_trades"]),
                    "episode_steps": int(ep.get("episode_steps", 0)),
                    "completed_data_split": bool(ep.get("completed_data_split", False)),
                    "episode_end_reason": str(ep.get("episode_end_reason") or ""),
                    "breach_reason": str(ep.get("breach_reason") or ""),
                }
                rows.append(row)
                if reward_sum > 0.0 and end_equity < start_equity:
                    log.warning(
                        "episode reward %.4f is positive but equity fell %.2f (breach=%s)",
                        reward_sum,
                        -equity_delta,
                        row["breach_reason"] or "none",
                    )
            if rows:
                pd.DataFrame(rows, columns=self._columns).to_csv(
                    self._log_path,
                    mode="a",
                    header=not self._log_path.exists(),
                    index=False,
                )
            return True

        def _on_training_end(self) -> None:
            """Create a header-only CSV when no episode finished during training."""
            if not self._log_path.exists():
                pd.DataFrame(columns=self._columns).to_csv(self._log_path, index=False)

    class BestCheckpointEvalCallback(_Base):
        """Save the policy with the highest end equity on a train-calendar rollout.

        The score is the account equity at the end of the rollout, not the
        shaped episode reward. A higher reward with a lower balance does not
        replace the saved checkpoint. The rollout uses deterministic actions
        so a repeated evaluation of a fixed policy and data slice is stable.

        Args:
            eval_env_factory: ``() -> TradingEnv`` returning a *fresh* evaluation environment.
                Called for every evaluation, because reusing one environment would leak rollout
                state between evaluations.
            eval_freq: Evaluate each time the timestep count reaches another multiple of this value.
                Ignored when ``survival_objective`` is set. Values of 0 or less disable it.
            best_model_path: Base path of the best checkpoint. It is saved as ``<path>.zip``
                (see ``save_sb3_checkpoint``).
            n_eval_episodes: Number of rollouts averaged for each evaluation. The default of 1 is
                cheap but noisy.
            verbose: SB3 verbosity level. Also enables printed status lines.
            viability_eval_env_factory: Factory for the full-calendar viability replay. Defaults to
                ``eval_env_factory``.
            viability_eval_freq: Timesteps between viability replays. Values of 0 or less disable
                them.
            survival_objective: Set for survival qualification. Disables the periodic best-checkpoint
                selection and enables the survival status label.
            allow_no_trade: Treat a breach-free rollout with no completed trades as eligible.
            restore_best_model: Restore the selected checkpoint when training ends.
        """

        def __init__(
            self,
            eval_env_factory: Any,
            eval_freq: int = 5,
            best_model_path: str | Path = "best_model",
            n_eval_episodes: int = 1,
            verbose: int = 0,
            viability_eval_env_factory: Any | None = None,
            viability_eval_freq: int = 5_000_000,
            survival_objective: bool = False,
            allow_no_trade: bool = False,
            restore_best_model: bool = False,
        ) -> None:
            """Store the evaluation settings and create the checkpoint directory.

            Args:
                eval_env_factory: Factory for a fresh evaluation environment.
                eval_freq: Timestep interval for best-checkpoint evaluation.
                best_model_path: Base path of the best checkpoint.
                n_eval_episodes: Rollouts averaged for each evaluation.
                verbose: SB3 verbosity level.
                viability_eval_env_factory: Factory for the viability replay environment. Defaults
                    to ``eval_env_factory``.
                viability_eval_freq: Timestep interval for viability replays.
                survival_objective: Use the survival qualification mode.
                allow_no_trade: Treat a breach-free, trade-free evaluation as eligible.
                restore_best_model: Restore the selected checkpoint at training end.
            """
            super().__init__(verbose=verbose)
            self._eval_env_factory = eval_env_factory
            self._eval_freq = int(eval_freq)
            self._best_model_path = Path(best_model_path)
            self._best_model_sha256: str | None = None
            self._best_model_path.parent.mkdir(parents=True, exist_ok=True)
            self._n_eval_episodes = int(n_eval_episodes)
            self._next_eval_at = self._eval_freq
            self._viability_eval_env_factory = viability_eval_env_factory or eval_env_factory
            self._viability_eval_freq = int(viability_eval_freq)
            self._next_viability_eval_at = self._viability_eval_freq
            self._survival_objective = bool(survival_objective)
            self._allow_no_trade = bool(allow_no_trade)
            self._restore_best_model = bool(restore_best_model)
            self.viability_eval_history: list[dict[str, Any]] = []
            self.best_end_equity: float = -np.inf
            # Kept in sync with ``best_end_equity`` so older callers still read a score.
            self.best_mean_reward: float = -np.inf
            self.best_n_trades = 0
            self.best_checkpoint_timestep: int | None = None
            self._last_eval_timestep: int | None = None
            self._has_best_checkpoint = False
            self.best_checkpoint_status = (
                "SURVIVAL_FINAL_CHECKPOINT" if self._survival_objective else "NO_ACTIVE_CHECKPOINT"
            )
            self.consecutive_inactive_viability_evals = 0
            self.viability_failure_reason: str | None = None
            self.stop_marker: Path | None = None

        def _on_step(self) -> bool:
            """Run evaluations when the timestep count crosses a threshold, then report the status.

            Vectorized PPO advances the timestep count by ``n_envs`` per step, so the check uses
            threshold crossings. An exact-multiple check could miss a threshold entirely.

            Returns:
                False once a viability failure has been recorded, which stops ``learn()``. True
                otherwise.
            """
            if (
                not self._survival_objective
                and self._eval_freq > 0
                and self.num_timesteps >= self._next_eval_at
            ):
                self._run_eval()
                while self._next_eval_at <= self.num_timesteps:
                    self._next_eval_at += self._eval_freq
            if self._viability_eval_freq > 0 and self.num_timesteps >= self._next_viability_eval_at:
                self._run_viability_eval()
                while self._next_viability_eval_at <= self.num_timesteps:
                    self._next_viability_eval_at += self._viability_eval_freq
            if self.viability_failure_reason is not None and self.stop_marker is not None:
                write_fit_stop_latch(
                    self.stop_marker,
                    reason=self.viability_failure_reason,
                    timestep=self.num_timesteps,
                )
            return self.viability_failure_reason is None

        def _run_eval(self) -> None:
            """Evaluate the policy and save it when it beats the best end equity so far.

            An evaluation is ineligible, and nothing is saved, when it has no completed trades (unless
            ``allow_no_trade``), any episode recorded a breach, or the mean end equity is not finite.
            Eligible evaluations update ``best_checkpoint_status``. A new best is saved with
            ``save_ppo_checkpoint``.
            """
            self._last_eval_timestep = int(self.num_timesteps)
            end_equities: list[float] = []
            completed_trades = 0
            survival_valid = True
            for _ in range(self._n_eval_episodes):
                env = self._eval_env_factory()
                obs, _ = env.reset()
                done = truncated = False
                while not (done or truncated):
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, _reward, done, truncated, _ = env.step(action)
                equity = float(env.account.equity)
                end_equities.append(equity)
                trade_log = getattr(env, "trade_log", ())
                closing_types = {
                    "close",
                    "eod_close",
                    "forced_close",
                    "stop_close",
                    "tp_close",
                }
                completed_trades += sum(
                    1 for trade in trade_log if trade.get("type") in closing_types
                )
                survival_valid = survival_valid and not bool(getattr(env, "breach_events", ()))
            end_equity = float(np.mean(end_equities))
            if (
                (completed_trades < 1 and not self._allow_no_trade)
                or not survival_valid
                or not np.isfinite(end_equity)
            ):
                if not self._has_best_checkpoint:
                    self.best_checkpoint_status = "NO_ACTIVE_CHECKPOINT"
                if self.verbose:
                    print(
                        "[BestCheckpointEval] ineligible "
                        f"trades={completed_trades} survival_valid={survival_valid} "
                        f"end_equity_finite={np.isfinite(end_equity)}"
                    )
                return
            self.best_checkpoint_status = "ACTIVE_CHECKPOINT_AVAILABLE"
            if end_equity > self.best_end_equity:
                self.best_end_equity = end_equity
                self.best_mean_reward = end_equity
                self.best_n_trades = completed_trades
                self.best_checkpoint_timestep = int(self.num_timesteps)
                save_ppo_checkpoint(self.model, self._best_model_path)
                best_file = Path(f"{self._best_model_path}.zip")
                self._best_model_sha256 = file_sha256(best_file) if best_file.is_file() else None
                self._has_best_checkpoint = True
                if self.verbose:
                    print(
                        f"[BestCheckpointEval] new best end_equity={end_equity:.2f} at "
                        f"timestep={self.num_timesteps} → saved {self._best_model_path}"
                    )

        def _on_training_end(self) -> None:
            """Evaluate at the final timestep if needed, then restore the best checkpoint.

            Does nothing unless ``restore_best_model`` is set. Restoration reads ``<path>.zip`` when it
            exists and otherwise ``<path>``, with ``exact_match=True``.
            """
            if not self._restore_best_model:
                return
            current_timestep = int(getattr(self.model, "num_timesteps", self.num_timesteps))
            if current_timestep != self._last_eval_timestep:
                self.num_timesteps = current_timestep
                self._run_eval()
            if not self._has_best_checkpoint:
                return
            checkpoint_path = Path(f"{self._best_model_path}.zip")
            if not checkpoint_path.is_file():
                checkpoint_path = self._best_model_path
            self.model.set_parameters(str(checkpoint_path), exact_match=True)

        def _run_viability_eval(self) -> None:
            """Replay the full training calendar deterministically and record the result.

            Runs ``n_eval_episodes`` episodes from the viability factory and appends one row to
            ``viability_eval_history``. It collects trade counts, the survival and finiteness
            checks, entry-funnel diagnostics, and per-coordinate action statistics. Each environment
            is closed afterward.

            Failure reasons are recorded only when ``survival_objective`` is off. A
            ``FAIL_ENTRY_PATH`` is recorded when the entry state machine is active, no candidates were
            created, and the evaluation is inactive, at 5,000,000 or more timesteps. A
            ``FAIL_POLICY_COLLAPSE`` is recorded at 10,000,000 or more timesteps after two consecutive
            inactive evaluations. Both thresholds are fixed in code. Once set,
            ``viability_failure_reason`` stops training in ``_on_step``.
            """
            end_equities: list[float] = []
            completed_trades = 0
            survival_valid = True
            entry_state: dict[str, Any] = {}
            entry_funnel_diagnostics: dict[str, int] = {}
            action_coordinate_totals: dict[str, dict[str, float]] = {}
            action_coordinate_schema: list[str] | None = None
            action_coordinate_schema_mismatch = False
            for _ in range(self._n_eval_episodes):
                env = self._viability_eval_env_factory()
                try:
                    obs, _ = env.reset()
                    done = truncated = False
                    while not (done or truncated):
                        action, _ = self.model.predict(obs, deterministic=True)
                        action_values = np.asarray(action).reshape(-1)
                        names = _action_coordinate_names(env, int(action_values.size))
                        if action_coordinate_schema is None:
                            action_coordinate_schema = names
                        elif names != action_coordinate_schema:
                            action_coordinate_schema_mismatch = True
                        _record_action_coordinates(action_coordinate_totals, action, names)
                        obs, _reward, done, truncated, _ = env.step(action)
                    end_equities.append(float(env.account.equity))
                    trade_log = getattr(env, "trade_log", ())
                    closing_types = {
                        "close",
                        "eod_close",
                        "forced_close",
                        "stop_close",
                        "tp_close",
                    }
                    completed_trades += sum(
                        1 for trade in trade_log if trade.get("type") in closing_types
                    )
                    survival_valid = survival_valid and not bool(getattr(env, "breach_events", ()))
                    entry_diag = getattr(env, "_entry_diag", {})
                    if isinstance(entry_diag, dict):
                        for key, value in entry_diag.items():
                            if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
                                entry_funnel_diagnostics[str(key)] = entry_funnel_diagnostics.get(
                                    str(key), 0
                                ) + int(value)
                    state_fn = getattr(env, "entry_state_diagnostics", None)
                    if callable(state_fn):
                        state = state_fn()
                        if isinstance(state, dict):
                            for key, value in state.items():
                                if isinstance(value, (int, float, np.integer, np.floating)):
                                    entry_state[str(key)] = entry_state.get(str(key), 0) + value
                                else:
                                    entry_state[str(key)] = value
                finally:
                    close = getattr(env, "close", None)
                    if callable(close):
                        close()
            end_equity = float(np.mean(end_equities))
            finite_equity = bool(np.isfinite(end_equity))
            row: dict[str, Any] = {
                "timestep": int(self.num_timesteps),
                "deterministic_n_trades": int(completed_trades),
                "candidate_created": int(entry_state.get("candidate_created", 0)),
                "armed": int(entry_state.get("armed_bars", 0)),
                "trigger_requested": int(entry_state.get("trigger_requested", 0)),
                "trigger_refused": int(entry_state.get("trigger_refused", 0)),
                "opened": int(entry_state.get("entered", 0)),
                "closed": int(entry_state.get("closed", 0)),
                "entry_funnel_diagnostics": entry_funnel_diagnostics,
                "action_coordinate_schema": action_coordinate_schema or [],
                "action_coordinate_schema_mismatch": action_coordinate_schema_mismatch,
                "action_coordinate_diagnostics": _summarize_action_coordinates(
                    action_coordinate_totals
                ),
                "survival_valid": bool(survival_valid),
                "end_equity_finite": finite_equity,
                "entry_state_diagnostics": entry_state,
            }
            self.viability_eval_history.append(row)

            inactive = completed_trades == 0 and survival_valid and finite_equity
            self.consecutive_inactive_viability_evals = (
                self.consecutive_inactive_viability_evals + 1 if inactive else 0
            )
            if (
                not self._survival_objective
                and inactive
                and self.num_timesteps >= 5_000_000
                and bool(entry_state.get("entry_state_machine", False))
                and int(entry_state.get("candidate_created", 0)) == 0
            ):
                self.viability_failure_reason = (
                    "FAIL_ENTRY_PATH: full training replay created no entry candidates"
                )
            elif (
                not self._survival_objective
                and self.num_timesteps >= 10_000_000
                and self.consecutive_inactive_viability_evals >= 2
            ):
                self.viability_failure_reason = (
                    "FAIL_POLICY_COLLAPSE: full training replay has zero trades "
                    "at consecutive 5M checkpoints"
                )
            if self.verbose:
                print(
                    "[TrainingViabilityEval] "
                    f"step={self.num_timesteps} trades={completed_trades} "
                    f"survival_valid={survival_valid} "
                    f"end_equity_finite={finite_equity} "
                    f"entry_state={entry_state}"
                )

    class ClipLogStdCallback(_Base):
        """Clamp the policy's ``log_std`` at training start, at each rollout start, and at training end.

        Does nothing for policies without a ``log_std`` parameter, such as discrete policies.
        """

        def __init__(
            self,
            log_std_min: float = -0.7,
            log_std_max: float = 0.0,
            verbose: int = 0,
        ) -> None:
            """Store the clamp bounds.

            Args:
                log_std_min: Lower clamp bound for ``log_std``.
                log_std_max: Upper clamp bound for ``log_std``.
                verbose: SB3 verbosity level.
            """
            super().__init__(verbose=verbose)
            self.log_std_min = float(log_std_min)
            self.log_std_max = float(log_std_max)

        def _clip(self) -> None:
            """Clamp the policy's ``log_std`` in place to the configured bounds."""
            clip_policy_log_std(self.model.policy, self.log_std_min, self.log_std_max)

        def _on_training_start(self) -> None:
            """Clamp ``log_std`` before the first rollout."""
            self._clip()

        def _on_rollout_start(self) -> None:
            """Clamp ``log_std`` before each rollout is collected."""
            self._clip()

        def _on_step(self) -> bool:
            """Do nothing per step.

            Returns:
                Always True, so training continues.
            """
            return True

        def _on_training_end(self) -> None:
            """Clamp ``log_std`` after the last update."""
            self._clip()

    class PeriodicCheckpointCallback(_Base):
        """Save the policy every ``save_freq`` environment timesteps.

        SB3's ``CheckpointCallback`` counts VecEnv calls rather than environment timesteps, so its
        interval drifts when ``n_envs`` is large. This callback uses ``model.num_timesteps`` instead.
        Each save also refreshes ``<latest_name>.zip``.
        """

        def __init__(
            self,
            save_freq: int,
            save_path: str | Path,
            name_prefix: str = "ppo_ckpt",
            latest_name: str = "ppo_latest",
            checkpoint_identity: Mapping[str, Any] | None = None,
            verbose: int = 1,
        ) -> None:
            """Store the save schedule and the optional checkpoint identity.

            Args:
                save_freq: Timesteps between saves. Values of 0 or less disable saving.
                save_path: Directory for the checkpoints. Created at training start.
                name_prefix: Prefix of the timestamped checkpoint names.
                latest_name: Base name of the always-refreshed latest checkpoint.
                checkpoint_identity: Frozen fit identity. When set, each checkpoint also gets a
                    training-runtime sidecar and a receipt, so it can be resumed.
                verbose: SB3 verbosity level. Also enables the save message.
            """
            super().__init__(verbose=verbose)
            self.save_freq = int(save_freq)
            self.save_path = Path(save_path)
            self.name_prefix = name_prefix
            self.latest_name = latest_name
            self.checkpoint_identity = (
                dict(checkpoint_identity) if checkpoint_identity is not None else None
            )
            self._next_save = self.save_freq if self.save_freq > 0 else None
            self._save_pending = False

        def _init_callback(self) -> None:
            """Create the save directory and align the next save with the current timestep."""
            self.save_path.mkdir(parents=True, exist_ok=True)
            current = int(getattr(self.model, "num_timesteps", 0))
            if self.save_freq > 0:
                self._next_save = (current // self.save_freq + 1) * self.save_freq
            self._save_pending = False

        def _save(self) -> None:
            """Write the timestamped and latest checkpoints, plus sidecars and receipts when required.

            The timestamped checkpoint is named ``<name_prefix>_<timestep>_steps``. Each save writes
            both checkpoints. With ``checkpoint_identity`` set, each one also gets a serialized
            runtime sidecar, and the same payload digest is recorded in its receipt.
            """
            if self.checkpoint_identity and "studio_scope" in self.checkpoint_identity:
                rollout = collection_steps(self.model)
                step = int(self.num_timesteps)
                budget = int(self.checkpoint_identity["requested_transitions"])
                if (
                    rollout <= 0
                    or step <= 0
                    or step >= budget
                    or step % rollout
                    or int(self.model.num_timesteps) != step
                ):
                    raise ValueError(
                        "resumable checkpoint requires an updated rollout before the budget"
                    )
            ckpt = self.save_path / f"{self.name_prefix}_{self.num_timesteps}_steps"
            save_ppo_checkpoint(self.model, ckpt)
            save_ppo_checkpoint(self.model, self.save_path / self.latest_name)
            if self.checkpoint_identity is not None:
                callback_root = getattr(self.model, "_checkpoint_callback_root", self.parent)
                if "studio_scope" in self.checkpoint_identity:
                    callbacks = (
                        callback_root
                        if isinstance(callback_root, list)
                        else getattr(callback_root, "callbacks", [callback_root])
                    )
                    for callback in callbacks:
                        if (
                            isinstance(callback, BestCheckpointEvalCallback)
                            and callback._has_best_checkpoint
                        ):
                            best = Path(f"{callback._best_model_path}.zip")
                            if not callback._best_model_sha256:
                                raise ValueError("best checkpoint identity is unavailable")
                            copy_checkpoint_artifact(
                                best, Path(f"{ckpt}.zip.best.zip"), callback._best_model_sha256
                            )
                runtime_payload = serialize_training_runtime(self.model, callback_root)
                runtime_digest = hashlib.sha256(runtime_payload).hexdigest()
                for checkpoint in (
                    Path(f"{ckpt}.zip"),
                    self.save_path / f"{self.latest_name}.zip",
                ):
                    write_training_runtime_payload(
                        training_runtime_path(checkpoint), runtime_payload
                    )
                    write_checkpoint_receipt(
                        checkpoint,
                        identity=self.checkpoint_identity,
                        num_timesteps=self.num_timesteps,
                        training_runtime_sha256=runtime_digest,
                    )
            if self.verbose:
                print(f"[PeriodicCheckpoint] timestep={self.num_timesteps} → {ckpt}.zip")

        def _on_step(self) -> bool:
            """Mark a save as pending when a threshold is crossed. The save runs at the next boundary.

            Returns:
                Always True, so training continues.
            """
            if self._next_save is None or self.save_freq <= 0:
                return True
            if self.num_timesteps >= self._next_save:
                self._save_pending = True
                crossed = 1 + (self.num_timesteps - self._next_save) // self.save_freq
                self._next_save += self.save_freq * crossed
            return True

        def _on_rollout_start(self) -> None:
            """Save a pending checkpoint, which runs after the previous rollout's update."""
            if self._save_pending:
                self._save_pending = False
                self._save()

        def _fit_latch_path(self) -> Path:
            """Keep registered fold termination separate from the seed and other folds.

            Returns:
                Path to the terminal latch for this seed and fold.
            """
            if (
                self.checkpoint_identity
                and self.checkpoint_identity.get("phase") == "walk_forward_fold"
            ):
                return self.save_path / "fit_end_latch.json"
            return self.save_path.parent / "fit_end_latch.json"

        def _on_rollout_end(self) -> None:
            """Latch the final rollout before SB3 performs its last optimizer update.

            A process can die after that update and before training_end runs. Once the
            budget has been collected, conservatively disallow resuming an older checkpoint.
            """
            if self.checkpoint_identity and "studio_scope" in self.checkpoint_identity:
                budget = int(self.checkpoint_identity["requested_transitions"])
                if self.num_timesteps >= budget:
                    write_fit_stop_latch(
                        self._fit_latch_path(),
                        reason="training_budget_collected",
                        timestep=self.num_timesteps,
                    )

        def _on_training_end(self) -> None:
            """Discard partial saves and latch the terminal state before returning to the runner."""
            self._save_pending = False
            if self.checkpoint_identity and "studio_scope" in self.checkpoint_identity:
                write_fit_stop_latch(
                    self._fit_latch_path(),
                    reason="training_ended",
                    timestep=self.num_timesteps,
                )

    class EarlyAbortCallback(_Base):
        """Stop ``learn()`` on invalid metrics or configured hard-risk conditions.

        Returning ``False`` from ``_on_step`` is the Stable-Baselines3 stop.
        Hard-risk and no-trade checks wait until ``min_timesteps``. A peak-DD
        policy miss is reported for policy fit and never stops optimization.
        A non-finite logged metric stops immediately.
        """

        def __init__(
            self,
            min_timesteps: int = 5_000_000,
            window: int = 4,
            stop_on_nonfinite: bool = True,
            stop_on_no_trades: bool = False,
            stop_on_equity_gate: bool = False,
            verbose: int = 0,
        ) -> None:
            """Store the stop rules.

            Args:
                min_timesteps: Timesteps before the windowed hard-risk and no-trade stops can fire.
                window: Number of most recent finished episodes checked by the windowed stops.
                stop_on_nonfinite: Stop when a finished episode or a logged metric is not finite.
                stop_on_no_trades: Stop when the windowed episodes show no trades.
                stop_on_equity_gate: Stop when the windowed episodes hit the equity gate.
                verbose: SB3 verbosity level.
            """
            super().__init__(verbose=verbose)
            self.min_timesteps = int(min_timesteps)
            self.window = int(window)
            self.stop_on_nonfinite = bool(stop_on_nonfinite)
            self.stop_on_no_trades = bool(stop_on_no_trades)
            self.stop_on_equity_gate = bool(stop_on_equity_gate)
            self._episodes: list[dict[str, Any]] = []
            self._nonfinite = False
            self.reason: str | None = None
            self.stop_marker: Path | None = None

        def _note_episode(self, ep: dict[str, Any]) -> None:
            """Record a finished episode and flag the run if a tracked value is not a finite number.

            Args:
                ep: Episode summary from the step info. The tracked keys are ``end_equity``,
                    ``start_equity``, ``slope``, ``max_peak_trailing_dd``, ``peak_trailing_dd_limit``,
                    and ``reward_sum``. Keys that are missing are skipped.
            """
            for key in (
                "end_equity",
                "start_equity",
                "slope",
                "max_peak_trailing_dd",
                "peak_trailing_dd_limit",
                "reward_sum",
            ):
                if key not in ep:
                    continue
                try:
                    if not np.isfinite(float(ep[key])):
                        self._nonfinite = True
                except (TypeError, ValueError):
                    self._nonfinite = True
            self._episodes.append(ep)

        def _on_rollout_end(self) -> None:
            """Flag the run as non-finite when a logged metric is NaN or infinite.

            ``explained_variance`` is skipped. SB3 sets it to NaN when every return in the rollout is 0.
            Does nothing when ``stop_on_nonfinite`` is off.
            """
            if not self.stop_on_nonfinite:
                return
            logger = getattr(self.model, "logger", None)
            values = getattr(logger, "name_to_value", {}) if logger is not None else {}
            for key, value in values.items():
                # SB3 sets this to NaN when every return in the rollout is 0.
                if str(key).endswith("explained_variance"):
                    continue
                try:
                    if not np.isfinite(float(value)):
                        self._nonfinite = True
                        return
                except (TypeError, ValueError):
                    continue

        def _on_step(self) -> bool:
            """Record finished episodes, then ask ``decide_early_abort`` whether to stop.

            Stop reasons come from ``decide_early_abort``. A stop logs an ``EARLY_ABORT`` error and
            stores the reason in ``reason``.

            Returns:
                False to stop ``learn()``, True to continue.
            """
            dones = self.locals.get("dones")
            infos = self.locals.get("infos") or []
            if dones is not None:
                for i, done in enumerate(np.asarray(dones).reshape(-1)):
                    if not done or i >= len(infos):
                        continue
                    info = infos[i]
                    ep = info.get("episode_equity") if isinstance(info, dict) else None
                    if ep:
                        self._note_episode(ep)
            reason = decide_early_abort(
                self._episodes,
                num_timesteps=int(self.num_timesteps),
                min_timesteps=self.min_timesteps,
                window=self.window,
                nonfinite=self._nonfinite,
                stop_on_nonfinite=self.stop_on_nonfinite,
                stop_on_no_trades=self.stop_on_no_trades,
                stop_on_equity_gate=self.stop_on_equity_gate,
            )
            if reason is None:
                return True
            self.reason = reason
            if self.stop_marker is not None:
                write_fit_stop_latch(self.stop_marker, reason=reason, timestep=self.num_timesteps)
            log.error("EARLY_ABORT %s at timestep=%s", reason, self.num_timesteps)
            return False

else:

    class TrainingProgressCallback:  # type: ignore[no-redef]
        """Stub that rejects construction when stable-baselines3 is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Raise ImportError, because the callback needs stable-baselines3.

            Args:
                *args: Positional callback configuration, ignored by this stub.
                **kwargs: Named callback configuration, ignored by this stub.

            Raises:
                ImportError: Always.
            """
            raise ImportError("stable-baselines3 is required for TrainingProgressCallback")

    class ProgressLoggerCallback:  # type: ignore[no-redef]
        """Stub that rejects construction when stable-baselines3 is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Raise ImportError, because the callback needs stable-baselines3.

            Args:
                *args: Positional callback configuration, ignored by this stub.
                **kwargs: Named callback configuration, ignored by this stub.

            Raises:
                ImportError: Always.
            """
            raise ImportError(
                "stable-baselines3 is required for ProgressLoggerCallback. "
                "Install it with: pip install stable-baselines3"
            )

    class LearningDiagnosticsCallback:  # type: ignore[no-redef]
        """Stub that rejects construction when stable-baselines3 is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Raise ImportError, because the callback needs stable-baselines3.

            Args:
                *args: Positional callback configuration, ignored by this stub.
                **kwargs: Named callback configuration, ignored by this stub.

            Raises:
                ImportError: Always.
            """
            raise ImportError("stable-baselines3 is required for LearningDiagnosticsCallback")

    class EpisodeEquityCallback:  # type: ignore[no-redef]
        """Stub that rejects construction when stable-baselines3 is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Raise ImportError, because the callback needs stable-baselines3.

            Args:
                *args: Positional callback configuration, ignored by this stub.
                **kwargs: Named callback configuration, ignored by this stub.

            Raises:
                ImportError: Always.
            """
            raise ImportError(
                "stable-baselines3 is required for EpisodeEquityCallback. "
                "Install it with: pip install stable-baselines3"
            )

    class BestCheckpointEvalCallback:  # type: ignore[no-redef]
        """Stub that rejects construction when stable-baselines3 is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Raise ImportError, because the callback needs stable-baselines3.

            Args:
                *args: Positional callback configuration, ignored by this stub.
                **kwargs: Named callback configuration, ignored by this stub.

            Raises:
                ImportError: Always.
            """
            raise ImportError(
                "stable-baselines3 is required for BestCheckpointEvalCallback. "
                "Install it with: pip install stable-baselines3"
            )

    class ClipLogStdCallback:  # type: ignore[no-redef]
        """Stub that rejects construction when stable-baselines3 is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Raise ImportError, because the callback needs stable-baselines3.

            Args:
                *args: Positional callback configuration, ignored by this stub.
                **kwargs: Named callback configuration, ignored by this stub.

            Raises:
                ImportError: Always.
            """
            raise ImportError(
                "stable-baselines3 is required for ClipLogStdCallback. "
                "Install it with: pip install stable-baselines3"
            )

    class PeriodicCheckpointCallback:  # type: ignore[no-redef]
        """Stub that rejects construction when stable-baselines3 is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Raise ImportError, because the callback needs stable-baselines3.

            Args:
                *args: Positional callback configuration, ignored by this stub.
                **kwargs: Named callback configuration, ignored by this stub.

            Raises:
                ImportError: Always.
            """
            raise ImportError(
                "stable-baselines3 is required for PeriodicCheckpointCallback. "
                "Install it with: pip install stable-baselines3"
            )

    class LagrangianRiskCallback:  # type: ignore[no-redef]
        """Stub that rejects construction when stable-baselines3 is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Raise ImportError, because the callback needs stable-baselines3.

            Args:
                *args: Positional callback configuration, ignored by this stub.
                **kwargs: Named callback configuration, ignored by this stub.

            Raises:
                ImportError: Always.
            """
            raise ImportError("stable-baselines3 is required for LagrangianRiskCallback")

    class EarlyAbortCallback:  # type: ignore[no-redef]
        """Stub that rejects construction when stable-baselines3 is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Raise ImportError, because the callback needs stable-baselines3.

            Args:
                *args: Positional callback configuration, ignored by this stub.
                **kwargs: Named callback configuration, ignored by this stub.

            Raises:
                ImportError: Always.
            """
            raise ImportError(
                "stable-baselines3 is required for EarlyAbortCallback. "
                "Install it with: pip install stable-baselines3"
            )
