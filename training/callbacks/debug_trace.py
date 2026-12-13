"""Flight recorder for a PPO training run.

One JSON line per update, plus an incident when training raises, a number is
non-finite, or a check returns a reason. Extra collectors and checks are
ordinary functions, so a later bug does not need a new log format.
"""

from __future__ import annotations

import contextlib
import json
import math
import sys
import traceback
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from simulation.environment.diagnostics import (
    DebugStepError,
    jsonable,
)

Check = Callable[[Sequence[Mapping[str, Any]]], str]
Collector = Callable[[Any, Mapping[str, Any]], Mapping[str, Any]]


def merge_env_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Combine per-environment debug windows into one summary.

    Reward parts are summed and scaled to a per-1k-step rate. Means are weighted by step
    count, and missing or empty windows are skipped.

    Args:
        rows: Per-environment window mappings from ``debug_flush``; ``None`` or empty entries are ignored.

    Returns:
        Summary mapping with ``reward_steps``, ``reward_per_1k``, breach, open, shaping,
        entry-risk, soft-band, spike, and nonzero-fraction fields.
    """
    usable = [row for row in rows if row]
    n = sum(int(row.get("n", 0)) for row in usable)
    parts: dict[str, float] = {}
    for row in usable:
        for key, value in dict(row.get("parts", {})).items():
            parts[key] = parts.get(key, 0.0) + float(value)
    scale = 1000.0 / max(1, n)
    entries = sum(int(row.get("entries", 0)) for row in usable)
    risk = sum(float(row.get("risk_sum", 0.0)) for row in usable)
    closes = sum(int(row.get("closes", 0)) for row in usable)
    spike_num = sum(float(row.get("spike_share", 0.0)) * int(row.get("n", 0)) for row in usable)
    nonzero_num = sum(float(row.get("nonzero", 0.0)) * int(row.get("n", 0)) for row in usable)
    return {
        "reward_steps": n,
        "reward_per_1k": {key: float(value) * scale for key, value in parts.items()},
        "breach_events": sum(int(row.get("breach_events", 0)) for row in usable),
        "opens": sum(int(row.get("opens", 0)) for row in usable),
        "shape_on_open": sum(int(row.get("shape_on_open", 0)) for row in usable),
        "shape_on_hold": sum(int(row.get("shape_on_hold", 0)) for row in usable),
        "entries": entries,
        "mean_entry_risk": (risk / entries) if entries else 0.0,
        "soft_daily_nz": sum(int(row.get("soft_daily_nz", 0)) for row in usable),
        "soft_daily_repeat": sum(int(row.get("soft_daily_repeat", 0)) for row in usable),
        "soft_year_nz": sum(int(row.get("soft_year_nz", 0)) for row in usable),
        "soft_year_repeat": sum(int(row.get("soft_year_repeat", 0)) for row in usable),
        "spike_share": (spike_num / n) if n else 0.0,
        "nonzero_frac": (nonzero_num / n) if n else 0.0,
        "structure_sl_share": (
            sum(int(row.get("structure_sl", 0)) for row in usable) / closes if closes else 0.0
        ),
        "structure_tp_share": (
            sum(int(row.get("structure_tp", 0)) for row in usable) / closes if closes else 0.0
        ),
    }


def collect_rollout(model: Any) -> dict[str, Any]:
    """Return the return, value, and account correlations of the current rollout buffer.

    Args:
        model: Model whose rollout buffer is read.

    Returns:
        Mapping of the correlation statistics; empty entries when the buffer has too few samples.
    """
    empty = {
        "timesteps": int(getattr(model, "num_timesteps", 0) or 0),
        "ret_mean": 0.0,
        "ret_std": 0.0,
        "val_mean": 0.0,
        "val_std": 0.0,
        "explained_variance": 0.0,
        "mc_mean": 0.0,
        "mc_std": 0.0,
        "corr_val_open_pnl": 0.0,
        "corr_boot_open_pnl": 0.0,
        "corr_boot_unrealised_r": 0.0,
    }
    buffer = getattr(model, "rollout_buffer", None)
    returns = getattr(buffer, "returns", None) if buffer is not None else None
    values = getattr(buffer, "values", None) if buffer is not None else None
    if returns is None or values is None:
        return empty
    ret_all = np.asarray(returns, dtype=float).reshape(-1)
    val_all = np.asarray(values, dtype=float).reshape(-1)
    count = min(int(ret_all.shape[0]), int(val_all.shape[0]))
    ret = np.array(ret_all[:count], dtype=float, copy=True)
    val = np.array(val_all[:count], dtype=float, copy=True)
    if ret.size == 0:
        return empty
    resid = ret - val
    var_ret = float(np.var(ret))
    out = dict(empty)
    out.update(
        {
            "ret_mean": float(np.mean(ret)),
            "ret_std": float(np.std(ret)),
            "val_mean": float(np.mean(val)),
            "val_std": float(np.std(val)),
            "explained_variance": 0.0 if var_ret <= 1e-12 else 1.0 - float(np.var(resid)) / var_ret,
        }
    )
    rewards = getattr(buffer, "rewards", None)
    if rewards is not None:
        rew = np.asarray(rewards, dtype=float)
        if rew.ndim == 1:
            rew = rew.reshape(-1, 1)
        mc = _monte_carlo(
            rew, getattr(buffer, "episode_starts", None), float(getattr(model, "gamma", 0.0))
        )
        out["mc_mean"] = float(np.mean(mc))
        out["mc_std"] = float(np.std(mc))
    obs = getattr(buffer, "observations", None)
    account = obs.get("account") if isinstance(obs, dict) else None
    if account is not None:
        acc = np.asarray(account, dtype=float)
        if acc.shape[-1] > 3:
            out["corr_val_open_pnl"] = _corr(val, acc[..., 2])
            out["corr_boot_open_pnl"] = _corr(ret, acc[..., 2])
            out["corr_boot_unrealised_r"] = _corr(ret, acc[..., 3])
    return out


def policy_std(model: Any) -> float | None:
    """Return the mean Gaussian standard deviation of the policy, or ``None`` when it has no ``log_std``.

    Args:
        model: Stable-Baselines3 model whose ``policy.log_std`` is read.

    Returns:
        Mean of ``exp(log_std)`` across action dimensions, or ``None`` for policies without ``log_std``.
    """
    log_std = getattr(getattr(model, "policy", None), "log_std", None)
    if log_std is None:
        return None
    return float(np.exp(log_std.detach().cpu().numpy()).mean())


def account_weights(model: Any) -> list[float]:
    """Return the linear account-value weights of the policy as a list of floats.

    Args:
        model: Stable-Baselines3 model whose ``policy.account_value_weight`` is read.

    Returns:
        The flattened weight values, or an empty list when the policy has no such weight.
    """
    weight = getattr(getattr(model, "policy", None), "account_value_weight", None)
    if weight is None:
        return []
    return [float(value) for value in weight.detach().cpu().reshape(-1).tolist()]


def builtin_checks(thresholds: Mapping[str, Any] | None = None) -> list[Check]:
    """Build the built-in health checks in their evaluation order.

    Args:
        thresholds: Overrides for the check thresholds, keyed as read by each check. Missing keys use
            the built-in defaults.

    Returns:
        Checks for explained variance, policy std band, reward dominance, shaping, open-PnL correlation,
        and wiring. Each check maps recent records to a failure reason, or to an empty string when it passes.
    """
    cfg = dict(thresholds or {})
    ev_floor = float(cfg.get("ev_floor", 0.2))
    ev_windows = int(cfg.get("ev_windows", 5))
    std_min = float(cfg.get("std_min", 0.497))
    std_max = float(cfg.get("std_max", 1.0))
    part_vs_pnl = float(cfg.get("part_vs_pnl", 10.0))
    corr_floor = float(cfg.get("corr_floor", 0.3))
    corr_windows = int(cfg.get("corr_windows", 3))

    def explained_variance(records: Sequence[Mapping[str, Any]]) -> str:
        """Flag explained variance that stays at or below the floor for the whole recent window.

        Args:
            records: Recent update records, oldest first. The first record is treated as warm-up and ignored.

        Returns:
            ``"explained variance"`` when the window is full and every value is at or below the floor, else ``""``.
        """
        body = list(records)[1:]
        if len(body) < ev_windows:
            return ""
        window = body[-ev_windows:]
        if all(float(row.get("explained_variance", 0.0)) <= ev_floor for row in window):
            return "explained variance"
        return ""

    def std_band(records: Sequence[Mapping[str, Any]]) -> str:
        """Flag a missing, non-finite, or out-of-band policy standard deviation in the latest record.

        Args:
            records: Recent update records, oldest first; only the last record is read.

        Returns:
            ``"policy std"`` when the latest ``std`` is non-finite or outside the configured band,
            ``""`` when it is inside the band or absent.
        """
        std = records[-1].get("std") if records else None
        if std is None:
            return ""
        value = float(std)
        if not math.isfinite(value) or value < std_min or value > std_max:
            return "policy std"
        return ""

    def reward_dominates(records: Sequence[Mapping[str, Any]]) -> str:
        """Flag a non-PnL reward part that is much larger than the PnL part in the latest record.

        Args:
            records: Recent update records, oldest first; only the last record is read.

        Returns:
            ``"reward part <name>"`` for the first offending part, or ``""`` when none dominates.
        """
        parts = dict(records[-1].get("reward_per_1k", {})) if records else {}
        pnl = abs(float(parts.get("pnl", 0.0)))
        for key, value in parts.items():
            if key == "pnl":
                continue
            magnitude = abs(float(value))
            if magnitude > 1e-6 and magnitude > part_vs_pnl * max(pnl, 1e-12):
                return f"reward part {key}"
        return ""

    def shaping(records: Sequence[Mapping[str, Any]]) -> str:
        """Flag shaping rewards that were active while holding or repeated in a soft band.

        Args:
            records: Recent update records, oldest first; only the last record is read.

        Returns:
            ``"shaping on hold"`` or ``"soft band repeat"`` when either condition holds, else ``""``.
        """
        row = records[-1] if records else {}
        if int(row.get("shape_on_hold", 0)) > 0:
            return "shaping on hold"
        if int(row.get("soft_daily_repeat", 0)) > 0 or int(row.get("soft_year_repeat", 0)) > 0:
            return "soft band repeat"
        return ""

    def open_pnl(records: Sequence[Mapping[str, Any]]) -> str:
        """Flag a window where value is weakly correlated with open PnL while the bootstrap correlation is strong.

        Args:
            records: Recent update records, oldest first. The first record is treated as warm-up and ignored.

        Returns:
            ``"value ignores open pnl"`` when the full window meets both conditions, else ``""``.
        """
        body = list(records)[1:]
        if len(body) < corr_windows:
            return ""
        window = body[-corr_windows:]
        weak_value = all(float(row.get("corr_val_open_pnl", 0.0)) < corr_floor for row in window)
        strong_return = all(
            float(row.get("corr_boot_open_pnl", 0.0)) > corr_floor for row in window
        )
        if weak_value and strong_return:
            return "value ignores open pnl"
        return ""

    def wiring(records: Sequence[Mapping[str, Any]]) -> str:
        """Flag a mismatch between the policy's breach penalty and the evaluation breach penalty, or a non-zero PnL DSR weight.

        Args:
            records: Recent update records, oldest first; only the last record is read.

        Returns:
            The first failure reason, or ``""`` when the record has no wiring fields or passes.
        """
        row = records[-1] if records else {}
        if "breach_penalty" not in row and "pnl_dsr_weight" not in row:
            return ""
        if (
            abs(
                float(row.get("breach_penalty", 0.0)) - float(row.get("eval_breach_penalty", -10.0))
            )
            > 1e-9
        ):
            return "train/eval breach penalty mismatch"
        if float(row.get("pnl_dsr_weight", 0.0)) != 0.0:
            return "pnl dsr weight"
        return ""

    return [explained_variance, std_band, reward_dominates, shaping, open_pnl, wiring]


class FlightRecorder:
    """Append update lines and incidents under a run directory."""

    def __init__(
        self,
        directory: Path | str,
        *,
        ring_size: int = 5,
        checks: Sequence[Check] | None = None,
        thresholds: Mapping[str, Any] | None = None,
        extra_checks: Sequence[Check] | None = None,
    ) -> None:
        """Create the recorder, its output directory, and its ring buffer of recent updates.

        Args:
            directory: Output directory; created if absent. Incidents are appended to ``incident.jsonl`` inside it.
            ring_size: Number of recent update snapshots kept for incident history; at least 1.
            checks: Checks to run on each update, or ``None`` for the built-in set.
            thresholds: Overrides for the built-in check thresholds.
            extra_checks: Additional checks appended after the built-in or supplied checks.
        """
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ring: deque[dict[str, Any]] = deque(maxlen=max(1, int(ring_size)))
        self.checks: list[Check] = (
            list(checks) if checks is not None else builtin_checks(thresholds)
        )
        if extra_checks:
            self.checks.extend(extra_checks)
        self._last_tb = ""
        self.trace_path = self.directory / "debug.jsonl"
        self.incident_path = self.directory / "debug_incidents.jsonl"
        self.wiring_path = self.directory / "debug_wiring.json"

    def write_wiring(self, payload: Mapping[str, Any]) -> None:
        """Write the stable architecture and environment wiring metadata for the run.

        Args:
            payload: Wiring metadata to write.
        """
        snap = jsonable(dict(payload))
        self.wiring_path.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
        reason = ""
        for check in self.checks:
            reason = check([snap])
            if reason:
                break
        if reason:
            self._write_incident(reason, snap, "")

    def record(self, snapshot: Mapping[str, Any]) -> None:
        """Append one update to the flight recorder, and write an incident when the snapshot is unhealthy.

        Args:
            snapshot: Update snapshot to record.
        """
        reason = nonfinite_reason(snapshot)
        snap = jsonable(dict(snapshot))
        _append_jsonl(self.trace_path, snap)
        if not reason:
            window = list(self.ring) + [snap]
            for check in self.checks:
                reason = check(window)
                if reason:
                    break
        if reason:
            self._write_incident(reason, snap, "")
        self.ring.append(snap)

    def capture(self, reason: str, snapshot: Mapping[str, Any] | None = None) -> None:
        """Write an incident line for the exception being handled.

        An exception already captured by this recorder is skipped. A traceback identical to the
        previous one is also skipped.

        Args:
            reason: Short label stored in the incident record.
            snapshot: Optional snapshot stored with the incident; converted to JSON-safe values.
        """
        current = sys.exc_info()[1]
        if current is not None and getattr(current, "_debug_captured", False):
            return
        if current is not None:
            with contextlib.suppress(Exception):
                current._debug_captured = True  # type: ignore[attr-defined]
        text = traceback.format_exc()
        if text and text != "NoneType: None\n" and text == self._last_tb:
            return
        if text and text != "NoneType: None\n":
            self._last_tb = text
        snap = jsonable(dict(snapshot or {}))
        self._write_incident(reason, snap, "" if text == "NoneType: None\n" else text)

    def _write_incident(self, reason: str, snapshot: Mapping[str, Any], tb: str) -> None:
        """Append one incident record with its traceback and the recent update history.

        Args:
            reason: Short label stored in the incident record.
            snapshot: Snapshot stored with the incident; converted to JSON-safe values.
            tb: Formatted traceback text, or an empty string when there is none.
        """
        _append_jsonl(
            self.incident_path,
            {
                "reason": reason,
                "traceback": tb,
                "snapshot": jsonable(dict(snapshot)),
                "history": [dict(row) for row in self.ring],
            },
        )


def nonfinite_reason(snapshot: Mapping[str, Any]) -> str:
    """Name the first non-finite number in the snapshot, or return an empty string when all are finite.

    Args:
        snapshot: Update snapshot to check.

    Returns:
        The reason text naming the first non-finite key, or ``""``.
    """
    for key, value in _walk(snapshot):
        if isinstance(value, float) and not math.isfinite(value):
            return f"non-finite {key}"
    return ""


def install_flight_recorder(
    model: Any,
    directory: Path | str,
    *,
    thresholds: Mapping[str, Any] | None = None,
    extra_checks: Sequence[Check] | None = None,
    extra_collectors: Sequence[Collector] | None = None,
) -> FlightRecorder:
    """Attach a flight recorder to a model by wrapping its ``train`` and ``learn`` methods.

    Enables the environment debug counters when the vectorized environment supports them and
    writes the wiring diagnostics once.

    Args:
        model: Stable-Baselines3 model to instrument; its ``train`` and ``learn`` are replaced.
        directory: Output directory for the recorder.
        thresholds: Overrides for the built-in check thresholds; ``ring_size`` sets the history length.
        extra_checks: Additional health checks run on every update.
        extra_collectors: Callables ``(model, snapshot)`` returning mappings merged into each update snapshot.

    Returns:
        The installed ``FlightRecorder``.

    Raises:
        DebugStepError: Not raised directly by this function. A ``DebugStepError`` from the wrapped
            ``train`` or ``learn`` is recorded as an incident and re-raised as its ``original``
            exception when one is attached, otherwise as the ``DebugStepError`` itself.
        Exception: Any other exception from the wrapped ``train`` or ``learn`` is recorded as a
            ``train exception`` or ``learn exception`` incident and re-raised unchanged.
    """
    cfg = dict(thresholds or {})
    recorder = FlightRecorder(
        directory,
        ring_size=int(cfg.get("ring_size", 5)),
        thresholds=cfg,
        extra_checks=extra_checks,
    )
    collectors = list(extra_collectors or [])
    vec = model.get_env()
    if hasattr(vec, "env_method"):
        try:
            vec.env_method("enable_debug_trace")
            wiring_rows = vec.env_method("debug_wiring")
        except (AttributeError, TypeError):
            wiring_rows = []
        if wiring_rows:
            recorder.write_wiring(wiring_rows[0])

    train = model.train

    def _train(*args: Any, **kwargs: Any) -> Any:
        """Run the wrapped ``train`` call, then record its snapshot or capture its failure.

        Args:
            *args: Positional arguments forwarded to the original ``train``.
            **kwargs: Keyword arguments forwarded to the original ``train``.

        Returns:
            The value returned by the original ``train``.

        Raises:
            DebugStepError: Re-raised as its ``original`` exception when one is attached; otherwise the
                ``DebugStepError`` itself. Any other exception is recorded as a ``train exception`` incident
                and re-raised unchanged.
        """
        rollout = collect_rollout(model)
        try:
            result = train(*args, **kwargs)
        except DebugStepError as exc:
            recorder.capture(exc.reason, exc.snapshot)
            if exc.original is not None:
                raise exc.original from None
            raise
        except Exception:
            recorder.capture("train exception", rollout)
            raise
        snapshot = dict(rollout)
        snapshot["std"] = policy_std(model)
        snapshot["account_value_weight"] = account_weights(model)
        snapshot.update(_flush_env_stats(model))
        for collector in collectors:
            snapshot.update(dict(collector(model, snapshot)))
        recorder.record(snapshot)
        return result

    model.train = _train
    learn = model.learn

    def _learn(*args: Any, **kwargs: Any) -> Any:
        """Run the wrapped ``learn`` call and record any failure as an incident.

        Args:
            *args: Positional arguments forwarded to the original ``learn``.
            **kwargs: Keyword arguments forwarded to the original ``learn``.

        Returns:
            The value returned by the original ``learn``.

        Raises:
            DebugStepError: Re-raised as its ``original`` exception when one is attached; otherwise the
                ``DebugStepError`` itself. Any other exception is recorded as a ``learn exception`` incident
                and re-raised unchanged.
        """
        try:
            return learn(*args, **kwargs)
        except DebugStepError as exc:
            recorder.capture(exc.reason, exc.snapshot)
            if exc.original is not None:
                raise exc.original from None
            raise
        except Exception:
            recorder.capture("learn exception", {})
            raise

    model.learn = _learn
    return recorder


def _flush_env_stats(model: Any) -> dict[str, Any]:
    """Collect and merge the debug windows from the vectorized environments.

    Args:
        model: Model whose ``get_env()`` result may expose ``env_method``.

    Returns:
        The merged summary from ``merge_env_stats``; an empty summary when the environment has no
        debug support or the call fails with ``AttributeError`` or ``TypeError``.
    """
    vec = model.get_env()
    if not hasattr(vec, "env_method"):
        return merge_env_stats(())
    try:
        rows = vec.env_method("debug_flush")
    except (AttributeError, TypeError):
        return merge_env_stats(())
    return merge_env_stats(rows)


def _monte_carlo(
    rewards: np.ndarray[Any, np.dtype[np.floating[Any]]],
    starts: Any,
    gamma: float,
) -> np.ndarray[Any, np.dtype[np.floating[Any]]]:
    """Compute the discounted return-to-go for each step, restarting at episode boundaries.

    Args:
        rewards: Reward array shaped ``(steps, lanes)``.
        starts: Episode-start flags shaped like ``rewards``, or one per step. A flag at step ``t+1``
            cuts the return at step ``t``. ``None`` means no cuts.
        gamma: Discount factor applied to the continuation.

    Returns:
        Array shaped like ``rewards`` holding the discounted return from each step.
    """
    start_arr = np.asarray(starts, dtype=float) if starts is not None else np.zeros_like(rewards)
    if start_arr.ndim == 1:
        start_arr = start_arr.reshape(-1, 1)
    running = np.zeros(rewards.shape[1], dtype=float)
    out = np.zeros_like(rewards)
    for t in range(rewards.shape[0] - 1, -1, -1):
        cont = 1.0 - start_arr[t + 1] if t + 1 < rewards.shape[0] else 0.0
        running = rewards[t] + gamma * running * cont
        out[t] = running
    return out


def _corr(
    left: np.ndarray[Any, np.dtype[np.floating[Any]]],
    right: np.ndarray[Any, np.dtype[np.floating[Any]]],
) -> float:
    """Return the Pearson correlation of two arrays, truncated to their common length.

    Args:
        left: First series; flattened to one dimension.
        right: Second series; flattened to one dimension.

    Returns:
        The correlation, or ``0.0`` when fewer than two values exist or either series has
        (near-)zero variance.
    """
    x_all = np.asarray(left, dtype=float).reshape(-1)
    y_all = np.asarray(right, dtype=float).reshape(-1)
    n = min(int(x_all.shape[0]), int(y_all.shape[0]))
    if n < 2:
        return 0.0
    x = np.array(x_all[:n], dtype=float, copy=True)
    y = np.array(y_all[:n], dtype=float, copy=True)
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    """Append one JSON object as a line to ``path`` and flush.

    Args:
        path: JSONL file to append to.
        payload: Mapping written as one JSON line after conversion to JSON-safe values.
    """
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(jsonable(dict(payload))) + "\n")
        handle.flush()


def _walk(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Yield every leaf value of a nested mapping or sequence with its dotted or indexed path.

    Args:
        value: Mapping, list, tuple, or scalar to walk.
        prefix: Path prefix for the leaves.

    Returns:
        ``(path, value)`` pairs in traversal order. A scalar root is reported as ``"value"`` when no prefix is given.
    """
    found: list[tuple[str, Any]] = []
    if isinstance(value, dict):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            found.extend(_walk(item, name))
        return found
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(_walk(item, f"{prefix}[{index}]"))
        return found
    found.append((prefix or "value", value))
    return found
