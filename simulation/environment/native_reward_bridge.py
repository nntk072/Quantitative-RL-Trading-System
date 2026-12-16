"""Reward and entry-evidence bridges from a live ``TradingEnv`` to the native kernel."""

from __future__ import annotations

from typing import Any

import numpy as np

from simulation.environment import native_facade as facade


def composite_reward_spec(
    env: Any,
    fn: Any,
    band_fields: dict[str, Any],
    refused_cls: type[Exception],
) -> dict[str, Any]:
    """Build the native reward spec for a ``CompositeReward`` instance.

    Args:
        env: Live environment whose reward mode is read.
        fn: ``CompositeReward`` instance.
        band_fields: Guardrail band thresholds from ``_band_fields(env)``.
        refused_cls: Exception class raised when a base reward is unported.

    Returns:
        Native reward spec dictionary.
    """
    base_fn = getattr(fn, "_dsr_fn", None)
    base_type = type(base_fn).__name__
    if base_fn is not None and base_type == "DSRReward":
        base_name = "dsr"
        base_fields: dict[str, Any] = {"eta": float(base_fn.eta), **band_fields}
    elif base_fn is not None and base_type == "PnLReward":
        base_name = "pnl"
        base_fields = {
            "soft_loss_frac": float(getattr(base_fn, "soft_loss_frac", 0.01)),
            "soft_band_weight": float(base_fn.soft_band_weight),
            **band_fields,
        }
    else:
        raise refused_cls(
            facade.SWEEP_REWARD,
            f"composite base reward {base_type!r} is not ported",
        )
    if bool(getattr(env, "use_sweep_reward", False)):
        sweep_fn = fn.sweep_reward
        return {
            "kind": "sweep",
            "base": base_name,
            **base_fields,
            "dsr_weight": float(fn.dsr_weight),
            "sweep_weight": float(fn.sweep_weight),
            "alpha": float(sweep_fn.alpha),
            "beta": float(sweep_fn.beta),
            "hold_bars": int(sweep_fn.hold_bars),
            "decay_grace_min": float(sweep_fn.decay_grace_min),
            "decay_horizon_min": float(sweep_fn.decay_horizon_min),
        }
    return {"kind": base_name, **base_fields}


def attach_reward_and_entry_inputs(native: Any, env: Any) -> None:
    """Attach optional sweep, strategy-reward, and entry-evidence inputs to ``native``.

    Args:
        native: Native ``TradingEnvironment`` instance before ``reset()``.
        env: Live ``TradingEnv`` instance being mirrored.
    """
    if bool(getattr(env, "use_sweep_reward", False)):
        col_idx = env._features_col_to_idx
        features_arr = np.asarray(env._features_arr, dtype=float)
        n_bars = int(env._n_bars)

        def _opt_col(name: str) -> np.ndarray[Any, Any]:
            """Return feature column ``name`` or a NaN-filled array when absent.

            Args:
                name: Feature column name.

            Returns:
                Column array of shape ``(n_bars,)``.
            """
            idx = col_idx.get(name)
            if idx is None:
                return np.full(n_bars, float("nan"), dtype=float)
            return features_arr[:, idx]

        closes = np.asarray(env._close_arr, dtype=float)
        london_high = _opt_col("london_high")
        london_low = _opt_col("london_low")
        asian_high = _opt_col("asian_high")
        asian_low = _opt_col("asian_low")
        ny_start = int(getattr(env, "ny_session_start_idx", 0))
        mps = float(getattr(env, "_minutes_per_step", 1.0))
        native.set_sweep_inputs(
            [
                (
                    float(closes[i]),
                    float(london_high[i]),
                    float(london_low[i]),
                    float(asian_high[i]),
                    float(asian_low[i]),
                    float(max(0, i - ny_start) * mps),
                )
                for i in range(n_bars)
            ]
        )

    if (
        bool(getattr(env, "strategy_actions", False))
        and type(env.reward_fn).__name__ == "CompositeReward"
        and getattr(env.reward_fn, "strategy_reward", None) is not None
    ):
        sr = env.reward_fn.strategy_reward
        weight = float(env.reward_fn.strategy_weight)
        required = tuple(getattr(sr, "required_inputs", ()))
        strategy = getattr(env, "strategy", None)
        strategy_rows: list[tuple[float, float]] = []
        for i in range(int(env._n_bars)):
            feat_row = env._feature_row_at(i)
            pair: list[float] = []
            for pos_dir in (1, -1):
                in_ifvg = (
                    float(feat_row.get("price_in_ifvg_bull", 0.0)) > 0
                    if pos_dir == 1
                    else float(feat_row.get("price_in_ifvg_bear", 0.0)) > 0
                )
                ctx = {
                    "position_changed": True,
                    "direction": pos_dir,
                    "in_ifvg": in_ifvg,
                    "manipulation_active": float(feat_row.get("po3_manipulation_active", 0.0)) > 0,
                    "manipulation_end": float(feat_row.get("po3_manipulation_end", 0.0)) > 0,
                    "distribution_phase": float(feat_row.get("po3_distribution", 0.0)) > 0,
                    "liquidity": (
                        strategy.entry_liquidity(feat_row, pos_dir)
                        if strategy is not None and hasattr(strategy, "entry_liquidity")
                        else True
                    ),
                    "in_gap": (
                        strategy.entry_gap(feat_row, pos_dir)
                        if strategy is not None and hasattr(strategy, "entry_gap")
                        else in_ifvg
                    ),
                    "entry_setup": (
                        strategy.entry_setup(feat_row, pos_dir)
                        if strategy is not None and hasattr(strategy, "entry_setup")
                        else False
                    ),
                    "distribution_after_ifvg": (
                        strategy.distribution_ready(feat_row, pos_dir)
                        if strategy is not None and hasattr(strategy, "distribution_ready")
                        else False
                    ),
                    "sweep_high": float(feat_row.get("sweep_high", 0.0)) > 0,
                    "sweep_low": float(feat_row.get("sweep_low", 0.0)) > 0,
                    "sweep_high_reclaimed": float(feat_row.get("sweep_high_reclaimed", 0.0)) > 0,
                    "sweep_low_reclaimed": float(feat_row.get("sweep_low_reclaimed", 0.0)) > 0,
                    "bos_up": float(feat_row.get("bos_up", 0.0)) > 0,
                    "bos_down": float(feat_row.get("bos_down", 0.0)) > 0,
                }
                filtered = {k: v for k, v in ctx.items() if k in required}
                pair.append(weight * float(sr(**filtered)) if filtered else 0.0)
            strategy_rows.append((pair[0], pair[1]))
        native.set_strategy_reward_inputs(strategy_rows)

    if getattr(env, "entry_state_machine", None) is not None:
        from simulation.entry_evidence import build_entry_evidence

        bars_index = None if env.bars is None else env.bars.index
        evidence_flags = []
        for i in range(int(env._n_bars)):
            ev = build_entry_evidence(
                strategy=env.strategy,
                feature_row=env._feature_row_at(i),
                bar=i,
                candidate=None,
                bars_index=bars_index,
                state_machine_enabled=True,
            )
            evidence_flags.append(
                (
                    bool(ev.evidence_detected),
                    bool(ev.invalidated),
                    bool(ev.arm_condition),
                    bool(ev.retest_confirmed),
                    int(ev.direction),
                )
            )
        native.attach_entry_evidence(evidence_flags)
