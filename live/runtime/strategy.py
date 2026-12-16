"""Adapt a trained decision provider for the live strategy boundary.

The adapter rebuilds configured features from incoming bars, constructs the
versioned observation, and exposes a signal for integrations that implement
``integrations.mt5.adapters.strategy.TradingStrategy``. Broker connectivity and
order execution remain in the integration layer.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from configuration import load_config, load_config_overlay, merge_config_overlay
from configuration.paths import repository_root
from decisioning.adapters.sb3 import SB3DecisionProvider
from decisioning.contracts import (
    ContinuousAction,
    Decision,
    DecisionInput,
    DecisionProvider,
    DiscreteAction,
    StructuredAction,
)
from decisioning.observations import (
    OBSERVATION_SCHEMA_REPEATED_PAYOUT,
    ObservationSchema,
    account_state_v2,
    build_observation_schema,
    normalized_account_vector,
    pad_observation_window,
    requires_normalized_account_observation,
    validate_observation_schema,
)
from features import attach_reachable_r, select_obs_columns
from live.runtime.contracts import LiveSignal, MarketDataSource
from trading.policy import resolve_trading_policy

DEFAULT_CONFIG = repository_root(__file__) / "config" / "base" / "default.yaml"


def build_live_observation_schema(cfg: Any) -> ObservationSchema:
    """Resolve the live observation schema using the training policy rules.

    Args:
        cfg: Run configuration used by this operation.

    Returns:
        Observation schema resolved with the training policy rules.

    Raises:
        ValueError: If the config enables ``env.entry_budget_observation``, which live trading
            cannot yet provide.
    """
    env_cfg = getattr(cfg, "env", None)
    if getattr(env_cfg, "entry_budget_observation", False):
        raise ValueError("live trading cannot yet provide env.entry_budget_observation inputs")
    version = (
        OBSERVATION_SCHEMA_REPEATED_PAYOUT
        if resolve_trading_policy(cfg).repeated_payout
        else str(getattr(env_cfg, "observation_schema_version", "account-state-v1"))
    )
    return build_observation_schema(
        version,
        entry_state_visibility=bool(
            getattr(env_cfg, "entry_state_machine", False)
            and getattr(env_cfg, "entry_state_observation", True)
        ),
    )


class RLStrategyAdapter:
    """Wraps a trained SB3 model as a live-trading strategy.

    Not a ``TradingStrategy`` subclass itself — use :meth:`as_strategy`
    to obtain the duck-typed ``signal()`` callable the MT5 robot loop
    expects, or call :meth:`predict_signal` directly.

    Construction requires a run's train-fitted feature normalization artifact.
    Runtime rolling normalization is available only through an explicit
    diagnostics-only opt-in.
    """

    def __init__(
        self,
        model: Any | None = None,
        config_path: str | Path = DEFAULT_CONFIG,
        features_config_path: str | Path | None = None,
        obs_window: int = 60,
        allow_legacy_observation_schema: bool = False,
        *,
        provider: DecisionProvider | None = None,
        normalization_state_path: str | Path | None = None,
        allow_runtime_normalization_fallback: bool = False,
    ) -> None:
        """Initialize RLStrategyAdapter and its owned state.

        Args:
            model: Model used for this operation.
            config_path: Path to the configuration file.
            features_config_path: Path of the features configuration file.
            obs_window: Numeric value used for the obs window.
            allow_legacy_observation_schema: Whether to enable or require the allow legacy observation schema.
            provider: Decision provider that maps observations to actions.
            normalization_state_path: Run artifact containing the train-fitted feature statistics.
            allow_runtime_normalization_fallback: Explicit diagnostic-only opt-in for callers
                without a run's train-fitted normalization artifact.

        Raises:
            ValueError: If both or neither of ``model`` and ``provider`` are given, the provider
                input schema differs from the live observation schema, the normalization state is
                required but absent, or the run artifact's normalization state is unsupported.
            FileNotFoundError: If the feature normalization state file does not exist.
        """
        if (model is None) == (provider is None):
            raise ValueError("provide exactly one of model or provider")
        cfg = load_config(config_path=config_path)
        if features_config_path is not None:
            cfg = merge_config_overlay(cfg, load_config_overlay(features_config_path))
        self.cfg = cfg
        env_cfg = getattr(self.cfg, "env", None)
        self.obs_window = int(getattr(env_cfg, "obs_window", obs_window))
        account_cfg = getattr(self.cfg, "account", None)
        self._initial_balance = float(getattr(account_cfg, "initial_balance", 100_000.0))
        self._observation_schema = build_live_observation_schema(self.cfg)
        if provider is not None:
            if provider.metadata.input_schema_version != self._observation_schema.version:
                raise ValueError(
                    "decision provider input schema differs from the live observation schema"
                )
            self.provider = provider
        else:
            validate_observation_schema(
                getattr(model, "_observation_schema", None),
                self._observation_schema,
                allow_legacy_v1=allow_legacy_observation_schema,
            )
            self.provider = SB3DecisionProvider(
                model,
                input_schema_version=self._observation_schema.version,
            )
        self._features: pd.DataFrame | None = None
        self.last_decision: Decision | None = None
        self._bars: pd.DataFrame | None = None
        self._last_close = 1.0
        self._feature_lock = threading.Lock()
        self._secondary_bars: pd.DataFrame | None = None
        self._normalization_state: dict[str, Any] | None = None
        if normalization_state_path is None and not allow_runtime_normalization_fallback:
            raise ValueError(
                "train-fitted feature normalization state is required; set "
                "allow_runtime_normalization_fallback=True only for diagnostics"
            )
        if normalization_state_path is not None:
            state_path = Path(normalization_state_path).expanduser()
            if not state_path.is_file():
                raise FileNotFoundError(f"feature normalization state not found: {state_path}")
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if not isinstance(state, dict) or state.get("schema") != "feature-normalization-v1":
                raise ValueError("run artifact has an unsupported feature normalization state")
            self._normalization_state = state

    def _rebuild_features(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Rebuild features from the bars currently available to live inference.

        Live inference applies the two-stage fit captured from the training
        feature matrix. The rolling fallback is available only when the
        constructor's explicit diagnostic opt-in is set.

        Args:
            bars: Market bars to process.

        Returns:
            Feature frame rebuilt from the bar data.
        """
        from features import build_features  # local: heavy import

        secondary: pd.DataFrame | None = None
        training = getattr(self.cfg, "training", None)
        use_secondary = not bool(getattr(training, "use_m1_only", False)) and not bool(
            getattr(training, "primary_only", False)
        )
        if use_secondary:
            # Live bridge consumes the primary symbol only; SMT vs the
            # secondary symbol requires wiring a second MT5 data source
            # via :meth:`update_bars(secondary_bars=...)`.
            secondary = self._secondary_bars

        with self._feature_lock:
            self._features = build_features(
                bars,
                secondary=secondary,
                cfg=self.cfg,
                force=True,  # never read a stale cache in live mode
                fitted_normalization_state=self._normalization_state,
            )
        return self._features

    def update_bars(self, bars: pd.DataFrame, secondary_bars: pd.DataFrame | None = None) -> None:
        """Feed the latest M1 bars; rebuilds features (call once per new bar).

        Args:
            bars: Market bars to process.
            secondary_bars: Secondary-symbol bars for SMT comparison, or ``None``.
        """
        self._secondary_bars = secondary_bars
        self._bars = bars
        if "close" in bars.columns and len(bars):
            self._last_close = float(bars["close"].iloc[-1])
        self._rebuild_features(bars)

    def _raw_columns(self) -> tuple[str, ...]:
        """Return the raw column names that the observation builder reads.

        Returns:
            Raw column names that the observation builder reads.
        """
        env_cfg = getattr(self.cfg, "env", None)
        if not bool(getattr(env_cfg, "strategy_actions", False)):
            return ()
        name = str(getattr(getattr(self.cfg, "strategy", None), "name", "baseline"))
        if name == "po3_ifvg":
            from trading.strategies import PO3IFVGStrategy

            return tuple(PO3IFVGStrategy.raw_columns)
        if name == "distribution":
            from trading.strategies import DistributionStrategy

            return tuple(DistributionStrategy.raw_columns)
        return ()

    def build_observation(
        self, account_state: dict[str, Any] | None = None
    ) -> dict[str, np.ndarray[Any, Any]]:
        """Construct the dict observation with the same contract as the env.

        Args:
            account_state: Key-value data used for the account state.

        Returns:
            Observation dictionary matching the environment's observation contract.

        Raises:
            RuntimeError: If ``update_bars()`` has not been called first.
            ValueError: If the normalized account schema needs complete account state that is
                missing.
        """
        if self._features is None:
            raise RuntimeError("update_bars() must be called before build_observation()")

        feats = select_obs_columns(self._features, self._raw_columns())
        if self._bars is not None:
            feats = attach_reachable_r(feats, self._bars, self._features)
        window = feats.iloc[-self.obs_window :]
        seq = np.nan_to_num(np.asarray(window.values, dtype=np.float32), nan=0.0)
        seq, seq_mask = pad_observation_window(seq, self.obs_window)

        st = account_state or {}
        equity = float(st.get("equity", self._initial_balance))
        pos_dir = float(st.get("position_direction", 0.0))
        open_pnl = float(st.get("open_pnl", 0.0))
        dist_to_sl = float(st.get("dist_to_sl", 0.0))
        trailing_dd = float(st.get("trailing_dd", 0.0))
        close = float(st.get("close", self._last_close))
        if requires_normalized_account_observation(self._observation_schema.version):
            required = {
                "planned_risk_usd",
                "trailing_drawdown_limit",
                "daily_loss",
                "daily_loss_limit",
                "loss_from_initial",
                "max_loss_limit",
                "risk_per_trade_limit",
                "entry_price",
                "initial_sl_price",
                "active_sl_price",
                "remaining_size",
                "initial_size",
                "position_age_bars",
                "tp_hit_mask",
                "tp1_price",
                "tp2_price",
                "tp3_price",
                "sl_mode",
                "tp_mode",
                "exit_mode",
            }
            missing = sorted(required.difference(st))
            if self._observation_schema.entry_state_visibility and "entry_state" not in st:
                missing.append("entry_state")
            if missing:
                raise ValueError(
                    "normalized account-schema inference requires complete account state; "
                    f"missing {missing}"
                )
            account = account_state_v2(
                equity=equity,
                initial_balance=self._initial_balance,
                position_direction=pos_dir,
                open_pnl=open_pnl,
                planned_risk_usd=float(st["planned_risk_usd"]),
                trailing_drawdown_pct=trailing_dd,
                trailing_drawdown_limit=float(st["trailing_drawdown_limit"]),
                daily_loss=float(st["daily_loss"]),
                daily_loss_limit=float(st["daily_loss_limit"]),
                loss_from_initial=float(st["loss_from_initial"]),
                max_loss_limit=float(st["max_loss_limit"]),
                risk_per_trade_limit=float(st["risk_per_trade_limit"]),
                current_price=close,
                entry_price=float(st["entry_price"]),
                initial_sl_price=(
                    float(st["initial_sl_price"]) if st["initial_sl_price"] is not None else None
                ),
                active_sl_price=(
                    float(st["active_sl_price"]) if st["active_sl_price"] is not None else None
                ),
                remaining_size=float(st["remaining_size"]),
                initial_size=float(st["initial_size"]),
                position_age_bars=float(st["position_age_bars"]),
                position_age_scale_bars=float(
                    getattr(self.cfg.env, "observation_age_scale_bars", 60.0)
                ),
                tp_hit_mask=int(st["tp_hit_mask"]),
                tp_prices=(
                    float(st["tp1_price"]) if st["tp1_price"] is not None else None,
                    float(st["tp2_price"]) if st["tp2_price"] is not None else None,
                    float(st["tp3_price"]) if st["tp3_price"] is not None else None,
                ),
                sl_mode=str(st["sl_mode"]),
                tp_mode=str(st["tp_mode"]),
                exit_mode=str(st["exit_mode"]),
                entry_state=str(st["entry_state"]) if "entry_state" in st else None,
            )
        else:
            account = normalized_account_vector(
                equity=equity,
                initial_balance=self._initial_balance,
                pos_dir=pos_dir,
                open_pnl=open_pnl,
                dist_to_sl=dist_to_sl,
                trailing_dd=trailing_dd,
                close=close,
            )
        return {"seq": seq, "seq_mask": seq_mask, "account": account}

    def predict_signal(self, account_state: dict[str, Any] | None = None) -> int | float:
        """Run the provider and return its discrete id or scalar direction.

        Args:
            account_state: Key-value data used for the account state.

        Returns:
            Discrete action id, or scalar direction, from the provider.

        Raises:
            ValueError: If the provider's decision is not discrete, scalar, or a direction.
        """
        obs = self.build_observation(account_state)
        self.last_decision = None
        decision = self.provider.predict(
            DecisionInput(
                observation=obs,
                schema_version=self._observation_schema.version,
            ),
            deterministic=True,
        )
        self.last_decision = decision
        action = decision.action
        if isinstance(action, DiscreteAction):
            return action.index
        if isinstance(action, ContinuousAction):
            return action.value
        if isinstance(action, StructuredAction) and "direction" in action.coordinates:
            return float(action.coordinates["direction"])
        raise ValueError("live decisions must be discrete, scalar or include direction")

    def as_strategy(
        self,
        data_source: MarketDataSource,
        secondary_data_source: MarketDataSource | None = None,
    ) -> Any:
        """Return a duck-typed MT5 strategy that wraps this adapter.

        Args:
            data_source: Primary-symbol data source returning M1 bars.
            secondary_data_source: Optional source used for secondary-symbol
                features. Supply it when the policy's configured observations
                include those features.

        Returns:
            Duck-typed MT5 strategy object that wraps this adapter.
        """
        adapter = self

        class _RLStrategy:  # nested: needs closure over adapter
            """Duck-typed TradingStrategy: exposes .data and .signal()."""

            def __init__(self) -> None:
                """Initialize _RLStrategy and its owned state."""
                self.data = data_source

            def signal(self) -> tuple[str, LiveSignal]:
                """Return the current symbol's action, or ``NONE`` on unavailable data.

                Returns:
                    Instrument symbol and its signal: BUY for a positive action, SELL for a negative
                    action, and HOLD otherwise.
                """
                symbol = self.data.get_symbol()
                bars = self.data.get_data()
                if bars is None or len(bars) < adapter.obs_window + 10:
                    return symbol, LiveSignal.NONE
                secondary_bars: pd.DataFrame | None = None
                if secondary_data_source is not None:
                    secondary_bars = secondary_data_source.get_data()
                adapter.update_bars(bars, secondary_bars=secondary_bars)
                try:
                    action = adapter.predict_signal()
                except Exception as exc:
                    logger.exception("Live policy inference failed for {}: {}", symbol, exc)
                    return symbol, LiveSignal.NONE
                decision_action = (
                    adapter.last_decision.action if adapter.last_decision is not None else None
                )
                if isinstance(decision_action, DiscreteAction):
                    name = decision_action.name.strip().upper()
                    if name == "BUY":
                        return symbol, LiveSignal.BUY
                    if name == "SELL":
                        return symbol, LiveSignal.SELL
                    if name in {"HOLD", "CLOSE", "FLAT"}:
                        return symbol, LiveSignal.HOLD
                if action > 0:
                    return symbol, LiveSignal.BUY
                if action < 0:
                    return symbol, LiveSignal.SELL
                return symbol, LiveSignal.HOLD

        return _RLStrategy()


__all__ = ["RLStrategyAdapter"]
