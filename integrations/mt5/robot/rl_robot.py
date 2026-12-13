"""RL-driven single-symbol trading robot for paper and live execution.

Mirrors the MT5 robot contract established by ``CrossOverRobot`` and
``MultiSymbolRobot``: the robot owns a duck-typed ``TradingStrategy``
(obtained from :meth:`RLStrategyAdapter.as_strategy`), a ``Trader`` and an
optional ``RiskManager``, and exposes a single ``trade()`` method that:

1. asks the strategy for a signal ``(symbol, Signal)``,
2. sizes the position via ``RiskManager`` (refusing the entry when sizing fails),
3. checks risk limits, and
4. opens/closes positions through the ``Trader`` — or only logs the intended
   order when ``paper_trading=True`` (dry run, the default).

Signal semantics match ``RLStrategyAdapter.as_strategy``: ``BUY`` closes any
open shorts and opens a long if none is open, ``SELL`` closes any open longs
and opens a short if none is open, ``HOLD``/``NONE`` leaves current exposure alone.
"""

from __future__ import annotations

import MetaTrader5 as mt5
from loguru import logger

from integrations.mt5.adapters import Trader, TradingData
from integrations.mt5.domain.risk_manager import RiskManager
from live.runtime.contracts import LiveSignal
from live.runtime.strategy import RLStrategyAdapter


class RLRobot:
    """Trade a single symbol from a trained RL policy.

    Args:
        adapter: Built ``RLStrategyAdapter`` wrapping the trained PPO/SAC model.
        data_source: Primary-symbol M1 data source.
        trader: ``Trader`` implementation used to place/close orders.
        risk_manager: Optional ``RiskManager`` for position sizing and limits.
            When omitted, a ``RiskManager()`` with its module defaults is created
            (1% per symbol, 2% total, no USD cap, zero modeled costs). Those defaults
            do not read ``live_risk_overrides`` from ``config/base/default.yaml``.
            Pass a manager built from that configuration to keep live limits aligned.
        secondary_data_source: Optional secondary-symbol data source for SMT
            features — required when the deployed model was trained with
            SMT enabled so the configured feature builder receives that
            symbol. This does not establish train/live normalization parity.
        stop_loss_pips: Stop-loss distance used by ``RiskManager`` sizing.
        magic_number: MT5 magic number tagging orders opened by this robot.
        paper_trading: When True (the safe default), every signal and intended
            order is logged but no orders are placed with the broker. In live
            mode, startup requires a risk manager that enforces the training
            daily and maximum account-loss limits.
    """

    def __init__(
        self,
        adapter: RLStrategyAdapter,
        data_source: TradingData,
        trader: Trader,
        risk_manager: RiskManager | None = None,
        secondary_data_source: TradingData | None = None,
        stop_loss_pips: float = 50.0,
        magic_number: int = 20240102,
        paper_trading: bool = True,
    ) -> None:
        """Build the strategy from the adapter and validate the trading mode.

        Args:
            adapter: Adapter that wraps the trained policy and produces the strategy.
            data_source: Primary-symbol data source.
            trader: Trader used to read and change positions.
            risk_manager: Risk manager for sizing and limits. ``None`` creates a default one.
            secondary_data_source: Optional secondary-symbol data source for SMT features.
            stop_loss_pips: Stop-loss distance in pips for sizing and stop prices.
            magic_number: Magic number that tags and filters this robot's orders.
            paper_trading: When True, orders are only logged. When False, the risk
                manager must report training-equivalent account-loss guardrails.

        Raises:
            ValueError: If ``paper_trading`` is False and the risk manager does not
                report training-equivalent account-loss guardrails.
        """
        self.adapter = adapter
        self.data_source = data_source
        self.strategy = adapter.as_strategy(data_source, secondary_data_source)
        self.trader = trader
        self.risk_manager = risk_manager if risk_manager is not None else RiskManager()
        if not paper_trading and not bool(
            getattr(self.risk_manager, "supports_training_account_loss_guardrails", False)
        ):
            raise ValueError(
                "real-order mode requires a risk manager with training-equivalent daily and "
                "maximum account-loss guardrails"
            )
        self.secondary_data_source = secondary_data_source
        self.stop_loss_pips = stop_loss_pips
        self.magic_number = magic_number
        self.paper_trading = paper_trading
        self.name = "RL Robot"
        logger.info(
            "Starting %s (paper_trading=%s, symbol=%s, secondary=%s)",
            self.name,
            paper_trading,
            data_source.get_symbol(),
            secondary_data_source.get_symbol() if secondary_data_source is not None else None,
        )

    def calculate_position_size(self, symbol: str) -> float:
        """Return the risk-sized volume, or zero when sizing cannot be validated.

        Args:
            symbol: Broker symbol to size.

        Returns:
            Volume in lots, or ``0.0`` when the risk manager fails or returns a
            non-positive size. Exceptions are logged, not raised.
        """
        try:
            size = self.risk_manager.calculate_position_size(symbol, self.stop_loss_pips)
            return float(size) if size > 0.0 else 0.0
        except Exception as exc:  # noqa: BLE001  (live loop must not crash)
            logger.error(f"Error calculating position size for {symbol}: {exc}")
            return 0.0

    def check_risk_before_trade(self, symbol: str, position_size: float) -> tuple[bool, str]:
        """Check whether ``position_size`` is within the risk manager's limits.

        Args:
            symbol: Broker symbol being checked.
            position_size: Proposed volume in lots.

        Returns:
            Tuple of (is_allowed, reason_message) from ``RiskManager.check_risk_limits``.
        """
        return self.risk_manager.check_risk_limits(symbol, position_size, self.stop_loss_pips)

    def _open(self, symbol: str, position_type: int) -> None:
        """Open a BUY or SELL position after sizing, stop, and risk checks, or log it in paper mode.

        Each refusal returns without an order and is logged: live entry without
        guardrails, non-positive sizing, stop-price failure, and a failed risk
        check. The stop-price failure fails closed.

        Args:
            symbol: Broker symbol to trade.
            position_type: ``mt5.ORDER_TYPE_BUY`` or ``mt5.ORDER_TYPE_SELL``.
        """
        if not self.paper_trading and not bool(
            getattr(self.risk_manager, "supports_training_account_loss_guardrails", False)
        ):
            logger.error(
                "Refusing live entry for {}: risk manager does not enforce training daily and "
                "maximum account-loss guardrails",
                symbol,
            )
            return

        position_size = self.calculate_position_size(symbol)
        if position_size <= 0.0:
            logger.warning(
                "Refusing to open {}: risk sizing did not produce a valid volume", symbol
            )
            return
        try:
            stop_price = self.risk_manager.calculate_stop_loss_price(
                symbol, position_type, self.stop_loss_pips
            )
        except Exception as exc:  # noqa: BLE001  (live loop must fail closed)
            logger.error(f"Refusing to open {symbol}: cannot calculate broker stop loss: {exc}")
            return
        is_allowed, reason = self.check_risk_before_trade(symbol, position_size)
        if not is_allowed:
            logger.warning(f"Trade not allowed for {symbol}: {reason}")
            return
        direction = "BUY" if position_type == mt5.ORDER_TYPE_BUY else "SELL"
        if self.paper_trading:
            logger.info(
                f"[PAPER] would open {direction} {symbol} vol={position_size:.2f} "
                f"SL={stop_price} (risk: {reason})"
            )
            return
        result = self.trader.open_position(
            symbol,
            position_size,
            position_type,
            f"{self.name} buy position"
            if position_type == mt5.ORDER_TYPE_BUY
            else f"{self.name} sell position",
            self.magic_number,
            sl=stop_price,
            tp=None,
        )
        if result is None:
            return  # AutoTrading disabled or error
        if getattr(result, "retcode", None) == mt5.TRADE_RETCODE_DONE:
            logger.info(
                f"{direction} position opened for {symbol}: "
                f"Order #{result.order}, Volume: {result.volume}, Price: {result.price}"
            )
        elif getattr(result, "retcode", None) == mt5.TRADE_RETCODE_DONE_PARTIAL:
            logger.warning(
                f"{direction} position partially filled for {symbol}: "
                f"Order #{result.order}, Volume: {result.volume}, Price: {result.price}"
            )
        else:
            logger.error(f"Failed to open {direction} position for {symbol}: {result.retcode}")

    def _close(self, symbol: str, position_type: int) -> None:
        """Close this robot's positions of one direction for one symbol, or log them in paper mode.

        Args:
            symbol: Broker symbol whose positions are closed.
            position_type: ``mt5.ORDER_TYPE_BUY`` closes longs, and
                ``mt5.ORDER_TYPE_SELL`` closes shorts.
        """
        if self.paper_trading:
            logger.info(
                f"[PAPER] would close all "
                f"{'BUY' if position_type == mt5.ORDER_TYPE_BUY else 'SELL'} "
                f"positions for {symbol}"
            )
            return
        self.trader.close_positions(
            self.name, symbol, position_type, magic_number=self.magic_number
        )

    def trade(self) -> None:
        """Run one trading cycle: read the signal and close or open positions to match it.

        A failure to obtain the signal is logged and ends the cycle without
        trading. In live mode, a BUY or SELL refuses the new entry when the
        opposite side is still open after the close request.
        """
        logger.info("Searching for trading signal")
        try:
            symbol, signal = self.strategy.signal()
        except Exception as exc:  # noqa: BLE001  (live loop must not crash)
            logger.exception(f"Error getting signal: {exc}")
            return

        if signal == LiveSignal.BUY:
            total_sell, _ = self.trader.get_opened_positions(
                symbol, mt5.ORDER_TYPE_SELL, magic_number=self.magic_number
            )
            if total_sell > 0:
                logger.info(f"Closing existing sell positions for {symbol}")
                self._close(symbol, mt5.ORDER_TYPE_SELL)
                if not self.paper_trading:
                    total_sell, _ = self.trader.get_opened_positions(
                        symbol, mt5.ORDER_TYPE_SELL, magic_number=self.magic_number
                    )
                    if total_sell > 0:
                        logger.warning(
                            f"Refusing to open {symbol}: opposite sell positions remain open"
                        )
                        return
            total_buy, _ = self.trader.get_opened_positions(
                symbol, mt5.ORDER_TYPE_BUY, magic_number=self.magic_number
            )
            if total_buy == 0:
                logger.info(f"Buy signal detected for {symbol}")
                self._open(symbol, mt5.ORDER_TYPE_BUY)
            else:
                logger.info(f"Buy position already exists for {symbol}")

        elif signal == LiveSignal.SELL:
            total_buy, _ = self.trader.get_opened_positions(
                symbol, mt5.ORDER_TYPE_BUY, magic_number=self.magic_number
            )
            if total_buy > 0:
                logger.info(f"Closing existing buy positions for {symbol}")
                self._close(symbol, mt5.ORDER_TYPE_BUY)
                if not self.paper_trading:
                    total_buy, _ = self.trader.get_opened_positions(
                        symbol, mt5.ORDER_TYPE_BUY, magic_number=self.magic_number
                    )
                    if total_buy > 0:
                        logger.warning(
                            f"Refusing to open {symbol}: opposite buy positions remain open"
                        )
                        return
            total_sell, _ = self.trader.get_opened_positions(
                symbol, mt5.ORDER_TYPE_SELL, magic_number=self.magic_number
            )
            if total_sell == 0:
                logger.info(f"Sell signal detected for {symbol}")
                self._open(symbol, mt5.ORDER_TYPE_SELL)
            else:
                logger.info(f"Sell position already exists for {symbol}")

        elif signal == LiveSignal.NONE:
            logger.info("No trading signal found.")

        logger.info("Waiting for the next trading signal")
        logger.info("\n")
