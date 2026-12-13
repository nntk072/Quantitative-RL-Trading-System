from __future__ import annotations

from integrations.mt5.adapters import TradingData, TradingStrategy
from integrations.mt5.domain.signal import Signal
from integrations.mt5.domain.strategies.cross_over_strategy import CrossOverStrategy
from integrations.mt5.domain.strategies.smc_strategy import SMCStrategy
from integrations.mt5.domain.strategies.trend_breakout_strategy import TrendBreakoutStrategy


class CombinedStrategy(TradingStrategy):
    """Vote over several MetaTrader strategies and emit a single consensus signal.

    Combines the crossover, SMC (Smart Money Concepts), and trend-breakout
    strategies. The vote rules are described on ``signal``.
    """

    def __init__(
        self,
        trading_data: TradingData,
        strategies: list[str] | None = None,
        require_all: bool = False,
    ) -> None:
        """Build the member strategies that share one data source.

        Unknown names in ``strategies`` are ignored without a warning. If no
        known name remains, the instance has no members and ``signal`` returns NONE.

        Args:
            trading_data: Data source shared by every member strategy.
            strategies: Member names chosen from ``"crossover"``, ``"smc"``, and
                ``"trend_breakout"``. ``None`` selects all three.
            require_all: When True, a BUY or SELL needs every responding member to agree.
                When False, the majority rule in ``signal`` applies.
        """
        self.data = trading_data
        self.require_all = require_all

        self.strategies: dict[str, TradingStrategy] = {}

        if strategies is None:
            strategies = ["crossover", "smc", "trend_breakout"]

        if "crossover" in strategies:
            self.strategies["crossover"] = CrossOverStrategy(trading_data)

        if "smc" in strategies:
            self.strategies["smc"] = SMCStrategy(trading_data)

        if "trend_breakout" in strategies:
            self.strategies["trend_breakout"] = TrendBreakoutStrategy(trading_data)

    def signal(self) -> tuple[str, Signal]:
        """Combine the member signals into one consensus signal.

        Every member is evaluated. A member that raises is dropped from the vote
        and is neither counted as NONE nor logged. The vote is then taken over
        the members that responded, so ``require_all`` can produce BUY or SELL
        from fewer than all members. A NONE or HOLD response still counts toward
        ``n`` but adds no BUY or SELL vote.

        With ``require_all``, BUY requires every responding member to return BUY,
        and SELL requires every responding member to return SELL. Otherwise, BUY
        needs at least ``ceil(n / 2)`` BUY votes, and SELL needs the same count
        of SELL votes, where ``n`` is the number of responding members. BUY is
        checked first, so a tie returns BUY. With two responding members, one
        BUY vote is enough.

        Returns:
            Tuple of (symbol, signal). NONE when there are no members or no member responds.
        """
        if len(self.strategies) == 0:
            symbol = self.data.get_symbol()
            return symbol, Signal.NONE

        signals = []
        symbol = self.data.get_symbol()

        for _strategy_name, strategy in self.strategies.items():
            try:
                _, signal = strategy.signal()
                signals.append(signal)
            except Exception:
                # Warning: a raising member leaves the vote instead of counting as NONE, so
                # the remaining members decide alone and one failure can flip the outcome.
                continue

        if len(signals) == 0:
            return symbol, Signal.NONE

        buy_count = sum(1 for s in signals if s == Signal.BUY)
        sell_count = sum(1 for s in signals if s == Signal.SELL)

        if self.require_all:
            if buy_count == len(signals):
                return symbol, Signal.BUY
            elif sell_count == len(signals):
                return symbol, Signal.SELL
            else:
                return symbol, Signal.NONE
        else:
            total_strategies = len(signals)
            majority_threshold = (total_strategies + 1) // 2

            if buy_count >= majority_threshold:
                return symbol, Signal.BUY
            elif sell_count >= majority_threshold:
                return symbol, Signal.SELL
            else:
                return symbol, Signal.NONE
