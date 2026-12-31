from typing import Any, cast

import numpy as np
import pandas as pd

from trading.account import AccountState
from trading.risk import RiskDailyPnlBasis

from .market_view import BarView, FeatureRow
from .mixin_base import RuntimeMixinBase
from .timebase import BAR_TIME_TZ


class MarketAccessMixin(RuntimeMixinBase):
    """Read bars and feature rows through a uniform frame/bundle interface."""

    def _bar_time(self, idx: int) -> pd.Timestamp:
        """Return bar ``idx`` as a timezone-aware Timestamp in the broker timezone.

        Frame-mode Helsinki source labels may carry the fixed ``Etc/GMT-3`` chart carrier; those
        wall labels are interpreted with the DST-aware Helsinki zone. Bundle mode stores UTC epoch
        values in a naive ``datetime64[ns]`` array, which is localized to UTC. Already-aware frame
        instants are preserved. Results are cached per bar-time array object (cleared at 4096 entries).

        Args:
            idx: Bar index.

        Returns:
            The bar time in ``BAR_TIME_TZ``.
        """
        # The conversion depends only on the bar index and the immutable bar-time array, and the
        # step path asks for the same bar several times, so results are cached per array object.
        source = self._bar_times
        cache: tuple[Any, dict[int, pd.Timestamp]] | None = getattr(self, "_bar_time_cache", None)
        if cache is None or cache[0] is not source:
            cache = (source, {})
            self._bar_time_cache = cache
        cached = cache[1].get(idx)
        if cached is not None:
            return cached
        value = source[idx]
        ts = pd.Timestamp(value)
        source_is_helsinki_wall = (
            self._bundle_arrays is None
            and self._source_clock_model == "europe_helsinki"
            and (ts.tzinfo is None or str(ts.tz) == "Etc/GMT-3")
        )
        if source_is_helsinki_wall:
            ts = ts.tz_localize(None).tz_localize("Europe/Helsinki")
        elif ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        result = ts.tz_convert(BAR_TIME_TZ)
        if len(cache[1]) >= 4096:
            cache[1].clear()
        cache[1][idx] = result
        return result

    def _create_account(self) -> AccountState:
        """Create a fresh account state from the initial balance and trading policy.

        Returns:
            New ``AccountState`` with the policy mode and daily-PnL basis override.
        """
        return AccountState(
            initial_balance=self.initial_balance,
            policy_mode=self.trading_policy.mode,
            daily_pnl_basis_override=cast(RiskDailyPnlBasis, self.trading_policy.daily_pnl_basis),
        )

    def _sync_bar_arrays(self) -> None:
        """Rebuild OHLC/spread numpy caches from ``self.bars``.

        Call after construction and after any in-place mutation of ``env.bars``
        (tests that poke SL/TP levels via ``env.bars.loc[...] = ...``).
        """
        if self._bundle_arrays is not None:
            bars = self._bundle_arrays
            self._open_arr = bars["bar_ohlc"][:, 0]
            self._high_arr = bars["bar_ohlc"][:, 1]
            self._low_arr = bars["bar_ohlc"][:, 2]
            self._close_arr = bars["bar_ohlc"][:, 3]
            self._spread_arr = bars["bar_spread"]
            tick_values = bars.get("bar_ohlc_ticks")
            if tick_values is not None:
                if tick_values.ndim != 2 or tick_values.shape != (len(bars["bar_ohlc"]), 4):
                    raise ValueError("bundled bar OHLC ticks must have shape (bar_count, 4)")
                if tick_values.dtype.kind not in "iu" or tick_values.dtype.kind == "b":
                    raise ValueError("bundled bar OHLC ticks must contain exact integers")
                if (
                    tick_values.dtype.kind == "u"
                    and tick_values.size
                    and int(tick_values.max()) > np.iinfo(np.int64).max
                ):
                    raise ValueError("bundled bar OHLC tick values must fit in int64")
                tick_values = tick_values.astype(np.int64, copy=False)
            self._bar_ohlc_ticks_arr = tick_values
            return
        assert self.bars is not None
        n = len(self.bars)
        self._open_arr = self.bars["open"].to_numpy(dtype=np.float64, copy=True)
        self._high_arr = self.bars["high"].to_numpy(dtype=np.float64, copy=True)
        self._low_arr = self.bars["low"].to_numpy(dtype=np.float64, copy=True)
        self._close_arr = self.bars["close"].to_numpy(dtype=np.float64, copy=True)
        tick_columns = ("open_ticks", "high_ticks", "low_ticks", "close_ticks")
        present = [name in self.bars.columns for name in tick_columns]
        if any(present) and not all(present):
            raise ValueError("bar OHLC tick metadata must provide all four tick columns")
        if all(present):
            values = self.bars.loc[:, list(tick_columns)].to_numpy(copy=True)
            if values.dtype.kind not in "iu" or values.dtype.kind == "b":
                raise ValueError("bar OHLC tick columns must contain exact integers")
            if (
                values.dtype.kind == "u"
                and values.size
                and int(values.max()) > np.iinfo(np.int64).max
            ):
                raise ValueError("bar OHLC tick values must fit in int64")
            self._bar_ohlc_ticks_arr = values.astype(np.int64, copy=False)
        else:
            self._bar_ohlc_ticks_arr = None
        if "spread" in self.bars.columns:
            self._spread_arr = self.bars["spread"].to_numpy(dtype=np.float64, copy=True)
        else:
            self._spread_arr = np.full(n, np.nan, dtype=np.float64)

    def _bar_at(self, idx: int) -> BarView:
        """Return the OHLC and spread view of bar ``idx`` without pandas.

        Args:
            idx: Bar index.

        Returns:
            ``BarView`` with open, high, low, close and spread.
        """
        tick_values = self._bar_ohlc_ticks_arr
        ticks = None if tick_values is None else tick_values[idx]
        return BarView(
            open=float(self._open_arr[idx]),
            high=float(self._high_arr[idx]),
            low=float(self._low_arr[idx]),
            close=float(self._close_arr[idx]),
            spread=float(self._spread_arr[idx]),
            open_ticks=None if ticks is None else int(ticks[0]),
            high_ticks=None if ticks is None else int(ticks[1]),
            low_ticks=None if ticks is None else int(ticks[2]),
            close_ticks=None if ticks is None else int(ticks[3]),
        )

    def _feature_row_at(self, idx: int) -> FeatureRow:
        """Return the feature-matrix row of bar ``idx`` without building a ``pd.Series``.

        Args:
            idx: Bar index.

        Returns:
            ``FeatureRow`` over the row values, tagged with the bar's feature time in milliseconds.
        """
        return FeatureRow(
            self._features_arr[idx],
            self._features_col_to_idx,
            int(self._feature_time_ms[idx]),
        )

    def _current_session_id(self) -> int:
        """Return the session id of the current bar.

        Returns:
            The id, or ``0`` when session ids are unavailable or ``step_idx`` is out of range.
        """
        if self._session_ids_arr is not None and 0 <= self.step_idx < len(self._session_ids_arr):
            return int(self._session_ids_arr[self.step_idx])
        return 0
