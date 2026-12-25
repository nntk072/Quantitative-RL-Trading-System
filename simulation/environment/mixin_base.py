"""Typing bridge for mixins composed onto the final TradingEnv class."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from trading.account import AccountState
    from trading.execution import Position


def _price_increment_for(env: Any, default: float = 0.0) -> float:
    """Return the active futures tick size when configured, else ``cost_model.point_size``.

    Args:
        env: Environment or test harness exposing ``asset_class`` and ``cost_model``.
        default: Fallback increment when ``cost_model`` is absent.

    Returns:
        Effective price increment in price units.
    """
    if getattr(env, "asset_class", "non_futures") == "futures":
        profile = getattr(env, "futures_execution_profile", None)
        if profile is None:
            broker = getattr(env, "broker", None)
            profile = getattr(broker, "futures_execution_profile", None)
        if profile is not None:
            return float(profile.instrument.tick_size)
    cost_model = getattr(env, "cost_model", None)
    return float(getattr(cost_model, "point_size", default))


class RuntimeMixinBase:
    """Allow statically checked mixins to access sibling-composed attributes."""

    account: AccountState
    position: Position | None

    if TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any:
            """Declare that mixins may read attributes provided by the composed environment.

            Defined only for static type checking; never executed at runtime.

            Args:
                name: Attribute name looked up on the composed environment.

            Returns:
                The attribute value (typed ``Any``).
            """
            ...


__all__ = ["RuntimeMixinBase"]
