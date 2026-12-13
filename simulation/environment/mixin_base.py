"""Typing bridge for mixins composed onto the final TradingEnv class."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


class RuntimeMixinBase:
    """Allow statically checked mixins to access sibling-composed attributes."""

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
