"""Vectorised causal rolling kernels in Polars (FEATURE-KERNELS).

Polars expressions are used where their causal semantics match the pandas reference: a trailing
window over past rows only, a minimum number of observations before a value is emitted, and the
same population or sample standard deviation convention. ``differential`` compares the two paths.
"""

from __future__ import annotations

__all__: list[str] = []
