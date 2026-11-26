"""Offline engine-reuse trial (ENGINE-REUSE-TRIAL).

Compares three simulation contenders on one explicit-intent tape: the existing
``TradingEnv``, a minimal in-process event engine built on the reusable
``trading`` primitives, and NautilusTrader driven step by step. The package
has no broker, network or allocation dependency. ``nautilus_engine`` imports
NautilusTrader lazily so the main checkout does not need it.
"""
