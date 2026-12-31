"""Paper sizing terms for market references shown in Studio."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation


@dataclass(frozen=True)
class PaperInstrumentTerms:
    """Dollar value per price unit and minimum paper quantity increment."""

    point_value: float
    quantity_step: float
    tick_size: float | None = None


def is_on_price_tick(price: float, tick: float | None) -> bool:
    """Check a finite positive price against a published increment when known.

    Args:
        price: Proposed paper order price.
        tick: Published price increment, or None when unavailable.

    Returns:
        Whether the price is positive and follows the known increment.
    """
    value = Decimal(str(price))
    increment = Decimal(str(tick)) if tick is not None else None
    try:
        return (
            value.is_finite()
            and value > 0
            and (
                increment is None
                or increment.is_finite()
                and increment > 0
                and value % increment == 0
            )
        )
    except InvalidOperation:
        return False


_YAHOO_PAPER_SYMBOLS = frozenset(
    {"^NDX", "^GSPC", "NQ=F", "ES=F", "GC=F", "EURUSD=X", "NVDA", "AAPL"}
)
_BINANCE_PAPER_SYMBOLS = frozenset({"BTCUSDT", "ETHUSDT", "SOLUSDT"})


def supports_paper_instrument(source: str, symbol: str) -> bool:
    """Return whether the source has explicit paper valuation terms for this symbol.

    Args:
        source: Market data provider or source instrument identifier.
        symbol: Instrument identifier in the source provider.

    Returns:
        Whether the source and symbol have explicit paper valuation terms.
    """
    ticker = symbol.upper()
    return (
        source in {"demo", "local_csv"}
        or source == "yfinance"
        and ticker in _YAHOO_PAPER_SYMBOLS
        or source == "binance"
        and ticker in _BINANCE_PAPER_SYMBOLS
    )


def paper_instrument_terms(source: str, symbol: str, default_step: float) -> PaperInstrumentTerms:
    """Resolve paper units without treating a data feed as a broker connection.

    Yahoo futures are continuous reference series. Their paper multipliers
    follow the corresponding CME contract specifications.

    Args:
        source: Market data provider or source instrument identifier.
        symbol: Instrument identifier in the source provider.
        default_step: Default paper quantity increment when no contract increment is registered.

    Returns:
        Paper point value, quantity increment, and known price increment.
    """
    ticker = symbol.upper()
    # CME outright contract increments. Continuous Yahoo series remain paper references.
    # Other sources require their own instrument metadata before offering tick sizing.
    futures = {"NQ=F": (20.0, 0.25), "ES=F": (50.0, 0.25), "GC=F": (100.0, 0.10)}
    if source == "yfinance" and ticker in futures:
        value, tick = futures[ticker]
        return PaperInstrumentTerms(value, max(1.0, default_step), tick)
    return PaperInstrumentTerms(1.0, default_step)


def copy_paper_point_value(source: str, target: str, source_value: float) -> float | None:
    """Resolve explicitly supported paper mappings in the same price units.

    CME micro contract multipliers apply only to the matching futures family.
    Other cross-symbol mappings require an independently verified price basis.

    Args:
        source: Market data provider or source instrument identifier.
        target: Destination paper instrument identifier.
        source_value: Dollar value per source price unit.

    Returns:
        Dollar point value for the mapping, or None when unsupported.
    """
    if source.upper() == target.upper():
        return source_value
    micro = {
        ("NQ=F", "MNQ"): 2.0,
        ("NQ=F", "MNQ=F"): 2.0,
        ("ES=F", "MES"): 5.0,
        ("ES=F", "MES=F"): 5.0,
        ("GC=F", "MGC"): 10.0,
        ("GC=F", "MGC=F"): 10.0,
    }
    return micro.get((source.upper(), target.upper()))


def copy_paper_quantity_step(symbol: str) -> float:
    """Return the quantity increment for a copied paper instrument.

    Args:
        symbol: Instrument identifier in the source provider.

    Returns:
        Minimum paper quantity increment for the instrument.
    """
    return (
        1.0
        if symbol.upper()
        in {"NQ=F", "ES=F", "GC=F", "MNQ", "MES", "MGC", "MNQ=F", "MES=F", "MGC=F"}
        else 0.01
    )
