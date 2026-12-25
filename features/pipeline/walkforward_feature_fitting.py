"""Train-fold-only feature fitting for chronological walk-forward evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from features.contracts import FeatureAssetClass
from features.input_view import FuturesFeatureIdentity
from features.pipeline.feature_cache_identity import feature_cache_path
from features.pipeline.feature_graph import FeatureNode, assert_train_only_fit
from features.pipeline.normalization import fit_rolling_zscore_state, rolling_zscore

# The fold's matrix normalization is the one train-only fit this path makes. Declaring it lets the
# graph's cutoff guard check the rows the fit reads, not only the mask that selects them.
FOLD_NORMALIZATION = FeatureNode(
    node_id="fold.matrix_normalization",
    version="1",
    dependencies=(),
    required_columns=(),
    timeframe="M1",
    warmup_bars=0,
    availability="bar_close",
    validity="finite_after_warmup",
    outputs=(),
    fit_scope="train_only",
    config={"normalization_mode": "frozen_fold"},
    implementation=(rolling_zscore, fit_rolling_zscore_state),
)


@dataclass(frozen=True, slots=True)
class FixedWidthFractionalDifferenceState:
    """Frozen fixed-width fractional-difference weights and their explicit parameters."""

    degree: float
    threshold: float
    weights: tuple[float, ...] = field(init=False)

    def __post_init__(self) -> None:
        """Validate parameters and derive the only supported immutable weight vector."""
        object.__setattr__(self, "weights", _fixed_width_weights(self.degree, self.threshold))


def _fixed_width_weights(degree: float, threshold: float) -> tuple[float, ...]:
    """Return the pinned RiskLabAI FFD recurrence weights in natural time order.

    Args:
        degree: Frozen fractional-difference order.
        threshold: Positive truncation threshold below one.

    Returns:
        Natural-order weights for causal trailing convolution.
    """
    if isinstance(degree, bool) or not math.isfinite(degree) or not 0.0 <= degree <= 1.0:
        raise ValueError("degree must be finite and in [0, 1]")
    if not math.isfinite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be finite and in (0, 1)")
    weights = [1.0]
    k = 1
    while True:
        weight = -weights[-1] / k * (degree - k + 1)
        if abs(weight) < threshold:
            break
        weights.append(weight)
        k += 1
    return tuple(weights)


def fixed_width_fractional_difference_state(
    degree: float, threshold: float
) -> FixedWidthFractionalDifferenceState:
    """Build the pinned RiskLabAI fixed-width weight state without fitting on data.

    Args:
        degree: Frozen fractional-difference order in ``[0, 1]``.
        threshold: Positive truncation threshold below one.

    Returns:
        Immutable parameters and natural-order weights for causal trailing convolution.

    Raises:
        ValueError: If degree or threshold is outside the supported finite range.
    """
    return FixedWidthFractionalDifferenceState(degree, threshold)


def apply_fixed_width_fractional_difference(
    series: pd.Series, state: FixedWidthFractionalDifferenceState
) -> pd.Series:
    """Apply frozen RiskLabAI FFD weights with causal trailing-window alignment.

    Missing values are forward-filled from prior observations, leading missing values are dropped
    for convolution, and outputs remain missing until a complete fixed-width window exists.

    Args:
        series: Ordered time series to transform.
        state: Frozen degree, truncation threshold, and weights.

    Returns:
        A float series aligned to the input index, including missing warm-up and gap rows.
    """
    values = series.ffill().dropna()
    result = pd.Series(np.nan, index=series.index, dtype="float64", name=series.name)
    width = len(state.weights)
    if values.empty or len(values) < width:
        return result
    convolved = np.convolve(values.to_numpy(dtype=np.float64), state.weights, mode="valid")
    result.loc[values.index[width - 1 :]] = convolved
    return result


def build_walkforward_fold_features(
    primary: pd.DataFrame,
    secondary: pd.DataFrame | None,
    cfg: DictConfig,
    fold_train_bars: pd.DataFrame,
    fold_validation_bars: pd.DataFrame,
    cache_dir: Path | str,
    symbol: str,
    timeframe_bars: dict[str, pd.DataFrame] | None = None,
    secondary_timeframe_bars: dict[str, pd.DataFrame] | None = None,
    futures_identity: FuturesFeatureIdentity | None = None,
    asset_class: FeatureAssetClass = "non_futures",
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Refit normalization on one fold with causal warm-up bars.

    Keep all historical bars through the fold's validation end as indicator
    context, but fit normalization only on the fold's train indices. Later
    folds and the locked evaluation period cannot influence this fitted state.

    Args:
        primary: Primary-instrument M1 bars, unique and ascending.
        secondary: Secondary-instrument M1 bars, or ``None``.
        cfg: Run configuration passed to the feature build.
        fold_train_bars: Bars whose index selects the training rows; the normalization fit uses only
            these.
        fold_validation_bars: Bars whose index selects the validation rows; all must come after the
            training rows.
        cache_dir: Directory for the fold's feature cache.
        symbol: Instrument symbol used in the cache path.
        timeframe_bars: Cached primary timeframe bars used to preserve source fields.
        secondary_timeframe_bars: Cached secondary timeframe bars used for aligned features.
        futures_identity: Optional futures mapping, calendar, roll rule, and ledger cache identity.
        asset_class: Source asset class; futures feature inputs require ``futures_identity``.

    Returns:
        ``(train features, validation features, cache path)``. The cache path is keyed by the
        content
        hash of the fold's bars and training mask.

    Raises:
        ValueError: If any of the bar frames is empty, ``primary`` is not unique and ascending, the
            fold
            indices are not contained in ``primary``, or the training rows do not strictly precede
            and stay disjoint from the validation rows.
    """
    if (
        primary.empty
        or fold_train_bars.empty
        or fold_validation_bars.empty
        or not primary.index.is_unique
        or not primary.index.is_monotonic_increasing
    ):
        raise ValueError("Walk-forward requires nonempty, unique, ordered bars")
    configured_asset_class = str(OmegaConf.select(cfg, "data.asset_class", default="non_futures"))
    if configured_asset_class not in ("non_futures", "futures"):
        raise ValueError("data.asset_class must be 'non_futures' or 'futures'")
    if configured_asset_class != asset_class:
        raise ValueError("asset_class must match data.asset_class")
    if asset_class == "futures" and futures_identity is None:
        raise ValueError("futures walk-forward features require a resolved futures identity")
    if asset_class == "non_futures" and futures_identity is not None:
        raise ValueError("futures_identity requires asset_class='futures'")
    train_index = fold_train_bars.index
    validation_index = fold_validation_bars.index
    if (
        not train_index.isin(primary.index).all()
        or not validation_index.isin(primary.index).all()
        or train_index.max() >= validation_index.min()
        or train_index.intersection(validation_index).size
    ):
        raise ValueError("Walk-forward train/validation indices must be ordered and disjoint")

    last_validation_bar = validation_index.max()
    context_primary = primary.loc[:last_validation_bar]
    context_secondary = secondary.loc[:last_validation_bar] if secondary is not None else None
    context_timeframe_bars = {
        str(timeframe).upper(): bars.loc[:last_validation_bar]
        for timeframe, bars in (timeframe_bars or {}).items()
        if str(timeframe).upper() != "M1"
    }
    context_secondary_timeframe_bars = {
        str(timeframe).upper(): bars.loc[:last_validation_bar]
        for timeframe, bars in (secondary_timeframe_bars or {}).items()
        if str(timeframe).upper() != "M1"
    }
    fold_mask = pd.Series(context_primary.index.isin(train_index), index=context_primary.index)
    # Rows the fit reads are the training rows of the context; none may reach the validation start.
    assert_train_only_fit(
        FOLD_NORMALIZATION,
        fit_times=[int(t.value) for t in context_primary.index[fold_mask.to_numpy()]],
        train_cutoff=int(validation_index.min().value) - 1,
    )
    cache = feature_cache_path(
        cache_dir,
        symbol,
        cfg,
        context_primary,
        train_mask=fold_mask,
        secondary=context_secondary,
        normalization_mode="frozen_fold",
        timeframe_bars=context_timeframe_bars,
        secondary_timeframe_bars=context_secondary_timeframe_bars,
        futures_identity=futures_identity,
        asset_class=asset_class,
    )
    from features import build_features

    features = build_features(
        context_primary,
        secondary=context_secondary,
        cfg=cfg,
        train_mask=fold_mask,
        cache_path=cache,
        normalization_mode="frozen_fold",
        timeframe_bars=context_timeframe_bars,
        secondary_timeframe_bars=context_secondary_timeframe_bars,
        futures_identity=futures_identity,
        asset_class=asset_class,
    )
    return features.loc[train_index], features.loc[validation_index], cache
