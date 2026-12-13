"""Pre-NY sequence helpers for the narrative VAE feature path."""

from __future__ import annotations

from datetime import date, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from market_data.transforms.resample import resample
from models.auxiliary.vae import VAE

_PRE_NY_START = time(1, 5)
_PRE_NY_END = time(16, 29)


def _ohlcv_frame(m1_bars: pd.DataFrame) -> pd.DataFrame:
    """Return the OHLCV columns of a one-minute frame, with ``volume`` filled in when missing.

    ``volume`` is copied from ``tickvol`` (a tick count) when present, and otherwise set to ``0.0``.

    Args:
        m1_bars: One-minute OHLCV bars used to build the sequences.

    Returns:
        Copy holding the present columns among ``open``, ``high``, ``low``, ``close``, and ``volume``.
    """
    out = m1_bars.copy()
    if "volume" not in out.columns:
        if "tickvol" in out.columns:
            out["volume"] = out["tickvol"]
        else:
            out["volume"] = 0.0
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in out.columns]
    return out.loc[:, cols]


def build_pre_ny_by_date(
    m1_bars: pd.DataFrame,
    *,
    seq_len: int = 186,
    n_features: int = 5,
) -> dict[date, np.ndarray[Any, Any]]:
    """Build one padded or truncated M5 OHLCV sequence per calendar day.

    Bars are resampled to M5. For each day, a bar is kept when its start time is between 01:05
    and 16:29 inclusive, in broker-local time. Days with no bars in the window are omitted.

    Each sequence is scaled as follows. The first four columns become ``x / first_close - 1``,
    where ``first_close`` is the window's first close, and the scaling is skipped when that close
    is not positive. Volume becomes a z-score of ``log1p(volume)``, or zeros when its spread is
    negligible. The last ``seq_len`` bars are kept. A shorter window is left-padded with zeros.

    Args:
        m1_bars: One-minute OHLCV bars used to build the sequences.
        seq_len: Bars per sequence. Longer windows keep their last ``seq_len`` bars.
        n_features: Feature columns per bar. Extra columns are dropped and missing ones are zero-filled.

    Returns:
        Mapping from calendar date to a ``float32`` array of shape ``(seq_len, n_features)``.
        Empty input returns an empty mapping.
    """
    if m1_bars.empty:
        return {}
    work = _ohlcv_frame(m1_bars)
    m5 = resample(work, "M5")
    if m5.empty:
        return {}

    feature_cols = [c for c in ("open", "high", "low", "close", "volume") if c in m5.columns]
    if not feature_cols:
        feature_cols = list(m5.columns[:n_features])

    idx = pd.DatetimeIndex(m5.index)
    out: dict[date, np.ndarray[Any, Any]] = {}
    for day, day_df in m5.groupby(idx.date):
        local = pd.DatetimeIndex(day_df.index)
        times = local.time
        mask = np.array([(t >= _PRE_NY_START) and (t <= _PRE_NY_END) for t in times])
        window = day_df.loc[mask, feature_cols]
        if window.empty:
            continue
        arr_any: np.ndarray[Any, Any] = np.asarray(window.to_numpy(dtype=np.float64))
        if arr_any.ndim != 2:
            continue
        if arr_any.shape[1] > n_features:
            arr_any = arr_any[:, :n_features]
        elif arr_any.shape[1] < n_features:
            pad_f = np.zeros((arr_any.shape[0], n_features - arr_any.shape[1]), dtype=np.float64)
            arr_any = np.concatenate([arr_any, pad_f], axis=1)
        first_close = float(arr_any[0, 3]) if arr_any.shape[1] >= 4 else 0.0
        if first_close > 0.0:
            arr_any[:, : min(4, arr_any.shape[1])] = (
                arr_any[:, : min(4, arr_any.shape[1])] / first_close
            ) - 1.0
        if arr_any.shape[1] >= 5:
            vol = np.log1p(np.maximum(arr_any[:, 4], 0.0))
            vol_std = float(vol.std())
            if vol_std > 1e-8:
                arr_any[:, 4] = (vol - float(vol.mean())) / vol_std
            else:
                arr_any[:, 4] = 0.0
        if len(arr_any) >= seq_len:
            arr_any = arr_any[-seq_len:]
        else:
            pad = np.zeros((seq_len - len(arr_any), n_features), dtype=np.float64)
            arr_any = np.concatenate([pad, arr_any], axis=0)
        day_key = day if isinstance(day, date) else pd.Timestamp(str(day)).date()
        out[day_key] = np.asarray(arr_any, dtype=np.float32)
    return out


def load_vae_from_checkpoint(
    path: str | Path,
    *,
    config_path: str | Path | None = None,
) -> VAE:
    """Construct a VAE from an optional YAML config and load its weights from ``path``.

    Config keys (``seq_len``, ``n_features``, ``latent_dim``, ``encoder_channels``,
    ``decoder_channels``, ``kernel_size``, ``stride``) override the ``VAE`` defaults. A missing
    config file, or one that does not parse to a mapping, leaves every default in place.

    Args:
        path: Checkpoint file holding a VAE ``state_dict``. It is loaded with ``weights_only=True``.
        config_path: Optional YAML file with VAE construction keys.

    Returns:
        VAE in eval mode with the stored weights loaded.
    """
    cfg: dict[str, Any] = {}
    if config_path is not None and Path(config_path).is_file():
        with open(config_path, encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                cfg = loaded

    model = VAE(
        seq_len=int(cfg.get("seq_len", 186)),
        n_features=int(cfg.get("n_features", 5)),
        latent_dim=int(cfg.get("latent_dim", 16)),
        encoder_channels=tuple(cfg.get("encoder_channels", [64, 32, 16])),
        decoder_channels=tuple(cfg.get("decoder_channels", [16, 32, 64])),
        kernel_size=int(cfg.get("kernel_size", 3)),
        stride=int(cfg.get("stride", 2)),
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model
