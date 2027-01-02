"""Train the LSTM sweep-direction classifier (supervised baseline).

Training samples come from the development slice (≤ --train-end). The later
evaluation slice (≥ --test-start) is already exposed report-only data; it is
scored once after the fixed training schedule and must not guide epoch,
hyperparameter, or policy selection.

After training, the classifier is wrapped in ``LSTMStrategy`` and scored
through the shared evaluation pipeline (``run_episode`` + ``TradingEnv``)
on the exposed report-only slice. This is descriptive only and does not create
an untouched out-of-sample result or a matched comparison.

Example:
    qrl-train lstm-baseline \
        --bars-csv data/us100_2025.csv --features-csv data/us100_feat.csv \
        --epochs 20 --out outputs/lstm_sweep.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from compute.environment.device import get_device
from evaluation import build_run_report, run_episode
from market_data.splits.definitions import get_split_config, split_train_test
from simulation.environment.env import TradingEnv
from trading.baselines import (
    LSTMStrategy,
    LSTMSweepClassifier,
    build_sweep_dataset,
)
from training.runner.feature_csv_validation import validate_feature_csv_against_canonical
from training.runner.feature_preparation import build_split_scoped_features

OBS_WINDOW = 60  # must match TradingEnv's default obs_window
DEFAULT_CONFIG = str(Path(__file__).resolve().parents[2] / "config" / "base" / "default.yaml")


def parse_args() -> argparse.Namespace:
    """Parse the LSTM baseline command-line arguments.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars-csv", required=True, help="OHLCV CSV with DatetimeIndex")
    parser.add_argument("--features-csv", help="Feature CSV; built from bars if omitted")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Config YAML for feature building")
    parser.add_argument("--index-col", default=argparse.SUPPRESS, help="Index column name")
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="outputs/lstm_sweep.pt")
    parser.add_argument("--train-start", help="Optional first in-sample date")
    parser.add_argument(
        "--train-end", help="Last in-sample date; defaults to data.split.train_end in --config"
    )
    parser.add_argument(
        "--test-start", help="First held-out date; defaults to data.split.test_start in --config"
    )
    parser.add_argument("--obs-window", type=int, default=OBS_WINDOW, help="Env observation window")
    return parser.parse_args()


def _load_csv(path: str, index_col: str | None) -> pd.DataFrame:
    """Load a CSV file, parsing the index column as datetimes.

    Args:
        path: CSV file to read.
        index_col: Column to use as the index, or ``None`` for the default index.

    Returns:
        The loaded frame.
    """
    df = pd.read_csv(path, index_col=index_col or 0, parse_dates=True)
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    return df


def main() -> None:
    """Train the LSTM baseline on development data, then produce one report on the exposed period.

    Raises:
        SystemExit: When the features CSV is invalid or a split is empty for the given train end and test start.
    """
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = get_device()
    print(f"Using device: {device}")

    bars = _load_csv(args.bars_csv, getattr(args, "index_col", None))
    cfg = cast(DictConfig, OmegaConf.load(args.config))
    configured_train_end, configured_test_start = get_split_config(cfg)
    train_end = args.train_end or configured_train_end
    test_start = args.test_start or configured_test_start
    configured_train_start = OmegaConf.select(cfg, "data.split.train_start")
    train_start = args.train_start or (
        str(configured_train_start) if configured_train_start is not None else None
    )
    canonical_features = build_split_scoped_features(
        bars,
        cfg=cfg,
        train_start=train_start,
        train_end=train_end,
    )
    if args.features_csv:
        features = _load_csv(args.features_csv, getattr(args, "index_col", None))
        try:
            validate_feature_csv_against_canonical(features, canonical_features)
        except ValueError as exc:
            raise SystemExit(f"invalid --features-csv: {exc}") from exc
    else:
        features = canonical_features
        print(f"Built features: {features.shape[1]} columns")

    train_bars, test_bars, train_features, test_features = split_train_test(
        bars, features, train_end, test_start, train_start
    )
    if train_bars.empty or test_bars.empty:
        raise SystemExit(
            f"empty split with train_end {train_end} / test_start {test_start}: "
            f"train={len(train_bars)} bars, test={len(test_bars)} bars"
        )

    x_train, y_train = build_sweep_dataset(
        train_bars, train_features, window=args.window, horizon=args.horizon
    )
    print(f"sweep samples: train={len(x_train)}")

    model = LSTMSweepClassifier(x_train.shape[-1], hidden_size=args.hidden_size).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 1.0], device=device))

    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(x_train), device=device)
        total = 0.0
        for start in range(0, len(x_train), args.batch_size):
            batch = perm[start : start + args.batch_size]
            x_batch = torch.as_tensor(x_train[batch.cpu().numpy()], device=device)
            y_batch = torch.as_tensor(y_train[batch.cpu().numpy()] + 1, device=device)
            optimiser.zero_grad()
            loss = loss_fn(model(x_batch), y_batch)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)

        print(f"epoch {epoch + 1}/{args.epochs} loss={total / len(x_train):.4f}")

    # The exposed period is not built or scored until the fixed training schedule has completed.
    x_report, y_report = build_sweep_dataset(
        test_bars, test_features, window=args.window, horizon=args.horizon
    )
    print(f"exposed_report_only sweep samples: {len(x_report)}")
    model.eval()
    with torch.no_grad():
        report_logits = model(torch.as_tensor(x_report, device=device))
        report_preds = report_logits.argmax(dim=-1).cpu() - 1
        exposed_accuracy = float((report_preds == torch.as_tensor(y_report)).float().mean())

    strategy = LSTMStrategy(model, test_features, window=args.window)
    env = TradingEnv(
        bars=test_bars,
        features=test_features,
        obs_window=args.obs_window,
        continuous_actions=True,
        # A breach blocks trading for the rest of the session rather than truncating the episode, as in run_backtest.
        episodic=False,
    )
    metrics = run_episode(
        env,
        # LSTMStrategy emits floats in [-1, 1]; TradingEnv's continuous decoder needs an ndarray action.
        action_fn=lambda _obs: np.array([strategy.act_at(env.step_idx)], dtype=np.float32),
    )
    report = {
        "run_name": "lstm_sweep_baseline",
        "evaluation_role": "exposed_report_only",
        "sweep_direction_accuracy": exposed_accuracy,
        "split": {
            "train_end": train_end,
            "train_start": train_start,
            "test_start": test_start,
            "train_bars": int(len(train_bars)),
            "test_bars": int(len(test_bars)),
        },
        "exposed_report_only": build_run_report(metrics, env.trade_log),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_features": x_train.shape[-1],
            "hidden_size": args.hidden_size,
            "window": args.window,
        },
        out_path,
    )
    metrics_path = out_path.parent / f"{out_path.stem}_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2))
    print(f"saved model to {out_path}")
    print(f"saved trading metrics to {metrics_path}")


if __name__ == "__main__":
    main()
