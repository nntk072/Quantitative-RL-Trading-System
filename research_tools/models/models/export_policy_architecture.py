#!/usr/bin/env python3
"""Describe the trained four-arm policies: parameters by block, inputs by stream and a comparison figure.

Reads the saved policy of each arm from a run's attempts folder, groups its unique tensors into architectural
blocks, and checks the encoder and policy totals against the run manifest before writing anything. The tables
list the blocks of every arm and the observation inputs of every stream. The figure draws the four policies side by
side from the same sizes, through the drawing module beside this script.

The run root holds ``<arm>__seed<N>/attempt*/<arm>__seed<N>/<run>/`` folders. It is not tracked in git, so pass
it with ``--run-root`` when it lives in another checkout.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import stable_baselines3
import torch
import yaml
from research_tools.models.models.policy_architecture_figure import (
    draw_policy_architecture,
)

from learning.rl.policy_architecture import (
    ENCODER_BLOCK_LABELS,
    encoder_parameter_count,
    policy_parameter_blocks,
    total_parameter_count,
)
from simulation.environment.observations.schema import DEFAULT_HTF_WINDOWS

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "evidence" / "research" / "policy_architecture"
ARMS: tuple[tuple[str, str], ...] = (
    ("price_only_m1", "P"),
    ("setup_m1", "A"),
    ("setup_mtf_masked_history", "B"),
    ("setup_mtf_completed_history", "C"),
)
CHECKPOINT_STEPS = re.compile(r"ppo_ckpt_(\d+)_steps\.zip$")
# Activation functions, as read from the source files named here. The policy trunks use the Stable-Baselines3
# default, because the policy keyword arguments do not set one.
ACTIVATIONS: dict[str, str] = {
    "policy_and_value_trunks": "tanh (stable_baselines3 ActorCriticPolicy default)",
    "temporal_encoder_blocks": "relu (models/encoders/tcn.py)",
    "cross_timeframe_attention": "relu (torch TransformerEncoderLayer default)",
    "account_embedding": "silu (models/encoders/sequence_encoder_components.py)",
    "execution_body": "silu (learning/rl/hybrid.py)",
}


def _run_dir(run_root: Path, arm: str, seed: int) -> Path:
    """Return the run folder of one arm and seed, the last attempt when there are several."""
    matches = sorted(
        manifest.parent
        for manifest in run_root.glob(
            f"{arm}__seed{seed}/attempt*/{arm}__seed{seed}/*/run_manifest.json"
        )
    )
    if not matches:
        raise FileNotFoundError(f"no run manifest for {arm} seed {seed} under {run_root}")
    return matches[-1]


def _checkpoint(run_dir: Path, manifest: dict[str, Any]) -> tuple[Path, int | None]:
    """Return the final policy file of a run, or its latest step checkpoint when training has not finished."""
    final = run_dir / "model" / "ppo_final.zip"
    if final.exists():
        completed = manifest.get("completed_steps")
        return final, int(completed) if isinstance(completed, int) else None
    steps = [
        (int(match.group(1)), path)
        for path in (run_dir / "model").glob("ppo_ckpt_*_steps.zip")
        if (match := CHECKPOINT_STEPS.search(path.name))
    ]
    if not steps:
        raise FileNotFoundError(f"no policy checkpoint under {run_dir / 'model'}")
    timesteps, path = max(steps)
    return path, timesteps


def _policy_state(checkpoint: Path) -> dict[str, torch.Tensor]:
    """Read the policy state dict from a Stable-Baselines3 archive."""
    with zipfile.ZipFile(checkpoint) as archive:
        state: dict[str, torch.Tensor] = torch.load(
            io.BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True
        )
    return state


def _config_value(config: Any, key: str) -> Any:
    """Return the single value stored under ``key`` anywhere in a resolved configuration."""
    found: list[Any] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for name, value in node.items():
                if name == key:
                    found.append(value)
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(config)
    if len(found) != 1:
        raise ValueError(f"expected one {key!r} in the run configuration, found {len(found)}")
    return found[0]


def _stream_window(timeframe: str, observation_window: int) -> int:
    """Return the number of bars one stream feeds to the encoder."""
    if timeframe == "M1":
        return observation_window
    return int(DEFAULT_HTF_WINDOWS[timeframe.lower()])


def _describe_arm(run_root: Path, arm: str, label: str, seed: int) -> dict[str, Any]:
    """Read one arm's checkpoint and manifest, reconcile the totals and return its description."""
    run_dir = _run_dir(run_root, arm, seed)
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    architecture = manifest["training_architecture"]
    observation = manifest["observation_schema"]
    checkpoint, timesteps = _checkpoint(run_dir, manifest)
    blocks = policy_parameter_blocks(_policy_state(checkpoint))
    encoder = encoder_parameter_count(blocks)
    policy = total_parameter_count(blocks)
    if encoder != int(architecture["encoder_parameter_count"]):
        raise ValueError(
            f"{arm}: encoder {encoder} does not match manifest {architecture['encoder_parameter_count']}"
        )
    if policy != int(architecture["policy_parameter_count"]):
        raise ValueError(
            f"{arm}: policy {policy} does not match manifest {architecture['policy_parameter_count']}"
        )
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    observation_window = int(_config_value(config, "obs_window"))
    streams = []
    for index, stream in enumerate(observation["effective_policy_input_schema"]["streams"]):
        streams.append(
            {
                "arm": arm,
                "model": label,
                "stream_index": index,
                "timeframe": stream["timeframe"],
                "columns": len(stream["columns"]),
                "window_bars": _stream_window(stream["timeframe"], observation_window),
                "history_available": bool(stream["history_available"]),
            }
        )
    candidates = observation.get("trade_setup_observation", {}).get("candidate_count", 0)
    return {
        "arm": arm,
        "model": label,
        "architecture": architecture["arch"],
        "encoder_class": architecture["encoder_class"],
        "run_folder": run_dir.name,
        "checkpoint": checkpoint.name,
        "checkpoint_timesteps": timesteps,
        "encoder_parameters": encoder,
        "policy_parameters": policy,
        "manifest_encoder_parameters": int(architecture["encoder_parameter_count"]),
        "manifest_policy_parameters": int(architecture["policy_parameter_count"]),
        "observation_window_bars": observation_window,
        "account_coordinates": int(observation["observation_width"]),
        "candidate_count": int(candidates),
        "streams": streams,
        "blocks": blocks,
    }


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    """Write a CSV table with a header row."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _block_rows(described: list[dict[str, Any]]) -> list[list[Any]]:
    """Return one row per architectural block of each arm."""
    rows: list[list[Any]] = []
    for item in described:
        for block in item["blocks"]:
            rows.append(
                [
                    item["arm"],
                    item["model"],
                    block.label,
                    block.tensors,
                    block.parameters,
                    block.label in ENCODER_BLOCK_LABELS,
                ]
            )
    return rows


def main() -> int:
    """Describe the four arms, write the tables, the manifest and the comparison figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run-root", type=Path, required=True, help="Run root holding the attempts directory."
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    described = [_describe_arm(args.run_root, arm, label, args.seed) for arm, label in ARMS]
    OUT.mkdir(parents=True, exist_ok=True)

    _write_csv(
        OUT / "parameters_by_block.csv",
        ["arm", "model", "block", "tensors", "parameters", "encoder"],
        _block_rows(described),
    )
    _write_csv(
        OUT / "summary_by_arm.csv",
        [
            "arm",
            "model",
            "architecture",
            "encoder_class",
            "checkpoint",
            "checkpoint_timesteps",
            "encoder_parameters",
            "policy_parameters",
            "manifest_encoder_parameters",
            "manifest_policy_parameters",
            "observation_window_bars_m1",
            "account_coordinates",
            "candidate_count",
            "streams",
        ],
        [
            [
                item["arm"],
                item["model"],
                item["architecture"],
                item["encoder_class"],
                item["checkpoint"],
                item["checkpoint_timesteps"],
                item["encoder_parameters"],
                item["policy_parameters"],
                item["manifest_encoder_parameters"],
                item["manifest_policy_parameters"],
                item["observation_window_bars"],
                item["account_coordinates"],
                item["candidate_count"],
                len(item["streams"]),
            ]
            for item in described
        ],
    )
    _write_csv(
        OUT / "inputs_by_stream.csv",
        [
            "arm",
            "model",
            "stream_index",
            "timeframe",
            "columns",
            "window_bars",
            "history_available",
        ],
        [
            [
                s["arm"],
                s["model"],
                s["stream_index"],
                s["timeframe"],
                s["columns"],
                s["window_bars"],
                s["history_available"],
            ]
            for item in described
            for s in item["streams"]
        ],
    )
    manifest = {
        "stable_baselines3": stable_baselines3.__version__,
        "torch": torch.__version__,
        "seed": args.seed,
        "activations": ACTIVATIONS,
        "arms": [
            {
                "arm": item["arm"],
                "model": item["model"],
                "run_folder": item["run_folder"],
                "checkpoint": item["checkpoint"],
                "checkpoint_timesteps": item["checkpoint_timesteps"],
            }
            for item in described
        ],
    }
    (OUT / "architecture_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    figure_models = [
        {
            "model": item["model"],
            "encoder_parameters": item["encoder_parameters"],
            "policy_parameters": item["policy_parameters"],
            "candidate_count": item["candidate_count"],
            "account_coordinates": item["account_coordinates"],
            "streams": item["streams"],
        }
        for item in described
    ]
    draw_policy_architecture(figure_models, OUT / "policy_architecture_models.pdf")
    print(f"wrote {OUT}")
    for item in described:
        print(
            item["model"], item["encoder_parameters"], item["policy_parameters"], "matches manifest"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
