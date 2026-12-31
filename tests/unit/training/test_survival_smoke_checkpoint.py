from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf
from research_tools.training.audits import run_survival_correctness_smoke


def test_survival_smoke_checkpoint_excludes_runtime_training_hooks(
    tmp_path: Path,
) -> None:
    class Model:
        def __init__(self) -> None:
            self.excluded: list[str] | None = None

        def save(self, path: str | Path, exclude: list[str] | None = None) -> None:
            _ = path
            self.excluded = exclude

    model: Any = Model()

    save_checkpoint = getattr(run_survival_correctness_smoke, "_save_checkpoint", None)
    assert callable(save_checkpoint)
    save_checkpoint(model, tmp_path / "smoke.zip")

    assert model.excluded == [
        "train",
        "learn",
        "collect_rollouts",
        "_checkpoint_callback_root",
        "_pending_training_callback_states",
        "_studio_resume_checkpoint",
    ]


def test_survival_smoke_disables_optional_torch_compile() -> None:
    configure_smoke = getattr(
        run_survival_correctness_smoke,
        "_disable_torch_compile_for_smoke",
        None,
    )
    assert callable(configure_smoke)
    cfg = OmegaConf.create({"ppo": {"torch_compile_features": True}})

    configure_smoke(cfg)

    assert cfg.ppo.torch_compile_features is False


def test_survival_smoke_checkpoint_parity_allows_float32_roundoff() -> None:
    actions_match = getattr(
        run_survival_correctness_smoke,
        "_checkpoint_actions_match",
        None,
    )
    assert callable(actions_match)
    before = np.array([0.023], dtype=np.float32)

    assert actions_match(before, before + np.float32(2.3e-10))
    assert not actions_match(before, before + np.float32(1e-4))
