from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GUARD = ROOT / "scripts/compute/slurm/experiment_run_srun_gh200_guard.sh"


def _environment(tmp_path: Path, *, gpu_name: str = "NVIDIA GH200 144GB") -> dict[str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    nvidia_smi = bin_dir / "nvidia-smi"
    nvidia_smi.write_text(f"#!/bin/sh\nprintf '%s\\n' '{gpu_name}' '{gpu_name}'\n")
    nvidia_smi.chmod(0o755)
    return {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SLURM_JOB_ID": "12345",
        "SLURM_JOB_PARTITION": "gpu-grace-h200-141g",
        "SLURM_GPUS_ON_NODE": "2",
        "CUDA_VISIBLE_DEVICES": "0,1",
    }


def test_gh200_guard_requires_a_live_allocation(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    environment.pop("SLURM_JOB_ID")

    result = subprocess.run(
        ["bash", str(GUARD), "/usr/bin/printf", "launched"],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "existing GH200 Slurm allocation" in result.stderr
    assert result.stdout == ""


def test_gh200_guard_checks_visible_devices_then_executes_command(tmp_path: Path) -> None:
    result = subprocess.run(
        ["bash", str(GUARD), "/usr/bin/printf", "launched"],
        env=_environment(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert result.stdout == "launched"


def test_gh200_guard_rejects_non_gh200_devices(tmp_path: Path) -> None:
    result = subprocess.run(
        ["bash", str(GUARD), "/usr/bin/printf", "launched"],
        env=_environment(tmp_path, gpu_name="NVIDIA H200 141GB"),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "visible accelerator is not a GH200" in result.stderr
    assert result.stdout == ""
