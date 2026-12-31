"""Prepare CPU-only container requirements from the exported project lock."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

_REQUIREMENT = re.compile(r"^([a-zA-Z0-9][a-zA-Z0-9_.-]*)==([^ ;]+)(.*)$")
_GPU_PACKAGES = {"torch", "triton", "cuda-bindings", "cuda-pathfinder", "cuda-toolkit"}


def cpu_requirements(exported: str) -> tuple[str, str]:
    """Return locked non-GPU requirements and the matching CPU Torch requirement."""
    retained: list[str] = []
    torch_requirement: str | None = None
    for line in exported.splitlines():
        if not line.strip():
            continue
        match = _REQUIREMENT.fullmatch(line)
        if match is None:
            raise ValueError(f"Unexpected lock export entry: {line}")
        name, version, marker = match.groups()
        name = name.lower().replace("_", "-")
        if name == "torch":
            if (
                torch_requirement is not None
                or marker
                or not re.fullmatch(r"\d+(?:\.\d+)+\+cu\d+", version)
            ):
                raise ValueError(f"Unexpected locked Torch entry: {line}")
            torch_requirement = f"torch=={version.split('+', 1)[0]}+cpu"
        elif name.startswith("cuda-") and name not in _GPU_PACKAGES:
            raise ValueError(f"Unrecognized CUDA lock entry: {line}")
        elif name not in _GPU_PACKAGES and not name.startswith("nvidia-"):
            retained.append(line)
    if torch_requirement is None:
        raise ValueError("The lock export must contain one CUDA Torch entry")
    return "\n".join(retained) + "\n", torch_requirement + "\n"


def main() -> None:
    """Write the requirements and CPU Torch pin for the container installer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exported", type=Path)
    parser.add_argument("requirements", type=Path)
    parser.add_argument("torch_pin", type=Path)
    args = parser.parse_args()
    requirements, torch_pin = cpu_requirements(args.exported.read_text(encoding="utf-8"))
    args.requirements.write_text(requirements, encoding="utf-8")
    args.torch_pin.write_text(torch_pin, encoding="utf-8")


if __name__ == "__main__":
    main()
