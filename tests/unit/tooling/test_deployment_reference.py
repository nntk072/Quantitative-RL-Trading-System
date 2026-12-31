"""Deployment reference generator and the deployment prose it must agree with."""

from __future__ import annotations

import re
from pathlib import Path

from tools.documentation import deployment_reference as reference

ROOT = reference.ROOT
DEPLOYMENT_DIR = ROOT / "docs/deployment"
PROSE_PAGES = sorted(path for path in DEPLOYMENT_DIR.glob("*.md") if path.name != "reference.md")
ENV_TOKEN = re.compile(r"`([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)`")
COMMAND_TOKEN = re.compile(r"`(qrl-[a-z]+)")
MODULE_TOKEN = re.compile(r"`([\w./-]+\.py)`")


def _code_env_names() -> set[str]:
    return {
        read.name
        for files in reference.ENTRYPOINTS.values()
        for file in files
        for read in reference.env_reads(ROOT / file)
    }


def _dockerfile_build_args() -> set[str]:
    """Build arguments are configuration names that docs may cite, not environment reads."""
    return set(
        re.findall(
            r"^ARG\s+([A-Z][A-Z0-9_]*)",
            (ROOT / "Dockerfile").read_text(encoding="utf-8"),
            re.MULTILINE,
        )
    )


def test_env_reads_extract_names_defaults_and_locations(tmp_path: Path) -> None:
    module = tmp_path / "entry.py"
    module.write_text(
        "import os\n"
        'PAPER = os.getenv("PAPER_TRADING", "true")\n'
        'TOKEN = os.environ.get("RL_MODEL_PATH")\n'
        'PATH = os.environ["MT5_TERMINAL_PATH"]\n'
        'lower = os.getenv("not_an_env_name", "x")\n',
        encoding="utf-8",
    )
    reads = reference.env_reads(module, tmp_path)
    assert [read.name for read in reads] == ["MT5_TERMINAL_PATH", "PAPER_TRADING", "RL_MODEL_PATH"]
    by_name = {read.name: read for read in reads}
    assert by_name["PAPER_TRADING"].default == "'true'"
    assert by_name["PAPER_TRADING"].location == "entry.py:2"
    assert by_name["RL_MODEL_PATH"].default == "(no default)"
    assert by_name["MT5_TERMINAL_PATH"].default == "(no default)"


def test_image_stages_report_base_user_and_entrypoint(tmp_path: Path) -> None:
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(
        "FROM python:3.12-slim AS builder\n"
        "RUN pip install uv\n"
        "FROM python:3.12-slim AS runtime\n"
        "USER root\n"
        "USER 1001\n"
        'ENTRYPOINT ["python"]\n'
        "FROM runtime AS dev\n"
        "USER 1001\n",
        encoding="utf-8",
    )
    stages = {stage.name: stage for stage in reference.image_stages(dockerfile)}
    assert stages["builder"].user == "image default"
    assert stages["runtime"].user == "1001"
    assert stages["runtime"].entrypoint == '["python"]'
    assert stages["dev"].base == "runtime"
    assert stages["dev"].entrypoint == "inherited from runtime"


def test_paper_trading_defaults_to_paper_in_every_entrypoint() -> None:
    for command, files in reference.ENTRYPOINTS.items():
        reads = [
            read
            for file in files
            for read in reference.env_reads(ROOT / file)
            if read.name == "PAPER_TRADING"
        ]
        assert reads, f"{command} does not read PAPER_TRADING"
        for read in reads:
            assert read.default == "'true'", (
                f"{command}: {read.location} defaults to {read.default}"
            )


def test_generated_deployment_reference_is_current() -> None:
    assert reference.OUTPUT.read_text(encoding="utf-8") == reference.render_deployment_reference()


def test_generated_deployment_reference_contains_no_machine_paths() -> None:
    assert str(ROOT) not in reference.OUTPUT.read_text(encoding="utf-8")


def test_deployment_prose_names_only_variables_the_code_reads() -> None:
    allowed = _code_env_names() | set(reference.CONVENTION_VARIABLES) | _dockerfile_build_args()
    cited = {
        name for page in PROSE_PAGES for name in ENV_TOKEN.findall(page.read_text(encoding="utf-8"))
    }
    assert cited - allowed == set(), "deployment prose cites variables no entrypoint reads"


def test_deployment_prose_cites_existing_commands_and_modules() -> None:
    scripts = reference.console_scripts(ROOT / "pyproject.toml")
    for page in PROSE_PAGES:
        text = page.read_text(encoding="utf-8")
        for command in COMMAND_TOKEN.findall(text):
            assert command in scripts, f"{page.name} cites unknown command {command}"
        for module in MODULE_TOKEN.findall(text):
            assert (ROOT / module).is_file(), f"{page.name} cites missing module {module}"


def test_release_image_targets_are_build_stages_and_documented() -> None:
    stages = {stage.name for stage in reference.image_stages(ROOT / "Dockerfile")}
    release = next(
        summary for summary in reference.workflow_summaries(ROOT) if summary.file == "release.yml"
    )
    targets = {target for job in release.jobs for target in job.targets}
    assert targets, "release workflow builds no image targets"
    assert targets <= stages
    delivery = (DEPLOYMENT_DIR / "delivery.md").read_text(encoding="utf-8")
    for target in targets:
        assert f"`{target}`" in delivery, f"delivery page does not describe the {target} image"


def test_release_tag_prefixes_in_delivery_page_match_the_workflow() -> None:
    release = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    delivery = (DEPLOYMENT_DIR / "delivery.md").read_text(encoding="utf-8")
    for prefix in ("sha-", "dev-", "test-"):
        assert prefix in release, f"release workflow no longer emits the {prefix} prefix"
        assert f"`{prefix}" in delivery, f"delivery page omits the {prefix} tag prefix"


def test_dockerfile_enforces_torch_device_selection_and_assertion() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG TORCH_DEVICE=cpu" in dockerfile
    assert 'case "$TORCH_DEVICE" in' in dockerfile
    assert "https://download.pytorch.org/whl/cpu" in dockerfile
    assert "torch.version.cuda is None" in dockerfile
    assert "torch.version.cuda is not None" in dockerfile
