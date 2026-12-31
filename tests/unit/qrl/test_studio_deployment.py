"""Verify the CPU container dependency export contract."""

import contextlib
import io
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest
from tools.studio_container_requirements import cpu_requirements


class StudioBuildContextTests(unittest.TestCase):
    def test_local_credentials_are_excluded_from_the_image_context(self) -> None:
        root = Path(__file__).resolve().parents[3]
        patterns = set((root / ".dockerignore").read_text(encoding="utf-8").splitlines())
        self.assertTrue(
            {
                ".env",
                "**/.env",
                "**/.env.*",
                ".mcp.json",
                "**/.mcp.json",
                "**/.npmrc",
                "**/.pypirc",
                "**/.netrc",
            }.issubset(patterns)
        )


class StudioLaunchConfigurationTests(unittest.TestCase):
    def test_cli_uses_environment_and_explicit_arguments_take_precedence(self) -> None:
        from qrl.studio import server

        with (
            patch.dict(
                os.environ, {"QRL_STUDIO_HOST": "127.0.0.2", "QRL_STUDIO_PORT": "18443"}, clear=True
            ),
            patch("qrl.studio.bundle.verify_bundle"),
            patch.object(server, "StudioState") as state,
            patch.object(server, "serve_studio") as serve,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(server.main([]), 0)
            serve.assert_called_with(state.return_value, host="127.0.0.2", port=18443)
            self.assertEqual(server.main(["--host", "127.0.0.1", "--port", "0"]), 0)
            serve.assert_called_with(state.return_value, host="127.0.0.1", port=0)

    def test_cli_rejects_invalid_ports_before_starting(self) -> None:
        from qrl.studio import server

        for port in ("invalid", "-1", "65536"):
            with (
                self.subTest(port=port),
                patch.dict(os.environ, {"QRL_STUDIO_PORT": port}, clear=True),
                patch.object(server, "serve_studio") as serve,
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as result,
            ):
                server.main([])
            self.assertEqual(result.exception.code, 2)
            serve.assert_not_called()

    @unittest.skipIf(os.name == "nt", "The shell fixture requires a Unix shell")
    def test_shell_launcher_uses_environment_and_explicit_arguments_take_precedence(self) -> None:
        root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            (workspace / "scripts").mkdir()
            shutil.copyfile(root / "scripts/start_studio.sh", workspace / "scripts/start_studio.sh")
            python = workspace / ".venv-x86/bin/python"
            python.parent.mkdir(parents=True)
            python.write_text(
                '#!/bin/sh\nif [ "$1" = "-c" ]; then exit 0; fi\nprintf "%s\\n" "$@" > "$QRL_FIXTURE_ARGS"\n'
            )
            python.chmod(0o755)
            arm = workspace / ".venv-arm/bin/python"
            arm.parent.mkdir(parents=True)
            shutil.copy2(python, arm)
            args = workspace / "arguments.txt"
            env = {
                **os.environ,
                "QRL_STUDIO_HOST": "127.0.0.2",
                "QRL_STUDIO_PORT": "18443",
                "QRL_FIXTURE_ARGS": str(args),
            }
            command = ["bash", str(workspace / "scripts/start_studio.sh")]
            subprocess.run(command, env=env, check=True, capture_output=True, timeout=10)
            self.assertEqual(
                args.read_text().splitlines(),
                ["-m", "qrl.studio", "--host", "127.0.0.2", "--port", "18443"],
            )
            subprocess.run(
                [*command, "127.0.0.1", "0"], env=env, check=True, capture_output=True, timeout=10
            )
            self.assertEqual(
                args.read_text().splitlines(),
                ["-m", "qrl.studio", "--host", "127.0.0.1", "--port", "0"],
            )

    @unittest.skipIf(os.name == "nt" or not shutil.which("pwsh"), "Requires Unix PowerShell")
    def test_powershell_launcher_uses_environment_and_explicit_arguments_take_precedence(
        self,
    ) -> None:
        root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            (workspace / "scripts").mkdir()
            shutil.copyfile(
                root / "scripts/start_studio.ps1", workspace / "scripts/start_studio.ps1"
            )
            python = workspace / ".venv/Scripts/python.exe"
            python.parent.mkdir(parents=True)
            python.write_text(
                '#!/bin/sh\nif [ "$1" = "-c" ]; then exit 0; fi\nprintf "%s\\n" "$@" > "$QRL_FIXTURE_ARGS"\n'
            )
            python.chmod(0o755)
            args = workspace / "arguments.txt"
            env = {
                **os.environ,
                "QRL_STUDIO_HOST": "127.0.0.2",
                "QRL_STUDIO_PORT": "18443",
                "QRL_FIXTURE_ARGS": str(args),
            }
            command = [
                "pwsh",
                "-NoProfile",
                "-NonInteractive",
                "-File",
                str(workspace / "scripts/start_studio.ps1"),
            ]
            subprocess.run(command, env=env, check=True, capture_output=True, timeout=20)
            self.assertEqual(
                args.read_text().splitlines(),
                ["-m", "qrl.studio", "--host", "127.0.0.2", "--port", "18443"],
            )
            subprocess.run(
                [*command, "-BindHost", "127.0.0.1", "-Port", "0"],
                env=env,
                check=True,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(
                args.read_text().splitlines(),
                ["-m", "qrl.studio", "--host", "127.0.0.1", "--port", "0"],
            )
            invalid = subprocess.run(
                command,
                env={**env, "QRL_STUDIO_PORT": "65536"},
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("QRL_STUDIO_PORT", invalid.stderr)


def test_cpu_container_requirements_preserve_locked_non_gpu_packages() -> None:
    exported = (
        "numpy==2.2.6\n"
        "torch==2.14.0+cu130\n"
        "cuda-bindings==13.3.1 ; sys_platform == 'linux'\n"
        "cuda-toolkit==13.0.3.0\n"
        "nvidia-cudnn-cu13==9.24.0.43\n"
        "triton==3.8.0\n"
        "colorama==0.4.6 ; sys_platform == 'win32'\n"
    )
    requirements, torch_pin = cpu_requirements(exported)
    assert requirements == "numpy==2.2.6\ncolorama==0.4.6 ; sys_platform == 'win32'\n"
    assert torch_pin == "torch==2.14.0+cpu\n"


@pytest.mark.parametrize(
    "exported",
    [
        "numpy==2.2.6\n",
        "torch==2.14.0+cpu\n",
        "torch==2.14.0+cu130\ntorch==2.14.0+cu130\n",
        "torch==2.14.0+cu130 ; sys_platform == 'linux'\n",
        "torch @ https://example.invalid/torch.whl\n",
        "torch==2.14.0+cu130\ncuda-new-package==1.0\n",
    ],
)
def test_cpu_container_requirements_reject_ambiguous_exports(exported: str) -> None:
    with pytest.raises(ValueError):
        cpu_requirements(exported)
