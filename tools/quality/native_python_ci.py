"""Build and test the native Python extension on Linux without skipped tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    """Build the locked extension and require its complete Python test suite to pass."""
    if sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        raise SystemExit("Native Python CI requires Linux and Python 3.12")
    env = dict(os.environ, PYO3_PYTHON=sys.executable)
    build = subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--package",
            "qrl-native",
            "--message-format=json-render-diagnostics",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    artifacts: list[str] = []
    for line in build.stdout.splitlines():
        message = json.loads(line)
        if (
            message.get("reason") == "compiler-artifact"
            and message["target"]["name"] == "qrl_native"
            and "cdylib" in message["target"]["crate_types"]
        ):
            artifacts.extend(name for name in message["filenames"] if name.endswith(".so"))
    if len(artifacts) != 1:
        raise RuntimeError(f"Expected one native Python extension, got {artifacts}")

    with tempfile.TemporaryDirectory(prefix="qrl-native-python-") as directory:
        temp = Path(directory)
        shutil.copy2(artifacts[0], temp / "qrl_native.so")
        env["PYTHONPATH"] = str(temp) + os.pathsep + str(ROOT)
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import numpy, pytest, qrl_native; from pathlib import Path; "
                "import sys; assert Path(qrl_native.__file__).resolve().parent == Path(sys.argv[1])",
                str(temp),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        report = temp / "pytest.xml"
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "native/python/tests", f"--junitxml={report}"],
            cwd=ROOT,
            env=env,
            check=True,
        )
        suite = ET.parse(report)
        if not suite.findall(".//testcase") or suite.findall(".//skipped"):
            raise RuntimeError("Native Python tests must run without skips")


if __name__ == "__main__":
    main()
