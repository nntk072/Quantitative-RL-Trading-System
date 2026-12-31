"""Verify the file-backed runtime does not need the optional PostgreSQL driver."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_live_runtime_import_does_not_require_psycopg() -> None:
    project_root = Path(__file__).resolve().parents[3]
    source = """
import builtins

original_import = builtins.__import__

def reject_psycopg(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "psycopg" or name.startswith("psycopg."):
        raise ImportError("psycopg is intentionally unavailable")
    return original_import(name, globals, locals, fromlist, level)

builtins.__import__ = reject_psycopg
from live.contract.runtime import LiveExecutionRuntime
assert LiveExecutionRuntime is not None
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root)
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_mt5_package_import_does_not_load_terminal_sdk() -> None:
    project_root = Path(__file__).resolve().parents[3]
    source = """
import builtins
import sys

original_import = builtins.__import__

def reject_metatrader5(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "MetaTrader5" or name.startswith("MetaTrader5."):
        raise ImportError("MetaTrader5 is intentionally unavailable")
    return original_import(name, globals, locals, fromlist, level)

builtins.__import__ = reject_metatrader5
import integrations.mt5
assert "MetaTrader5" not in sys.modules
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root)
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_provider_packages_do_not_load_optional_vendor_sdks() -> None:
    project_root = Path(__file__).resolve().parents[3]
    source = """
import builtins
import sys

blocked = ("ib_async", "async_rithmic")
original_import = builtins.__import__

def reject_optional_provider_sdk(name, globals=None, locals=None, fromlist=(), level=0):
    if any(name == sdk or name.startswith(sdk + ".") for sdk in blocked):
        raise ImportError("optional provider SDK is intentionally unavailable")
    return original_import(name, globals, locals, fromlist, level)

builtins.__import__ = reject_optional_provider_sdk
import integrations.ibkr
import integrations.rithmic
import integrations.tradovate
import integrations.cqg_webapi
assert not any(name == sdk or name.startswith(sdk + ".") for name in sys.modules for sdk in blocked)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root)
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
