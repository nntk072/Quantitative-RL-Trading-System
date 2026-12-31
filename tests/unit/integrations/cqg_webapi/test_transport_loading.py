"""Deployment loading contracts for CQG generated protocol modules."""

from types import ModuleType, SimpleNamespace

import pytest

import integrations.cqg_webapi.transport as transport


def test_load_generated_module_requires_documented_top_level_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generated = ModuleType("deployment_cqg_pb2")
    generated.ClientMsg = type("ClientMsg", (), {})  # type: ignore[attr-defined]
    generated.ServerMsg = type("ServerMsg", (), {})  # type: ignore[attr-defined]
    monkeypatch.setattr(transport, "import_module", lambda _name: generated)

    assert transport.load_generated_module("deployment_cqg_pb2") is generated


def test_load_generated_module_fails_closed_without_protocol_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(transport, "import_module", lambda _name: SimpleNamespace(ClientMsg=object))

    with pytest.raises(RuntimeError, match="ClientMsg and ServerMsg"):
        transport.load_generated_module("incomplete_cqg_pb2")


def test_load_generated_module_reports_missing_generated_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(_name: str) -> ModuleType:
        raise ImportError("not installed")

    monkeypatch.setattr(transport, "import_module", missing)

    with pytest.raises(RuntimeError, match="install/generate CQG WebAPI protobufs"):
        transport.load_generated_module("missing_cqg_pb2")
