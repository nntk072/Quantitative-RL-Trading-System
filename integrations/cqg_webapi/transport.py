"""Deployment loading helpers for CQG generated protobufs and secure WebSockets."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any

from integrations.cqg_webapi.native_client import CQGWebSocketTransport


def load_generated_module(module_name: str) -> ModuleType:
    """Load a deployment-provided CQG module with top-level WebAPI messages.

    CQG distributes protocol definitions separately. This helper never supplies
    fallback message classes because their schemas must match the installed API.

    Args:
        module_name: Value for ``module_name`` (str).

    Returns:
        Result value (ModuleType).
    """
    if not isinstance(module_name, str) or not module_name.strip():
        raise ValueError("module_name must identify installed CQG generated protobufs")
    try:
        module = import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"CQG generated protobuf module {module_name!r} is unavailable; "
            "install/generate CQG WebAPI protobufs before connecting"
        ) from exc
    if not callable(getattr(module, "ClientMsg", None)) or not callable(
        getattr(module, "ServerMsg", None)
    ):
        raise RuntimeError(
            f"CQG generated protobuf module {module_name!r} must expose ClientMsg and ServerMsg"
        )
    return module


async def open_websocket_transport(
    *,
    generated_module: Any,
    account_id: int,
    contract_ids: tuple[int, ...],
    username: str,
    password: str,
    url: str,
    client_app_id: str,
    client_version: str,
    socket: Any = None,
    timeout: float = 15.0,
) -> CQGWebSocketTransport:
    """Open CQG's WSS transport using caller-supplied generated messages.

    A socket can be injected for offline tests. Without one, the optional
    ``websockets`` package is required by the underlying transport.

    Args:
        generated_module: Deployment-provided generated protobuf module.
        account_id: Configured broker account identifier.
        contract_ids: Value for ``contract_ids`` (tuple[int, ...]).
        username: Value for ``username`` (str).
        password: Broker terminal authentication password.
        url: Provider endpoint URL.
        client_app_id: Value for ``client_app_id`` (str).
        client_version: Value for ``client_version`` (str).
        socket: Value for ``socket`` (Any).
        timeout: Operation timeout in seconds.

    Returns:
        Result value (CQGWebSocketTransport).
    """
    if not callable(getattr(generated_module, "ClientMsg", None)) or not callable(
        getattr(generated_module, "ServerMsg", None)
    ):
        raise RuntimeError("CQG generated module lacks ClientMsg or ServerMsg support")
    return await CQGWebSocketTransport.open(
        generated_module,
        account_id,
        contract_ids,
        username,
        password,
        url=url,
        socket=socket,
        client_app_id=client_app_id,
        client_version=client_version,
        timeout=timeout,
    )


__all__ = ["load_generated_module", "open_websocket_transport"]
