from types import SimpleNamespace

import pytest

from integrations.mt5.live_adapter import Mt5BrokerAdapter
from integrations.mt5.native_api import MetaTrader5Terminal, create_mt5_adapter_from_profile
from live.contract.broker import BrokerError
from live.contract.provider import BrokerProfile


class FakeMetaTrader5:
    def __init__(self) -> None:
        self.initialize_result = True
        self.account = SimpleNamespace(login=123, server="Demo")
        self.initialize_call: tuple[object, dict[str, object]] | None = None
        self.shutdown_calls = 0

    def initialize(self, *args: object, **kwargs: object) -> bool:
        self.initialize_call = (args, kwargs)
        return self.initialize_result

    def account_info(self) -> object:
        return self.account

    def symbol_info(self, symbol: str) -> object:
        return ("symbol", symbol)

    def symbol_info_tick(self, symbol: str) -> object:
        return ("tick", symbol)

    def positions_get(self, **kwargs: object) -> object:
        return ("positions", kwargs)

    def orders_get(self, **kwargs: object) -> object:
        return ("orders", kwargs)

    def history_orders_get(self, start: object, end: object) -> object:
        return ("history_orders", start, end)

    def history_deals_get(self, start: object, end: object) -> object:
        return ("history_deals", start, end)

    def order_send(self, request: dict[str, object]) -> object:
        return ("send", request)

    def order_check(self, request: dict[str, object]) -> object:
        return ("check", request)

    def shutdown(self) -> None:
        self.shutdown_calls += 1


def _profile(*, enabled: bool = True) -> BrokerProfile:
    digest = "a" * 64
    return BrokerProfile.from_mapping(
        {
            "profile_id": "ftmo-demo",
            "provider_id": "mt5_terminal",
            "account_id": "123",
            "account_class": "cfd",
            "environment": "demo",
            "api_version": "MetaTrader5-5.0.5260",
            "adapter_version": "1",
            "routing_realm": "Demo",
            "instrument_map_revision": "1",
            "firm_id": "ftmo",
            "program_id": "challenge",
            "jurisdiction": "GB",
            "platform": "mt5",
            "policy_profile_id": "ftmo-unverified-v1",
            "credential_refs": [{"field": "password", "env_var": "MT5_PASSWORD"}],
            "instruments": [
                {
                    "symbol": "US100",
                    "provider_symbol": "USTEC",
                    "price_tick": "0.1",
                    "provider_quantity_per_lot": "1",
                    "provider_quantity_step": "0.01",
                    "provider_min_quantity": "0.01",
                }
            ],
            "capabilities": {
                "order_kinds": ["market", "limit"],
                "market_data_channels": ["l1"],
                "sequence_scope": "account-symbol-channel",
                "sequence_reset_semantics": "connection-epoch",
                "request_limit_per_second": 10,
                "session_policy_id": "demo-hours-v1",
                "quotes": True,
                "reconciliation": False,
                "client_order_lookup": False,
                "execution_finality": False,
                "reduce_only": False,
                "protective_orders": False,
                "partial_fill_protection": False,
            },
            "enabled": enabled,
            "provider_conformance_sha256": digest if enabled else None,
            "account_certification_sha256": digest if enabled else None,
            "capability_evidence_sha256": digest if enabled else None,
            "market_data_entitlement_verified": enabled,
            "order_api_entitlement_verified": enabled,
        }
    )


_TEST_CRED = "unit-fixture"


def test_native_terminal_connects_to_requested_identity_and_forwards_api() -> None:
    module = FakeMetaTrader5()
    terminal = MetaTrader5Terminal.connect(
        123,
        password=_TEST_CRED,
        server="Demo",
        terminal_path="/opt/mt5/terminal64.exe",
        timeout_ms=12_000,
        api_module=module,
    )

    assert module.initialize_call == (
        ("/opt/mt5/terminal64.exe",),
        {"login": 123, "password": _TEST_CRED, "server": "Demo", "timeout": 12_000},
    )
    assert terminal.symbol_info("EURUSD") == ("symbol", "EURUSD")
    assert terminal.history_orders_get(10, 20) == ("history_orders", 10, 20)
    terminal.close()
    assert module.shutdown_calls == 1


def test_native_terminal_rejects_account_or_server_mismatch_and_shuts_down() -> None:
    module = FakeMetaTrader5()
    module.account = SimpleNamespace(login=456, server="Other")

    with pytest.raises(BrokerError, match="identity"):
        MetaTrader5Terminal.connect(123, password=_TEST_CRED, server="Demo", api_module=module)

    assert module.shutdown_calls == 1


def test_native_terminal_fails_when_initialize_is_rejected() -> None:
    module = FakeMetaTrader5()
    module.initialize_result = False

    with pytest.raises(BrokerError, match="initializ"):
        MetaTrader5Terminal.connect(123, password=_TEST_CRED, server="Demo", api_module=module)

    assert module.shutdown_calls == 0


def test_native_terminal_rejects_empty_password_before_initialization() -> None:
    module = FakeMetaTrader5()

    with pytest.raises(ValueError, match="password must be nonempty"):
        MetaTrader5Terminal.connect(123, password="", server="Demo", api_module=module)

    assert module.initialize_call is None


def test_native_terminal_rechecks_identity_before_each_api_call() -> None:
    module = FakeMetaTrader5()
    terminal = MetaTrader5Terminal.connect(
        123, password=_TEST_CRED, server="Demo", api_module=module
    )
    try:
        module.account = SimpleNamespace(login=456, server="Demo")
        with pytest.raises(BrokerError, match="identity changed"):
            terminal.positions_get()
    finally:
        terminal.close()


def test_native_terminal_allows_only_one_managed_process_connection() -> None:
    first = MetaTrader5Terminal.connect(
        123, password=_TEST_CRED, server="Demo", api_module=FakeMetaTrader5()
    )
    try:
        with pytest.raises(BrokerError, match="already has a managed connection"):
            MetaTrader5Terminal.connect(
                456, password=_TEST_CRED, server="Other", api_module=FakeMetaTrader5()
            )
    finally:
        first.close()


def test_profile_factory_binds_the_configured_mt5_account_and_routes() -> None:
    module = FakeMetaTrader5()
    adapter = create_mt5_adapter_from_profile(
        _profile(), {"password": _TEST_CRED}, api_module=module
    )

    assert isinstance(adapter, Mt5BrokerAdapter)
    assert module.initialize_call is not None
    assert module.initialize_call[1]["login"] == 123
    assert module.initialize_call[1]["server"] == "Demo"
    adapter.close()


def test_profile_factory_rejects_disabled_profile_before_terminal_initialization() -> None:
    module = FakeMetaTrader5()

    with pytest.raises(BrokerError, match="profile is disabled"):
        create_mt5_adapter_from_profile(
            _profile(enabled=False), {"password": _TEST_CRED}, api_module=module
        )

    assert module.initialize_call is None
