"""Validated provider profiles and account-scoped broker adapter binding."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import TypeAlias, cast

from live.contract.broker import BrokerAdapter, BrokerError
from live.contract.reconcile import BrokerSnapshot
from live.contract.value_objects import (
    AccountSnapshot,
    BrokerOrderReport,
    BrokerScope,
    Execution,
    MarketQuote,
    OrderIntent,
    OrderKind,
    PositionSnapshot,
)


class ProviderKind(StrEnum):
    """Built-in broker or terminal adapter keys."""

    IBKR = "ibkr"
    RITHMIC = "rithmic"
    TRADOVATE = "tradovate"
    CQG_WEBAPI = "cqg_webapi"
    MT5_TERMINAL = "mt5_terminal"


class ProviderAccountClass(StrEnum):
    """Account contract that determines the policy profile required."""

    FUTURES = "futures"
    CFD = "cfd"


class ProviderEnvironment(StrEnum):
    """Provider environment selected by an explicit account profile."""

    SIMULATED = "simulated"
    DEMO = "demo"
    PAPER = "paper"
    LIVE = "live"


def _required_text(values: object, key: str) -> str:
    """Return one nonempty string field from an untrusted mapping.

    Args:
        values: Mapping expected to contain the requested field.
        key: Field name to read.

    Returns:
        The trimmedness-preserving nonempty string value.
    """
    if not isinstance(values, Mapping):
        raise ValueError("broker profile entry must be a mapping")
    value = values.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"broker profile {key} must be a nonempty string")
    return value


def _boolean(values: Mapping[str, object], key: str) -> bool:
    """Return one strictly typed boolean configuration field.

    Args:
        values: Profile mapping that may contain the requested field.
        key: Field name to read.

    Returns:
        The configured boolean, defaulting to ``False`` when absent.
    """
    value = values.get(key, False)
    if type(value) is not bool:
        raise ValueError(f"broker profile {key} must be boolean")
    return value


def _required_decimal(values: object, key: str) -> Decimal:
    """Return one finite decimal configuration field.

    Args:
        values: Profile mapping containing a decimal string.
        key: Field name to parse.

    Returns:
        The finite decimal value.
    """
    try:
        value = Decimal(_required_text(values, key))
    except InvalidOperation as exc:
        raise ValueError(f"broker profile {key} must be a decimal") from exc
    if not value.is_finite():
        raise ValueError(f"broker profile {key} must be finite")
    return value


def _positive_integer(values: object, key: str) -> int:
    """Return one positive integer from an untrusted mapping.

    Args:
        values: Provider settings mapping.
        key: Field name to parse.

    Returns:
        The positive integer value.
    """
    if not isinstance(values, Mapping):
        raise ValueError("provider configuration entry must be a mapping")
    value = values.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"broker profile {key} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class CredentialRef:
    """Name one secret field and its environment-variable reference."""

    field: str
    env_var: str

    def __post_init__(self) -> None:
        """Reject secret values or malformed environment-variable references."""
        if not isinstance(self.field, str) or not self.field.strip():
            raise ValueError("credential field must be nonempty")
        if (
            not isinstance(self.env_var, str)
            or re.fullmatch(r"[A-Z_][A-Z0-9_]*", self.env_var) is None
        ):
            raise ValueError("credential reference must name an environment variable")


@dataclass(frozen=True, slots=True)
class InstrumentRoute:
    """Map one runtime instrument name to a provider's exact symbol."""

    symbol: str
    provider_symbol: str
    price_tick: Decimal
    provider_quantity_per_lot: Decimal
    provider_quantity_step: Decimal | None = None
    provider_min_quantity: Decimal | None = None
    provider_exchange: str | None = None
    provider_contract_id: int | None = None

    def __post_init__(self) -> None:
        """Reject blank or duplicate-prone symbol identifiers."""
        if (
            not isinstance(self.symbol, str)
            or not self.symbol.strip()
            or not isinstance(self.provider_symbol, str)
            or not self.provider_symbol.strip()
        ):
            raise ValueError("instrument routes require canonical and provider symbols")
        if self.provider_exchange is not None and (
            not isinstance(self.provider_exchange, str)
            or not self.provider_exchange.strip()
            or self.provider_exchange != self.provider_exchange.strip()
        ):
            raise ValueError("instrument route provider_exchange must be canonical nonempty text")
        if self.provider_contract_id is not None and (
            type(self.provider_contract_id) is not int or self.provider_contract_id <= 0
        ):
            raise ValueError("instrument route provider_contract_id must be a positive integer")
        for field in ("price_tick", "provider_quantity_per_lot"):
            try:
                value = Decimal(str(getattr(self, field)))
            except (InvalidOperation, ValueError) as exc:
                raise ValueError(f"instrument route {field} must be a positive decimal") from exc
            if not value.is_finite() or value <= 0:
                raise ValueError(f"instrument route {field} must be a positive decimal")
            object.__setattr__(self, field, value)
        for field in ("provider_quantity_step", "provider_min_quantity"):
            raw_value = getattr(self, field)
            if raw_value is None:
                continue
            try:
                value = Decimal(str(raw_value))
            except (InvalidOperation, ValueError) as exc:
                raise ValueError(f"instrument route {field} must be a positive decimal") from exc
            if not value.is_finite() or value <= 0:
                raise ValueError(f"instrument route {field} must be a positive decimal")
            object.__setattr__(self, field, value)


@dataclass(frozen=True, slots=True)
class BrokerCapabilities:
    """Provider operations explicitly supported by one account connection."""

    order_kinds: frozenset[OrderKind]
    market_data_channels: frozenset[str]
    sequence_scope: str
    sequence_reset_semantics: str
    request_limit_per_second: int
    session_policy_id: str
    quotes: bool
    reconciliation: bool
    client_order_lookup: bool
    execution_finality: bool
    reduce_only: bool
    protective_orders: bool
    partial_fill_protection: bool

    def __post_init__(self) -> None:
        """Require typed capability declarations and at least one order kind."""
        if not self.order_kinds or any(
            not isinstance(kind, OrderKind) for kind in self.order_kinds
        ):
            raise ValueError("provider capabilities require supported order kinds")
        if not isinstance(self.market_data_channels, frozenset) or any(
            not isinstance(channel, str) or not channel.strip()
            for channel in self.market_data_channels
        ):
            raise ValueError("market-data channels must be nonempty immutable identifiers")
        for field in ("sequence_scope", "sequence_reset_semantics", "session_policy_id"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"provider capability {field} must be a nonempty string")
        if type(self.request_limit_per_second) is not int or self.request_limit_per_second <= 0:
            raise ValueError("provider request_limit_per_second must be a positive integer")
        if self.quotes and not self.market_data_channels:
            raise ValueError("quote capability requires a declared market-data channel")
        if any(
            type(value) is not bool
            for value in (
                self.quotes,
                self.reconciliation,
                self.client_order_lookup,
                self.execution_finality,
                self.reduce_only,
                self.protective_orders,
                self.partial_fill_protection,
            )
        ):
            raise ValueError("provider capabilities must be boolean")
        if self.reconciliation and not self.execution_finality:
            raise ValueError("complete reconciliation requires an execution-finality capability")
        if self.protective_orders and not self.partial_fill_protection:
            raise ValueError("protective-order support requires partial-fill coverage")


@dataclass(frozen=True, slots=True)
class BrokerProfile:
    """Bind provider, environment, exact account, instruments, secrets, and policy."""

    profile_id: str
    provider_id: str
    account_class: ProviderAccountClass
    environment: ProviderEnvironment
    scope: BrokerScope
    api_version: str
    adapter_version: str
    routing_realm: str
    instrument_map_revision: str
    firm_id: str | None
    program_id: str | None
    jurisdiction: str | None
    platform: str | None
    credential_refs: tuple[CredentialRef, ...]
    instruments: tuple[InstrumentRoute, ...]
    capabilities: BrokerCapabilities
    enabled: bool = False
    policy_profile_id: str | None = None
    provider_conformance_sha256: str | None = None
    account_certification_sha256: str | None = None
    market_data_entitlement_verified: bool = False
    order_api_entitlement_verified: bool = False
    capability_evidence_sha256: str | None = None
    provider_settings: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        """Validate identity, routing, secret references, and activation evidence."""
        if (
            not isinstance(self.profile_id, str)
            or not self.profile_id.strip()
            or not isinstance(self.provider_id, str)
            or not self.provider_id.strip()
        ):
            raise ValueError("broker profile and provider identifiers must be nonempty")
        for field in ("api_version", "adapter_version", "routing_realm", "instrument_map_revision"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"broker profile {field} must be a nonempty string")
        if not isinstance(self.account_class, ProviderAccountClass) or not isinstance(
            self.environment, ProviderEnvironment
        ):
            raise ValueError("broker profile account class and environment must be supported")
        if not isinstance(self.scope, BrokerScope) or not isinstance(
            self.capabilities, BrokerCapabilities
        ):
            raise ValueError("broker profile requires a scope and capability contract")
        if not isinstance(self.credential_refs, tuple) or not isinstance(self.instruments, tuple):
            raise ValueError("broker profile credentials and instruments must be immutable tuples")
        if not isinstance(self.provider_settings, tuple) or any(
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], str)
            for item in self.provider_settings
        ):
            raise ValueError("broker profile provider settings must be immutable text pairs")
        setting_names = [item[0] for item in self.provider_settings]
        if len(set(setting_names)) != len(setting_names) or any(
            re.fullmatch(r"[a-z][a-z0-9_]*", name) is None for name in setting_names
        ):
            raise ValueError("broker profile provider setting names must be unique canonical keys")
        if any(not value.strip() for _, value in self.provider_settings):
            raise ValueError("broker profile provider setting values must be nonempty")
        if any(
            re.search(r"password|secret|token|private_key|api_key", name) is not None
            for name in setting_names
        ):
            raise ValueError("broker profile provider settings cannot contain secrets")
        object.__setattr__(self, "provider_settings", tuple(sorted(self.provider_settings)))
        if any(not isinstance(item, CredentialRef) for item in self.credential_refs) or any(
            not isinstance(item, InstrumentRoute) for item in self.instruments
        ):
            raise ValueError("broker profile credential and instrument entries are malformed")
        if self.scope.venue != self.provider_id:
            raise ValueError("broker profile provider must match its account scope venue")
        if len({item.field for item in self.credential_refs}) != len(self.credential_refs):
            raise ValueError("credential fields must be unique")
        if len({item.env_var for item in self.credential_refs}) != len(self.credential_refs):
            raise ValueError("credential references must be unique")
        if len({item.symbol for item in self.instruments}) != len(self.instruments):
            raise ValueError("canonical instrument symbols must be unique")
        if len({item.provider_symbol for item in self.instruments}) != len(self.instruments):
            raise ValueError("provider instrument symbols must be unique")
        if self.provider_id == ProviderKind.RITHMIC and any(
            not isinstance(item.provider_exchange, str) or not item.provider_exchange.strip()
            for item in self.instruments
        ):
            raise ValueError("Rithmic instrument routes require an exact provider exchange")
        if self.provider_id == ProviderKind.IBKR and any(
            not isinstance(item.provider_exchange, str)
            or not item.provider_exchange.strip()
            or type(item.provider_contract_id) is not int
            or item.provider_contract_id <= 0
            for item in self.instruments
        ):
            raise ValueError("IBKR instrument routes require an exact exchange and contract ID")
        if self.provider_id == ProviderKind.CQG_WEBAPI and any(
            type(item.provider_contract_id) is not int or item.provider_contract_id <= 0
            for item in self.instruments
        ):
            raise ValueError("CQG instrument routes require an exact positive contract ID")
        if self.account_class is ProviderAccountClass.CFD and not self.policy_profile_id:
            raise ValueError("CFD broker profiles require a versioned firm policy profile")
        if self.account_class is ProviderAccountClass.CFD and not all(
            isinstance(value, str) and value.strip()
            for value in (self.firm_id, self.program_id, self.jurisdiction, self.platform)
        ):
            raise ValueError(
                "CFD broker profiles require exact firm, program, jurisdiction, and platform"
            )
        if self.account_class is ProviderAccountClass.FUTURES and self.firm_id is not None:
            raise ValueError("futures broker profiles cannot bind a CFD firm")
        for field in (
            "provider_conformance_sha256",
            "account_certification_sha256",
            "capability_evidence_sha256",
        ):
            digest = getattr(self, field)
            if digest is not None and (
                not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None
            ):
                raise ValueError(f"{field} must be a lowercase SHA-256 digest")
        if type(self.enabled) is not bool:
            raise ValueError("broker profile enabled must be boolean")
        if any(
            type(value) is not bool
            for value in (
                self.market_data_entitlement_verified,
                self.order_api_entitlement_verified,
            )
        ):
            raise ValueError("broker profile entitlement flags must be boolean")
        if self.enabled and (
            not self.credential_refs
            or not self.instruments
            or self.provider_conformance_sha256 is None
            or self.account_certification_sha256 is None
            or self.capability_evidence_sha256 is None
            or not self.market_data_entitlement_verified
            or not self.order_api_entitlement_verified
        ):
            raise ValueError(
                "enabled broker profile requires provider, account, and entitlement certification"
            )

    @property
    def identity_sha256(self) -> str:
        """Return the content identity of all non-secret routing and capability fields.

        Returns:
            Lowercase SHA-256 digest of the canonical profile payload.
        """
        payload = {
            "profile_id": self.profile_id,
            "provider_id": self.provider_id,
            "account_class": self.account_class.value,
            "environment": self.environment.value,
            "scope": {"venue": self.scope.venue, "account_id": self.scope.account_id},
            "api_version": self.api_version,
            "adapter_version": self.adapter_version,
            "routing_realm": self.routing_realm,
            "instrument_map_revision": self.instrument_map_revision,
            "firm_id": self.firm_id,
            "program_id": self.program_id,
            "jurisdiction": self.jurisdiction,
            "platform": self.platform,
            "credential_refs": [
                {"field": item.field, "env_var": item.env_var} for item in self.credential_refs
            ],
            "instruments": [
                {
                    "symbol": item.symbol,
                    "provider_symbol": item.provider_symbol,
                    "price_tick": str(item.price_tick),
                    "provider_quantity_per_lot": str(item.provider_quantity_per_lot),
                    "provider_quantity_step": (
                        None
                        if item.provider_quantity_step is None
                        else str(item.provider_quantity_step)
                    ),
                    "provider_min_quantity": (
                        None
                        if item.provider_min_quantity is None
                        else str(item.provider_min_quantity)
                    ),
                    "provider_exchange": item.provider_exchange,
                    "provider_contract_id": item.provider_contract_id,
                }
                for item in self.instruments
            ],
            "capabilities": {
                "order_kinds": sorted(item.value for item in self.capabilities.order_kinds),
                "market_data_channels": sorted(self.capabilities.market_data_channels),
                "sequence_scope": self.capabilities.sequence_scope,
                "sequence_reset_semantics": self.capabilities.sequence_reset_semantics,
                "request_limit_per_second": self.capabilities.request_limit_per_second,
                "session_policy_id": self.capabilities.session_policy_id,
                "quotes": self.capabilities.quotes,
                "reconciliation": self.capabilities.reconciliation,
                "client_order_lookup": self.capabilities.client_order_lookup,
                "execution_finality": self.capabilities.execution_finality,
                "reduce_only": self.capabilities.reduce_only,
                "protective_orders": self.capabilities.protective_orders,
                "partial_fill_protection": self.capabilities.partial_fill_protection,
            },
            "enabled": self.enabled,
            "policy_profile_id": self.policy_profile_id,
            "provider_conformance_sha256": self.provider_conformance_sha256,
            "account_certification_sha256": self.account_certification_sha256,
            "capability_evidence_sha256": self.capability_evidence_sha256,
            "provider_settings": dict(self.provider_settings),
            "market_data_entitlement_verified": self.market_data_entitlement_verified,
            "order_api_entitlement_verified": self.order_api_entitlement_verified,
        }
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> BrokerProfile:
        """Parse one profile mapping from the canonical YAML configuration.

        Args:
            values: Profile fields from ``config/base/default.yaml``.

        Returns:
            A fully validated immutable broker profile.
        """
        capabilities_raw = values.get("capabilities")
        if not isinstance(capabilities_raw, Mapping):
            raise ValueError("broker profile capabilities must be a mapping")
        allowed_profile_fields = {
            "profile_id",
            "provider_id",
            "account_id",
            "account_class",
            "environment",
            "api_version",
            "adapter_version",
            "routing_realm",
            "instrument_map_revision",
            "firm_id",
            "program_id",
            "jurisdiction",
            "platform",
            "credential_refs",
            "instruments",
            "capabilities",
            "enabled",
            "policy_profile_id",
            "provider_conformance_sha256",
            "account_certification_sha256",
            "market_data_entitlement_verified",
            "order_api_entitlement_verified",
            "capability_evidence_sha256",
            "provider_settings",
        }
        if set(values) - allowed_profile_fields:
            raise ValueError("broker profile contains unsupported fields")
        if set(capabilities_raw) != {
            "order_kinds",
            "market_data_channels",
            "sequence_scope",
            "sequence_reset_semantics",
            "request_limit_per_second",
            "session_policy_id",
            "quotes",
            "reconciliation",
            "client_order_lookup",
            "execution_finality",
            "reduce_only",
            "protective_orders",
            "partial_fill_protection",
        }:
            raise ValueError("broker profile capability fields are incomplete or unsupported")
        credentials_raw = values.get("credential_refs", ())
        instruments_raw = values.get("instruments", ())
        provider_settings_raw = values.get("provider_settings", {})
        if not isinstance(provider_settings_raw, Mapping):
            raise ValueError("broker profile provider_settings must be a mapping")
        if any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in provider_settings_raw.items()
        ):
            raise ValueError("broker profile provider settings must map text keys to text values")
        if not isinstance(credentials_raw, (tuple, list)) or not isinstance(
            instruments_raw, (tuple, list)
        ):
            raise ValueError("broker profile credential_refs and instruments must be lists")
        if any(not isinstance(item, Mapping) for item in (*credentials_raw, *instruments_raw)):
            raise ValueError("broker profile credential and instrument entries must be mappings")
        instrument_fields = {
            "symbol",
            "provider_symbol",
            "price_tick",
            "provider_quantity_per_lot",
            "provider_quantity_step",
            "provider_min_quantity",
            "provider_exchange",
            "provider_contract_id",
        }
        if any(set(item) - instrument_fields for item in instruments_raw):
            raise ValueError("broker profile instrument route contains unsupported fields")
        try:
            order_kinds_raw = capabilities_raw["order_kinds"]
            if not isinstance(order_kinds_raw, (tuple, list)):
                raise ValueError("broker profile order_kinds must be a list")
            channels_raw = capabilities_raw["market_data_channels"]
            if not isinstance(channels_raw, (tuple, list)):
                raise ValueError("broker profile market_data_channels must be a list")
            capabilities = BrokerCapabilities(
                order_kinds=frozenset(OrderKind(str(item)) for item in order_kinds_raw),
                market_data_channels=frozenset(str(item) for item in channels_raw),
                sequence_scope=_required_text(capabilities_raw, "sequence_scope"),
                sequence_reset_semantics=_required_text(
                    capabilities_raw, "sequence_reset_semantics"
                ),
                request_limit_per_second=_positive_integer(
                    capabilities_raw, "request_limit_per_second"
                ),
                session_policy_id=_required_text(capabilities_raw, "session_policy_id"),
                quotes=capabilities_raw["quotes"],
                reconciliation=capabilities_raw["reconciliation"],
                client_order_lookup=capabilities_raw["client_order_lookup"],
                execution_finality=capabilities_raw["execution_finality"],
                reduce_only=capabilities_raw["reduce_only"],
                protective_orders=capabilities_raw["protective_orders"],
                partial_fill_protection=capabilities_raw["partial_fill_protection"],
            )
            if any(not isinstance(item, Mapping) for item in (*credentials_raw, *instruments_raw)):
                raise ValueError("broker profile entries must be mappings")
            if any(set(item) != {"field", "env_var"} for item in credentials_raw) or any(
                not {
                    "symbol",
                    "provider_symbol",
                    "price_tick",
                    "provider_quantity_per_lot",
                }.issubset(item)
                for item in instruments_raw
            ):
                raise ValueError("broker profile entries contain unsupported fields")
            return cls(
                profile_id=_required_text(values, "profile_id"),
                provider_id=_required_text(values, "provider_id"),
                account_class=ProviderAccountClass(_required_text(values, "account_class")),
                environment=ProviderEnvironment(_required_text(values, "environment")),
                scope=BrokerScope(
                    _required_text(values, "provider_id"), _required_text(values, "account_id")
                ),
                api_version=_required_text(values, "api_version"),
                adapter_version=_required_text(values, "adapter_version"),
                routing_realm=_required_text(values, "routing_realm"),
                instrument_map_revision=_required_text(values, "instrument_map_revision"),
                firm_id=(
                    None if values.get("firm_id") is None else _required_text(values, "firm_id")
                ),
                program_id=(
                    None
                    if values.get("program_id") is None
                    else _required_text(values, "program_id")
                ),
                jurisdiction=(
                    None
                    if values.get("jurisdiction") is None
                    else _required_text(values, "jurisdiction")
                ),
                platform=(
                    None if values.get("platform") is None else _required_text(values, "platform")
                ),
                credential_refs=tuple(
                    CredentialRef(_required_text(item, "field"), _required_text(item, "env_var"))
                    for item in credentials_raw
                ),
                instruments=tuple(
                    InstrumentRoute(
                        _required_text(item, "symbol"),
                        _required_text(item, "provider_symbol"),
                        _required_decimal(item, "price_tick"),
                        _required_decimal(item, "provider_quantity_per_lot"),
                        (
                            None
                            if item.get("provider_quantity_step") is None
                            else _required_decimal(item, "provider_quantity_step")
                        ),
                        (
                            None
                            if item.get("provider_min_quantity") is None
                            else _required_decimal(item, "provider_min_quantity")
                        ),
                        (
                            None
                            if item.get("provider_exchange") is None
                            else _required_text(item, "provider_exchange")
                        ),
                        (
                            None
                            if item.get("provider_contract_id") is None
                            else _positive_integer(item, "provider_contract_id")
                        ),
                    )
                    for item in instruments_raw
                ),
                capabilities=capabilities,
                enabled=_boolean(values, "enabled"),
                policy_profile_id=(
                    None
                    if values.get("policy_profile_id") is None
                    else _required_text(values, "policy_profile_id")
                ),
                provider_conformance_sha256=(
                    None
                    if values.get("provider_conformance_sha256") is None
                    else _required_text(values, "provider_conformance_sha256")
                ),
                account_certification_sha256=(
                    None
                    if values.get("account_certification_sha256") is None
                    else _required_text(values, "account_certification_sha256")
                ),
                market_data_entitlement_verified=_boolean(
                    values, "market_data_entitlement_verified"
                ),
                order_api_entitlement_verified=_boolean(values, "order_api_entitlement_verified"),
                capability_evidence_sha256=(
                    None
                    if values.get("capability_evidence_sha256") is None
                    else _required_text(values, "capability_evidence_sha256")
                ),
                provider_settings=tuple(provider_settings_raw.items()),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid broker profile fields") from exc

    def provider_setting(self, name: str) -> str | None:
        """Return one non-secret provider-specific setting by its canonical key.

        Args:
            name: Configuration setting or field name.

        Returns:
            Result value (str | None).
        """
        return dict(self.provider_settings).get(name)


BrokerAdapterFactory: TypeAlias = Callable[[BrokerProfile, Mapping[str, str]], BrokerAdapter]


class BrokerProviderRegistry:
    """Resolve each profile to its exact registered provider factory."""

    def __init__(
        self,
        cfd_policy_check: Callable[[BrokerProfile], None] | None = None,
        profile_evidence_check: Callable[[BrokerProfile], None] | None = None,
    ) -> None:
        """Start with no implicit provider or fallback registrations.

        Args:
            cfd_policy_check: Optional exact policy verifier required for CFD accounts.
            profile_evidence_check: Optional account/provider evidence verifier.
        """
        self._factories: dict[str, BrokerAdapterFactory] = {}
        self._cfd_policy_check = cfd_policy_check
        self._profile_evidence_check = profile_evidence_check

    def register(self, provider_id: ProviderKind | str, factory: BrokerAdapterFactory) -> None:
        """Register one provider factory under an exact provider identifier.

        Args:
            provider_id: Provider key used by account profiles.
            factory: Factory that constructs the provider-specific transport adapter.

        Raises:
            ValueError: If the identifier or factory is invalid, or the provider is already
                registered.
        """
        key = str(provider_id)
        if not key.strip() or key in self._factories or not callable(factory):
            raise ValueError("provider key and factory must be valid and registered once")
        self._factories[key] = factory

    def build(
        self, profile: BrokerProfile, resolve_secret: Callable[[str], str]
    ) -> ScopedBrokerAdapter:
        """Build the exact enabled provider/account adapter with referenced secrets.

        Args:
            profile: Validated profile for one exact account.
            resolve_secret: Resolver from environment-variable reference to secret value.

        Returns:
            Adapter enforcing the profile's account identity, symbol map, and capabilities.

        Raises:
            BrokerError: If the profile is disabled, provider is unregistered, or credentials fail.
        """
        if not profile.enabled:
            raise BrokerError(f"broker profile {profile.profile_id!r} is disabled")
        if profile.account_class is ProviderAccountClass.CFD:
            if self._cfd_policy_check is None:
                raise BrokerError("CFD broker profiles require an active versioned policy check")
            try:
                self._cfd_policy_check(profile)
            except Exception:
                raise BrokerError(
                    "CFD broker profile policy is not active for this account"
                ) from None
        if self._profile_evidence_check is None:
            raise BrokerError("broker profile requires an external evidence verifier")
        try:
            self._profile_evidence_check(profile)
        except Exception:
            raise BrokerError("broker profile certification evidence is not verified") from None
        factory = self._factories.get(profile.provider_id)
        if factory is None:
            raise BrokerError(f"no adapter registered for provider {profile.provider_id!r}")
        credentials: dict[str, str] = {}
        try:
            for reference in profile.credential_refs:
                secret = resolve_secret(reference.env_var)
                if not isinstance(secret, str) or not secret:
                    raise ValueError("empty provider secret")
                credentials[reference.field] = secret
            adapter = factory(profile, credentials)
        except Exception:
            raise BrokerError("provider adapter could not be constructed") from None
        return ScopedBrokerAdapter(profile, adapter)


def broker_profile_from_config(
    config: Mapping[str, object], profile_id: str | None = None
) -> BrokerProfile:
    """Resolve one exact profile from canonical configuration.

    Args:
        config: Resolved application configuration.
        profile_id: Explicit name under ``broker_providers.profiles``. When omitted,
            ``default_profile_id`` must name one profile.

    Returns:
        Validated account profile with no secret values loaded.

    Raises:
        ValueError: If the profile is absent or malformed.
    """
    providers = config.get("broker_providers")
    if not isinstance(providers, Mapping):
        raise ValueError("broker_providers configuration is missing")
    profiles = providers.get("profiles")
    if not isinstance(profiles, Mapping):
        raise ValueError("broker_providers.profiles must be a mapping")
    selected_id = providers.get("default_profile_id") if profile_id is None else profile_id
    if not isinstance(selected_id, str) or not selected_id.strip():
        raise ValueError("broker profile selection is not configured")
    raw_profile = profiles.get(selected_id)
    if not isinstance(raw_profile, Mapping):
        raise ValueError(f"broker profile {selected_id!r} is not configured")
    profile = BrokerProfile.from_mapping(raw_profile)
    if profile.profile_id != selected_id:
        raise ValueError("broker profile mapping key differs from profile_id")
    return profile


class ScopedBrokerAdapter:
    """Enforce provider account identity, instrument routes, and declared capabilities."""

    def __init__(self, profile: BrokerProfile, adapter: BrokerAdapter) -> None:
        """Bind a broker adapter to one validated provider account.

        Args:
            profile: Exact account profile the adapter is allowed to represent.
            adapter: Provider-specific broker implementation.
        """
        if not profile.enabled:
            raise BrokerError(f"broker profile {profile.profile_id!r} is disabled")
        required_methods = (
            "submit",
            "cancel",
            "poll_quotes",
            "poll_reports",
            "poll_executions",
            "positions",
            "account",
            "heartbeat_ns",
        )
        if any(not callable(getattr(adapter, name, None)) for name in required_methods):
            raise BrokerError("provider adapter does not implement the broker contract")
        candidate_kinds: object = getattr(adapter, "supported_order_kinds", frozenset())
        if not isinstance(candidate_kinds, (set, frozenset)):
            raise BrokerError("provider profile declares unsupported order kinds")
        supported_kinds = cast(set[OrderKind] | frozenset[OrderKind], candidate_kinds)
        if not profile.capabilities.order_kinds <= supported_kinds:
            raise BrokerError("provider profile declares unsupported order kinds")
        capability_attributes = (
            ("quotes", "supports_quotes"),
            ("reconciliation", "supports_reconciliation"),
            ("execution_finality", "supports_execution_finality"),
            ("reduce_only", "supports_reduce_only"),
            ("protective_orders", "supports_protection"),
            ("partial_fill_protection", "supports_partial_fill_protection"),
        )
        for profile_capability, adapter_attribute in capability_attributes:
            if (
                getattr(profile.capabilities, profile_capability)
                and getattr(adapter, adapter_attribute, False) is not True
            ):
                raise BrokerError(
                    f"provider profile declares unsupported {profile_capability} capability"
                )
        if profile.capabilities.client_order_lookup and not callable(
            getattr(adapter, "lookup_client_order", None)
        ):
            raise BrokerError("provider profile declares unsupported client-order lookup")
        self.profile = profile
        self._adapter = adapter
        self._to_provider = {item.symbol: item.provider_symbol for item in profile.instruments}
        self._to_runtime = {item.provider_symbol: item.symbol for item in profile.instruments}
        self._request_times_ns: deque[int] = deque()
        self._request_lock = threading.Lock()

    def submit(self, intent: OrderIntent) -> str:
        """Route one intent after enforcing scope, instrument, order kind, and protection.

        Args:
            intent: Runtime-symbol order intent scoped to this account profile.

        Returns:
            The provider-assigned order identifier.
        """
        self._admit_request()
        if intent.scope != self.profile.scope:
            raise BrokerError("intent broker scope differs from bound profile")
        provider_symbol = self._to_provider.get(intent.symbol)
        if provider_symbol is None:
            raise BrokerError("intent symbol is not configured in the broker profile")
        if intent.kind not in self.profile.capabilities.order_kinds:
            raise BrokerError(f"provider profile does not support {intent.kind.value} orders")
        if intent.protective and not self.profile.capabilities.protective_orders:
            raise BrokerError("provider profile does not support protective orders")
        if intent.protective and not self.profile.capabilities.partial_fill_protection:
            raise BrokerError("provider profile does not cover protection for partial fills")
        if intent.reduce_only and not self.profile.capabilities.reduce_only:
            raise BrokerError("provider profile does not support reduce-only orders")
        if type(intent.reduce_only) is not bool:
            raise BrokerError("order reduce-only flag is malformed")
        broker_order_id = self._adapter.submit(replace(intent, symbol=provider_symbol))
        if not isinstance(broker_order_id, str) or not broker_order_id:
            raise BrokerError("provider returned an empty broker order identifier")
        return broker_order_id

    def cancel(self, broker_order_id: str) -> None:
        """Cancel an order through the selected account adapter.

        Args:
            broker_order_id: Provider order identifier previously returned by submit.
        """
        self._admit_request()
        self._adapter.cancel(broker_order_id)

    def poll_quotes(self) -> list[MarketQuote]:
        """Read quotes and convert provider symbols to configured runtime symbols.

        Returns:
            Quotes mapped to canonical runtime instrument names.
        """
        self._admit_request()
        if not self.profile.capabilities.quotes:
            raise BrokerError("provider profile does not support quotes")
        rows = self._adapter.poll_quotes()
        if not isinstance(rows, list) or any(not isinstance(row, MarketQuote) for row in rows):
            raise BrokerError("provider returned malformed quote rows")
        return [replace(row, symbol=self._runtime_symbol(row.symbol)) for row in rows]

    def poll_reports(self) -> list[BrokerOrderReport]:
        """Read order reports after checking every report belongs to this account.

        Returns:
            Account-scoped normalized order reports.
        """
        self._admit_request()
        rows = self._adapter.poll_reports()
        self._check_scope(rows, BrokerOrderReport)
        return rows

    def lookup_client_order(self, client_order_id: str) -> BrokerOrderReport | None:
        """Resolve one idempotency key only when the exact driver declares support.

        Args:
            client_order_id: Stable idempotency key assigned before submission.

        Returns:
            The matching account-scoped report, or ``None`` when not found.
        """
        self._admit_request()
        if not self.profile.capabilities.client_order_lookup:
            raise BrokerError("provider profile does not support client-order lookup")
        if not isinstance(client_order_id, str) or not client_order_id.strip():
            raise BrokerError("client-order lookup requires a nonempty identifier")
        lookup = getattr(self._adapter, "lookup_client_order", None)
        if not callable(lookup):
            raise BrokerError("provider adapter does not implement client-order lookup")
        row = lookup(client_order_id)
        if row is not None:
            if not isinstance(row, BrokerOrderReport):
                raise BrokerError("provider returned a malformed client-order lookup")
            self._check_scope((row,), BrokerOrderReport)
            if row.client_order_id != client_order_id:
                raise BrokerError("provider returned a different client-order identity")
        return cast(BrokerOrderReport | None, row)

    def poll_executions(self) -> list[Execution]:
        """Read fills and convert mapped provider symbols to runtime symbols.

        Returns:
            Account-scoped execution rows with runtime instrument names.
        """
        self._admit_request()
        rows = self._adapter.poll_executions()
        self._check_scope(rows, Execution)
        return [
            replace(row, symbol=self._runtime_symbol(row.symbol)) if row.symbol is not None else row
            for row in rows
        ]

    def positions(self) -> list[PositionSnapshot]:
        """Read positions after enforcing scope and instrument identity.

        Returns:
            Current positions mapped to runtime instrument names.
        """
        self._admit_request()
        rows = self._adapter.positions()
        self._check_scope(rows, PositionSnapshot)
        return [replace(row, symbol=self._runtime_symbol(row.symbol)) for row in rows]

    def account(self) -> AccountSnapshot:
        """Read account values only from the profile's exact broker scope.

        Returns:
            The normalized account snapshot for the configured scope.
        """
        self._admit_request()
        account = self._adapter.account()
        self._check_scope((account,), AccountSnapshot)
        return account

    def heartbeat_ns(self) -> int:
        """Return the provider heartbeat timestamp after validating its type and range.

        Returns:
            Last successful provider receive timestamp in UTC nanoseconds.
        """
        heartbeat = self._adapter.heartbeat_ns()
        if type(heartbeat) is not int or heartbeat < 0:
            raise BrokerError("provider heartbeat timestamp is malformed")
        return heartbeat

    def reconciliation_snapshot(self, history_from_ns: int, as_of_ns: int) -> BrokerSnapshot:
        """Require an explicit complete account-scoped snapshot from the provider adapter.

        Args:
            history_from_ns: Inclusive beginning of the execution-history interval in UTC ns.
            as_of_ns: Snapshot cutoff time in UTC nanoseconds.

        Returns:
            Validated account, position, order, and execution evidence.
        """
        self._admit_request()
        if not self.profile.capabilities.reconciliation:
            raise BrokerError("provider profile does not support reconciliation snapshots")
        request = getattr(self._adapter, "reconciliation_snapshot", None)
        if not callable(request):
            raise BrokerError("provider adapter does not implement reconciliation snapshots")
        snapshot = request(history_from_ns, as_of_ns)
        if not isinstance(snapshot, BrokerSnapshot):
            raise BrokerError("provider adapter returned a malformed reconciliation snapshot")
        errors = snapshot.coverage_errors(self.profile.scope, history_from_ns)
        if self.profile.capabilities.execution_finality and (
            type(snapshot.execution_final_through_ns) is not int
            or snapshot.execution_final_through_ns < as_of_ns
        ):
            errors.append("execution_finality_not_through_snapshot")
        if self.profile.capabilities.protective_orders and not snapshot.protection_verified:
            errors.append("protective_coverage_unverified")
        if (
            errors
            or snapshot.scope != self.profile.scope
            or snapshot.history_from_ns != history_from_ns
            or snapshot.as_of_ns != as_of_ns
        ):
            raise BrokerError("provider reconciliation snapshot is invalid: " + ",".join(errors))
        return replace(
            snapshot,
            positions=tuple(
                replace(row, symbol=self._runtime_symbol(row.symbol)) for row in snapshot.positions
            ),
            executions=tuple(
                replace(row, symbol=self._runtime_symbol(row.symbol))
                if row.symbol is not None
                else row
                for row in snapshot.executions
            ),
        )

    def close(self) -> None:
        """Close the provider adapter when its implementation exposes lifecycle cleanup."""
        close = getattr(self._adapter, "close", None)
        if callable(close):
            close()

    def _runtime_symbol(self, provider_symbol: str) -> str:
        """Resolve one provider symbol without guessing an unmapped instrument.

        Args:
            provider_symbol: Exact instrument identifier returned by the adapter.

        Returns:
            The profile's canonical runtime symbol.
        """
        symbol = self._to_runtime.get(provider_symbol)
        if symbol is None:
            raise BrokerError("provider returned a symbol absent from the broker profile")
        return symbol

    def _admit_request(self) -> None:
        """Apply the exact profile's nonblocking rolling one-second request limit."""
        now_ns = time.monotonic_ns()
        with self._request_lock:
            while self._request_times_ns and now_ns - self._request_times_ns[0] >= 1_000_000_000:
                self._request_times_ns.popleft()
            if len(self._request_times_ns) >= self.profile.capabilities.request_limit_per_second:
                raise BrokerError("provider request rate limit exceeded")
            self._request_times_ns.append(now_ns)

    def _check_scope(self, rows: object, row_type: type[object]) -> None:
        """Require every normalized account-bearing row to match the bound scope.

        Args:
            rows: Provider response expected to be a list or tuple of normalized rows.
            row_type: Required normalized contract type for every row.
        """
        if not isinstance(rows, (tuple, list)) or any(
            not isinstance(row, row_type) or getattr(row, "scope", None) != self.profile.scope
            for row in rows
        ):
            raise BrokerError("provider returned data outside the bound account scope")
