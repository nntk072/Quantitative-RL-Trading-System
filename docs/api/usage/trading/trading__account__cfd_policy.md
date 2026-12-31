# Trading · `account.cfd_policy`

This page contains 12 public callable records owned by `trading.account.cfd_policy`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `AutomationPermission`

**Kind:** class · **Status:** stable · **Owner:** `trading.account.cfd_policy`

**Purpose:** Firm's reviewed allowance for automated strategy use.

**Exact API:** {py:obj}`trading.account.cfd_policy.AutomationPermission` · **Source:** [trading/account/cfd_policy.py:25](../../../../trading/account/cfd_policy.py#L25)

**Observed usage:**

1. [production caller: `from_mapping`](../../../../trading/account/cfd_policy.py#L185)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                daily_reset_time=(
                    None
                    if values.get("daily_reset_time") is None
                    else _required_text(values, "daily_reset_time")
                ),
                automation_permission=AutomationPermission(
                    str(values.get("automation_permission", "unknown"))
                ),
                automation_conditions=tuple(str(item) for item in conditions),
                max_server_requests_per_day=values.get("max_server_requests_per_day"),  # type: ignore[arg-type]
                schema_version=str(values.get("schema_version", "cfd-firm-policy-v1")),
            )
        except (KeyError, TypeError, ValueError) as exc:
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `CfdAccountView`

**Kind:** class · **Status:** stable · **Owner:** `trading.account.cfd_policy`

**Purpose:** Fresh reconciled CFD state bound to an exact account and policy revision.

**Exact API:** {py:obj}`trading.account.cfd_policy.CfdAccountView` · **Source:** [trading/account/cfd_policy.py:416](../../../../trading/account/cfd_policy.py#L416)

**Observed usage:**

1. [test fixture: `test_cfd_loss_floors_round_up_to_the_conservative_cent`](../../../../tests/unit/trading/test_cfd_policy_profiles.py#L130)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_cfd_loss_floors_round_up_to_the_conservative_cent() -> None:
    policy = _approved_profile()
    state = CfdAccountView(
        account_id="account-1",
        policy_id=policy.policy_id,
        observed_at_ns=200,
        state_cursor=1,
        balance_cents=101,
        equity_cents=101,
        daily_reset_session_id="1970-01-01",
        daily_balance_anchor_cents=101,
        daily_equity_anchor_cents=101,
        maximum_balance_anchor_cents=101,
        maximum_equity_anchor_cents=101,
    )

    assert cfd_loss_floors(policy, state) == (96, 91)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `CfdFirmPolicyProfile`

**Kind:** class · **Status:** stable · **Owner:** `trading.account.cfd_policy`

**Purpose:** Store exact firm-program constraints with their source and review interval.

**Exact API:** {py:obj}`trading.account.cfd_policy.CfdFirmPolicyProfile` · **Source:** [trading/account/cfd_policy.py:53](../../../../trading/account/cfd_policy.py#L53)

**Observed usage:**

1. [test fixture: `_approved_profile`](../../../../tests/unit/trading/test_cfd_policy_profiles.py#L43)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "daily_reset_timezone": "Europe/Prague",
        "daily_reset_time": "00:00",
        "automation_permission": AutomationPermission.ALLOWED,
    }
    values.update(overrides)
    return CfdFirmPolicyProfile(**values)  # type: ignore[arg-type]
```

2. [test fixture: `test_policy_registry_rejects_draft_and_expired_profiles`](../../../../tests/unit/trading/test_cfd_policy_profiles.py#L75)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_policy_registry_rejects_draft_and_expired_profiles() -> None:
    registry = CfdPolicyRegistry()
    draft = CfdFirmPolicyProfile("the5ers-draft", "the5ers", 1)
    registry.register(draft)
    with pytest.raises(ValueError, match="exact firm account"):
        registry.require_effective(
            draft.policy_id,
            firm_id="the5ers",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `CfdPolicyRegistry`

**Kind:** class · **Status:** stable · **Owner:** `trading.account.cfd_policy`

**Purpose:** Resolve one exact, reviewed firm-program profile without fallback.

**Exact API:** {py:obj}`trading.account.cfd_policy.CfdPolicyRegistry` · **Source:** [trading/account/cfd_policy.py:338](../../../../trading/account/cfd_policy.py#L338)

**Observed usage:**

1. [test fixture: `test_policy_registry_requires_exact_firm_program_jurisdiction_and_platform`](../../../../tests/unit/trading/test_cfd_policy_profiles.py#L47)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_policy_registry_requires_exact_firm_program_jurisdiction_and_platform() -> None:
    registry = CfdPolicyRegistry()
    policy = _approved_profile()
    registry.register(policy)

    assert (
        registry.require_effective(
# … caller assertions omitted …
```

2. [test fixture: `test_policy_registry_rejects_draft_and_expired_profiles`](../../../../tests/unit/trading/test_cfd_policy_profiles.py#L74)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_policy_registry_rejects_draft_and_expired_profiles() -> None:
    registry = CfdPolicyRegistry()
    draft = CfdFirmPolicyProfile("the5ers-draft", "the5ers", 1)
    registry.register(draft)
    with pytest.raises(ValueError, match="exact firm account"):
        registry.require_effective(
            draft.policy_id,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `CfdPolicyState`

**Kind:** class · **Status:** stable · **Owner:** `trading.account.cfd_policy`

**Purpose:** Lifecycle state of a firm rule profile.

**Exact API:** {py:obj}`trading.account.cfd_policy.CfdPolicyState` · **Source:** [trading/account/cfd_policy.py:17](../../../../trading/account/cfd_policy.py#L17)

**Observed usage:**

1. [production caller: `from_mapping`](../../../../trading/account/cfd_policy.py#L128)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                raise ValueError("automation_conditions must be a list")
            return cls(
                policy_id=_required_text(values, "policy_id"),
                firm_id=_required_text(values, "firm_id"),
                version=values["version"],  # type: ignore[arg-type]
                state=CfdPolicyState(str(values.get("state", "draft"))),
                program_id=(
                    None
                    if values.get("program_id") is None
                    else _required_text(values, "program_id")
                ),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `cfd_loss_floors`

**Kind:** function · **Status:** stable · **Owner:** `trading.account.cfd_policy`

**Purpose:** Calculate strict daily and maximum equity floors in integer cents.

**Exact API:** {py:obj}`trading.account.cfd_policy.cfd_loss_floors` · **Source:** [trading/account/cfd_policy.py:471](../../../../trading/account/cfd_policy.py#L471)

**Inputs and outputs:**

- **Args:**

  ```text
  policy: Approved policy containing loss fractions, basis, and reset schedule.
  state: Account snapshot with balance/equity anchors for the active reset session.
  ```

- **Returns:**

  ```text
  Daily and maximum loss floors in integer cents.
  ```

**Observed usage:**

1. [test fixture: `test_cfd_loss_floors_round_up_to_the_conservative_cent`](../../../../tests/unit/trading/test_cfd_policy_profiles.py#L144)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        daily_equity_anchor_cents=101,
        maximum_balance_anchor_cents=101,
        maximum_equity_anchor_cents=101,
    )

    assert cfd_loss_floors(policy, state) == (96, 91)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `CfdFirmPolicyProfile.from_mapping`

**Kind:** method · **Status:** stable · **Owner:** `trading.account.cfd_policy`

**Purpose:** Parse one versioned policy from canonical YAML configuration.

**Exact API:** {py:obj}`trading.account.cfd_policy.CfdFirmPolicyProfile.from_mapping` · **Source:** [trading/account/cfd_policy.py:85](../../../../trading/account/cfd_policy.py#L85)

**Inputs and outputs:**

- **Args:**

  ```text
  values: Policy fields from ``broker_providers.cfd_policy_profiles``.
  ```

- **Returns:**

  ```text
  Validated immutable policy profile.
  ```

**Observed usage:**

1. [test fixture: `test_default_config_registers_three_disabled_draft_firm_profiles`](../../../../tests/unit/trading/test_cfd_policy_profiles.py#L156)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert isinstance(raw, dict)
    registry = CfdPolicyRegistry.from_mapping(cast(dict[str, object], raw))
    assert set(raw) == {"ftmo", "the5ers", "fundingpips"}
    for values in raw.values():
        assert isinstance(values, dict)
        policy = CfdFirmPolicyProfile.from_mapping(values)
        assert policy.state is CfdPolicyState.DRAFT
        with pytest.raises(ValueError):
            registry.require_effective(
                policy.policy_id,
                firm_id=policy.firm_id,
# … caller assertions omitted …
```

2. [production caller: `inspect_risk_parity`](../../../../qrl/studio/governance.py#L1562)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    profiles = OmegaConf.select(cfg, "broker_providers.cfd_policy_profiles", default={})
    if not isinstance(profiles, Mapping):
        raise ValueError("invalid CFD policy profiles")
    profile_status = []
    for raw in profiles.values():
        profile = CfdFirmPolicyProfile.from_mapping(dict(raw))
        profile_status.append(
            {
                "policy_id": profile.policy_id,
                "firm_id": profile.firm_id,
                "state": str(profile.state),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `CfdFirmPolicyProfile.identity_sha256`

**Kind:** method · **Status:** stable · **Owner:** `trading.account.cfd_policy`

**Purpose:** Return a canonical digest binding every policy and evidence field.

**Exact API:** {py:obj}`trading.account.cfd_policy.CfdFirmPolicyProfile.identity_sha256` · **Source:** [trading/account/cfd_policy.py:316](../../../../trading/account/cfd_policy.py#L316)

**Inputs and outputs:**

- **Returns:**

  ```text
  Lowercase SHA-256 digest of the complete policy profile.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CfdFirmPolicyProfile(...)
value = instance.identity_sha256
```

**Lifecycle context:** This callable participates in `CfdFirmPolicyProfile`: Store exact firm-program constraints with their source and review interval. Related public lifecycle methods: {py:obj}`trading.account.cfd_policy.CfdFirmPolicyProfile.from_mapping`, {py:obj}`trading.account.cfd_policy.CfdFirmPolicyProfile.is_effective_at`, {py:obj}`trading.account.cfd_policy.CfdFirmPolicyProfile.identity_sha256`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `CfdFirmPolicyProfile.is_effective_at`

**Kind:** method · **Status:** stable · **Owner:** `trading.account.cfd_policy`

**Purpose:** Return whether approved evidence covers a timestamp.

**Exact API:** {py:obj}`trading.account.cfd_policy.CfdFirmPolicyProfile.is_effective_at` · **Source:** [trading/account/cfd_policy.py:296](../../../../trading/account/cfd_policy.py#L296)

**Inputs and outputs:**

- **Args:**

  ```text
  now_ns: UTC time in nanoseconds.
  ```

- **Returns:**

  ```text
  True when this profile is approved and its reviewed interval is current.
  ```

**Observed usage:**

1. [test fixture: `test_policy_without_unconditional_automation_permission_is_not_effective`](../../../../tests/unit/trading/test_cfd_policy_profiles.py#L125)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_policy_without_unconditional_automation_permission_is_not_effective(
    permission: AutomationPermission,
) -> None:
    conditions = ("reviewed condition",) if permission is AutomationPermission.CONDITIONAL else ()
    policy = _approved_profile(
        automation_permission=permission,
        automation_conditions=conditions,
    )

    assert not policy.is_effective_at(200)
```

2. [production caller: `require_effective`](../../../../trading/account/cfd_policy.py#L409)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def require_effective(
    self,
    policy_id: str,
    *,
    firm_id: str,
    program_id: str,
    jurisdiction: str,
    platform: str,
    now_ns: int,
) -> CfdFirmPolicyProfile:
    profile = self._profiles.get(policy_id)
    if profile is None:
        raise ValueError("CFD policy profile is not registered")
    if (
        profile.firm_id != firm_id
        or profile.program_id != program_id
        or profile.jurisdiction != jurisdiction
        or profile.platform != platform
        or not profile.is_effective_at(now_ns)
    ):
        raise ValueError("CFD policy is not effective for this exact firm account")
    return profile
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `CfdPolicyRegistry.from_mapping`

**Kind:** method · **Status:** stable · **Owner:** `trading.account.cfd_policy`

**Purpose:** Build a registry from the named firm policies in resolved config.

**Exact API:** {py:obj}`trading.account.cfd_policy.CfdPolicyRegistry.from_mapping` · **Source:** [trading/account/cfd_policy.py:346](../../../../trading/account/cfd_policy.py#L346)

**Inputs and outputs:**

- **Args:**

  ```text
  values: Policy entries keyed by firm or profile name.
  ```

- **Returns:**

  ```text
  Registry containing each explicitly configured profile.
  ```

**Observed usage:**

1. [test fixture: `test_default_config_registers_three_disabled_draft_firm_profiles`](../../../../tests/unit/trading/test_cfd_policy_profiles.py#L152)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_default_config_registers_three_disabled_draft_firm_profiles() -> None:
    root = Path(__file__).resolve().parents[3]
    config = OmegaConf.load(root / "config/base/default.yaml")
    raw = OmegaConf.to_container(config.broker_providers.cfd_policy_profiles, resolve=True)
    assert isinstance(raw, dict)
    registry = CfdPolicyRegistry.from_mapping(cast(dict[str, object], raw))
    assert set(raw) == {"ftmo", "the5ers", "fundingpips"}
    for values in raw.values():
        assert isinstance(values, dict)
        policy = CfdFirmPolicyProfile.from_mapping(values)
        assert policy.state is CfdPolicyState.DRAFT
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `CfdPolicyRegistry.register`

**Kind:** method · **Status:** stable · **Owner:** `trading.account.cfd_policy`

**Purpose:** Register a unique policy ID.

**Exact API:** {py:obj}`trading.account.cfd_policy.CfdPolicyRegistry.register` · **Source:** [trading/account/cfd_policy.py:362](../../../../trading/account/cfd_policy.py#L362)

**Inputs and outputs:**

- **Args:**

  ```text
  profile: Versioned profile to register.
  ```

- **Raises:**

  ```text
  ValueError: If the policy ID is already registered.
  ```

**Observed usage:**

1. [test fixture: `test_policy_registry_requires_exact_firm_program_jurisdiction_and_platform`](../../../../tests/unit/trading/test_cfd_policy_profiles.py#L49)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_policy_registry_requires_exact_firm_program_jurisdiction_and_platform() -> None:
    registry = CfdPolicyRegistry()
    policy = _approved_profile()
    registry.register(policy)

    assert (
        registry.require_effective(
            policy.policy_id,
            firm_id="ftmo",
# … caller assertions omitted …
```

2. [test fixture: `test_policy_registry_rejects_draft_and_expired_profiles`](../../../../tests/unit/trading/test_cfd_policy_profiles.py#L76)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_policy_registry_rejects_draft_and_expired_profiles() -> None:
    registry = CfdPolicyRegistry()
    draft = CfdFirmPolicyProfile("the5ers-draft", "the5ers", 1)
    registry.register(draft)
    with pytest.raises(ValueError, match="exact firm account"):
        registry.require_effective(
            draft.policy_id,
            firm_id="the5ers",
            program_id="bootcamp",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `CfdPolicyRegistry.require_effective`

**Kind:** method · **Status:** stable · **Owner:** `trading.account.cfd_policy`

**Purpose:** Return the exact active profile or fail closed.

**Exact API:** {py:obj}`trading.account.cfd_policy.CfdPolicyRegistry.require_effective` · **Source:** [trading/account/cfd_policy.py:375](../../../../trading/account/cfd_policy.py#L375)

**Inputs and outputs:**

- **Args:**

  ```text
  policy_id: Versioned policy ID from the broker profile.
  firm_id: Exact firm identity from the broker profile.
  program_id: Exact challenge or funded program identifier.
  jurisdiction: Account jurisdiction.
  platform: Provider platform selected for the account.
  now_ns: UTC time in nanoseconds.
  ```

- **Returns:**

  ```text
  Exact policy profile validated for the requested account.
  ```

- **Raises:**

  ```text
  ValueError: If evidence is missing, mismatched, draft, retired or expired.
  ```

**Observed usage:**

1. [test fixture: `test_policy_registry_requires_exact_firm_program_jurisdiction_and_platform`](../../../../tests/unit/trading/test_cfd_policy_profiles.py#L52)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    registry = CfdPolicyRegistry()
    policy = _approved_profile()
    registry.register(policy)

    assert (
        registry.require_effective(
            policy.policy_id,
            firm_id="ftmo",
            program_id="challenge-2step",
            jurisdiction="EEA",
            platform="mt5",
            now_ns=200,
        )
        == policy
    )
    with pytest.raises(ValueError, match="exact firm account"):
        registry.require_effective(
            policy.policy_id,
# … caller assertions omitted …
```

2. [test fixture: `test_policy_registry_rejects_draft_and_expired_profiles`](../../../../tests/unit/trading/test_cfd_policy_profiles.py#L78)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_policy_registry_rejects_draft_and_expired_profiles() -> None:
    registry = CfdPolicyRegistry()
    draft = CfdFirmPolicyProfile("the5ers-draft", "the5ers", 1)
    registry.register(draft)
    with pytest.raises(ValueError, match="exact firm account"):
        registry.require_effective(
            draft.policy_id,
            firm_id="the5ers",
            program_id="bootcamp",
            jurisdiction="EEA",
            platform="mt5",
            now_ns=200,
        )

    expired = _approved_profile(policy_id="fundingpips-expired", firm_id="fundingpips")
    registry.register(expired)
    with pytest.raises(ValueError, match="exact firm account"):
        registry.require_effective(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
