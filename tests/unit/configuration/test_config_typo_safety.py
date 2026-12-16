"""Configuration loading typo-safety tests ."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from omegaconf import OmegaConf

from configuration import configuration_loader, load_config, merge_config_overlay

_ROOT = Path(__file__).resolve().parents[3]
_CONFIG_OVERLAYS = (
    Path("config/strategies/po3_ifvg.yaml"),
    Path("config/strategies/distribution.yaml"),
    *tuple(path.relative_to(_ROOT) for path in sorted((_ROOT / "config/features").rglob("*.yaml"))),
)


def test_typoed_override_raises() -> None:
    """A typo like ``ppo.leraning_rate`` must raise instead of silently
    creating a stray config key that `build_agent` ignores.
    """
    with pytest.raises(ValueError, match="does not exist in default.yaml"):
        load_config(["ppo.leraning_rate=1e-4"])


def test_override_rejects_a_non_mapping_root_config() -> None:
    with pytest.raises(ValueError, match="roots must be mappings"):
        configuration_loader.apply_overrides(OmegaConf.create(["not", "a", "mapping"]), [])  # type: ignore[arg-type]


def test_override_rejects_mapping_value_for_scalar_key() -> None:
    with pytest.raises(ValueError, match="must match an existing mapping"):
        load_config(["ppo.learning_rate={nested: 1}"])


def test_missing_section_raises() -> None:
    """A key under a non-existent section must also be rejected."""
    with pytest.raises(ValueError, match="does not exist"):
        load_config(["ppo2.learning_rate=1e-4"])


def test_correct_override_applies() -> None:
    """The real key still type-coerces and lands in the merged config."""
    cfg = load_config(["ppo.learning_rate=1e-4", "training.max_days=10"])
    assert cfg.ppo.learning_rate == 1e-4
    assert cfg.training.max_days == 10


def test_flat_list_override_parses_and_uses_the_configured_list_type() -> None:
    cfg = load_config(["features.ema_periods=[9,21,50,200]"])

    assert cfg.features.ema_periods == [9, 21, 50, 200]


@pytest.mark.parametrize(
    "override",
    [
        "features.ema_periods=[[9,21],50]",
        "features.ema_periods=[9,'50']",
        "features.ema_periods=[9,NaN]",
    ],
)
def test_list_override_rejects_nested_or_non_finite_values(override: str) -> None:
    with pytest.raises(ValueError):
        load_config([override])


@pytest.mark.parametrize("override", ["ppo.learning_rate", "=1e-4", "   =1e-4"])
def test_malformed_override_without_key_or_equals_raises(override: str) -> None:
    with pytest.raises(ValueError):
        load_config([override])


@pytest.mark.parametrize(
    "override",
    [
        "account.initial_balance=0",
        "account.leverage=-10",
        "costs.spread_us100=-0.1",
        "ftmo.soft_daily_loss_limit_pct=0.20",
        "ftmo.soft_max_loss_limit_initial_pct=0.25",
        "evaluation.periods_per_year=0",
    ],
)
def test_domain_invariants_reject_invalid_physical_or_ordered_values(override: str) -> None:
    with pytest.raises(ValueError, match="must be|must not exceed"):
        load_config([override])


@pytest.mark.parametrize(
    "override",
    [
        "ppo.learning_rate=NaN",
        "ppo.learning_rate=inf",
        "ppo.learning_rate=0",
        "ppo.gamma=NaN",
        "ppo.gamma=-0.01",
        "ppo.gamma=1.01",
        "ppo.gae_lambda=inf",
        "ppo.gae_lambda=-0.01",
        "ppo.gae_lambda=1.01",
        "sac.learning_rate=-1",
        "sac.gamma=NaN",
        "sac.gamma=1.01",
        "sac.tau=inf",
        "sac.tau=-0.01",
        "sac.tau=1.01",
    ],
)
def test_active_optimizer_overrides_reject_non_finite_or_out_of_domain_values(
    override: str,
) -> None:
    with pytest.raises(ValueError, match="must be"):
        load_config([override])


def test_active_optimizer_overrides_accept_domain_boundaries() -> None:
    cfg = load_config(
        [
            "ppo.learning_rate=0.0001",
            "ppo.gamma=0",
            "ppo.gae_lambda=1",
            "sac.learning_rate=0.0001",
            "sac.gamma=1",
            "sac.tau=0",
        ]
    )

    assert cfg.ppo.gamma == 0
    assert cfg.ppo.gae_lambda == 1
    assert cfg.sac.gamma == 1
    assert cfg.sac.tau == 0


def test_optimizer_yaml_overlay_rejects_non_finite_values(tmp_path: Path) -> None:
    overlay = tmp_path / "non_finite_optimizer.yaml"
    overlay.write_text("ppo:\n  gamma: .nan\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"ppo\.gamma must be finite"):
        load_config(config_path=overlay)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("ppo.learning_rate=fast", r"expected float at config\.ppo\.learning_rate"),
        ("env.n_envs=2.5", r"expected int at config\.env\.n_envs"),
        ("env.strategy_actions=1", r"expected bool at config\.env\.strategy_actions"),
    ],
)
def test_wrong_typed_known_override_is_rejected(override: str, message: str) -> None:
    """Known CLI leaves still have to match the effective configuration schema."""
    with pytest.raises(ValueError, match=message):
        load_config([override])


def test_interpolated_list_alias_uses_its_referenced_leaf_type() -> None:
    with pytest.raises(ValueError, match=r"expected list\[float\].*standard_deviation\.levels"):
        load_config(["evaluation.trade_idea_plots.standard_deviation.levels=invalid"])


def test_variant_config_merge_is_not_flagged() -> None:
    """Chain B/F variant fragments (features.* keys) load via config_path,
    *before* overrides, so overriding their keys must not raise.
    """
    overrides = ["features.include_po3=false", "ppo.batch_size=128"]
    cfg = load_config(overrides)  # no variant config needed: features.* is in default.yaml
    assert cfg.features.include_po3 is False
    assert cfg.ppo.batch_size == 128


def test_null_valued_leaf_override_is_allowed() -> None:
    """Explicit ``null`` leaves in default.yaml must remain overridable
    (they are present-day leaves, not typos).
    """
    cfg = load_config(
        ["training.max_days=14", "backtest.validation.take_profit_per_trade_usd=50.0"]
    )
    assert cfg.training.max_days == 14
    assert cfg.backtest.validation.take_profit_per_trade_usd == 50.0


def test_po3_ifvg_config_merges_and_sets_strategy() -> None:
    """The PO3/IFVG overlay enables its configured strategy features."""
    cfg = load_config(config_path="config/strategies/po3_ifvg.yaml")
    assert cfg.features.include_strategy_state is True
    assert cfg.env.strategy_actions is True
    assert cfg.strategy.name == "po3_ifvg"
    assert cfg.strategy.risk.sl_mode == "exact"
    assert "buyside_liquidity" in cfg.strategy.tp.allowed_targets
    assert cfg.strategy.reward.strategy_weight > 0


def test_idea2_config_merges_and_sets_strategy() -> None:
    """config/strategies/distribution.yaml selects the distribution strategy."""
    cfg = load_config(config_path="config/strategies/distribution.yaml")
    assert cfg.features.include_strategy_state is True
    assert cfg.env.strategy_actions is True
    assert cfg.strategy.name == "distribution"


@pytest.mark.parametrize("config_path", _CONFIG_OVERLAYS)
def test_supported_feature_and_strategy_overlays_match_default_schema(
    config_path: Path,
) -> None:
    """Every shared YAML overlay uses keys declared by the canonical defaults."""
    assert load_config(config_path=_ROOT / config_path) is not None


def test_default_strategy_is_po3_ifvg_with_actions_off() -> None:
    """The default config must keep baseline behaviour until opted in."""
    cfg = load_config()
    assert cfg.env.strategy_actions is False
    assert cfg.features.include_strategy_state is False


def test_default_config_declares_the_feature_cache_mode() -> None:
    cfg = load_config()

    assert cfg.data.feature_cache_mode == "read_write"


def test_unknown_nested_key_in_config_file_is_rejected(tmp_path) -> None:
    """Config-file overlays receive the same typo protection as CLI overrides."""
    overlay = tmp_path / "typo.yaml"
    overlay.write_text("env:\n  cooldwon_bars: 4\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"unknown keys at config\.env"):
        load_config(config_path=overlay)


def test_shared_overlay_merge_rejects_nested_typo() -> None:
    """Non-loader YAML merges must use the same recursive schema validation."""
    cfg = load_config()
    with pytest.raises(ValueError, match=r"unknown keys at config\.env"):
        merge_config_overlay(cfg, {"env": {"cooldwon_bars": 4}})


@pytest.mark.parametrize(
    ("overlay", "message"),
    [
        ({"env": True}, r"expected a mapping at config\.env"),
        ({"features": False}, r"expected a mapping at config\.features"),
        ({"env": {"n_envs": "many"}}, r"expected int at config\.env\.n_envs"),
    ],
)
def test_shared_overlay_merge_rejects_mapping_shape_changes(overlay, message) -> None:
    """A known key still cannot replace a whole config section with a scalar."""
    with pytest.raises(ValueError, match=message):
        merge_config_overlay(load_config(), overlay)


def test_packaged_default_resource_fallback_is_used_when_checkout_default_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    packaged_path = tmp_path / "packaged-default.yaml"
    observed: list[Path] = []
    monkeypatch.setattr(cast(Any, configuration_loader).Path, "is_file", lambda _path: False)
    monkeypatch.setattr(
        configuration_loader,
        "files",
        lambda _package: SimpleNamespace(joinpath=lambda *_resources: "default-resource"),
    )
    monkeypatch.setattr(
        configuration_loader, "as_file", lambda _resource: nullcontext(packaged_path)
    )

    def load_overlay(path: Any) -> str:
        observed.append(Path(path))
        return "loaded-config"

    monkeypatch.setattr(configuration_loader, "load_config_overlay", load_overlay)

    assert configuration_loader._load_default_config() == "loaded-config"
    assert observed == [packaged_path]


def test_optimizer_validation_tolerates_absent_optional_sections() -> None:
    configuration_loader._validate_optimizer_values(OmegaConf.create({}))
