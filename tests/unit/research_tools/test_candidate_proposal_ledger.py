from types import SimpleNamespace

import pandas as pd
from omegaconf import OmegaConf
from research_tools.features.evaluation import build_candidate_proposal_ledger as ledger


def test_production_menu_keeps_order_geometry_selection(monkeypatch) -> None:
    selected_geometry = SimpleNamespace(
        sl_menu=(("swing_low", 98.0), ("atr", 99.0)),
        tp_menu=(("target_a", 103.0), ("target_b", 105.0)),
        sl_ref="atr",
        sl_price=99.0,
        tp_ref="target_a",
        tp_price=103.0,
    )

    def fake_place_strategy_order(*args, **kwargs):
        return selected_geometry

    monkeypatch.setattr(ledger, "place_strategy_order", fake_place_strategy_order)
    cfg = OmegaConf.create(
        {
            "risk": {"min_sl_points": 0.0, "min_sl_atr_mult": 0.5, "rr_range": [1.5, 5.0]},
            "env": {"sl_buffer_pts": 0.0},
            "costs": {"point_size": 0.25},
        }
    )
    candidate = SimpleNamespace(direction=1, setup_timeframe="M5", idea="ifvg_retest")

    result = ledger._production_menus(
        cfg=cfg,
        strategy=object(),
        candidate=candidate,
        row=pd.Series({"atr_5": 2.0}),
        entry_price=100.0,
        reachable_distance=10.0,
    )

    assert result == (
        (("swing_low", 98.0), ("atr", 99.0)),
        (("target_a", 103.0), ("target_b", 105.0)),
        ("atr", 99.0),
        ("target_a", 103.0),
    )
