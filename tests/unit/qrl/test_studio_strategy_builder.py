from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from qrl.studio import StudioState, serve_studio
from qrl.studio.indicators import compute_indicator_bundle
from qrl.studio.market_feed import load_studio_candles
from qrl.studio.strategy_builder import (
    NoCodeStrategySpec,
    RuleCondition,
    build_dom_ladder,
    evaluate_custom_strategy,
)


def _post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def test_indicator_bundle_and_dom_ladder(tmp_path: Path) -> None:
    candles = load_studio_candles(tmp_path, source="demo", symbol="NQ=F", limit=80)["candles"]
    bundle = compute_indicator_bundle(candles)
    for key in ("ema_fast", "ema_slow", "sma20", "rsi14", "macd", "macd_signal", "vwap", "atr14"):
        assert len(bundle[key]) == 80
    assert all(0.0 <= val <= 100.0 for val in bundle["rsi14"])

    dom = build_dom_ladder(21000.1, tick_size=0.25, levels=5)
    assert dom["synthetic"] is True
    assert len(dom["asks"]) == 5 and len(dom["bids"]) == 5
    assert dom["asks"][-1]["price"] > dom["mid_price"] > dom["bids"][0]["price"]


def test_custom_strategy_builder_backtest_and_risk_lockout(tmp_path: Path) -> None:
    candles = load_studio_candles(tmp_path, source="demo", symbol="US100.cash", limit=120)[
        "candles"
    ]
    spec = NoCodeStrategySpec(
        name="EMA Cross",
        long_rules=(RuleCondition("ema_fast", "crosses_above", "ema_slow"),),
        short_rules=(RuleCondition("ema_fast", "crosses_below", "ema_slow"),),
        daily_loss_limit_usd=2_000.0,
        trailing_max_dd_usd=3_000.0,
    )
    result = evaluate_custom_strategy(candles, spec)
    assert len(result["equity_curve"]) == 120
    assert len(result["strategy_sha256"]) == 64
    assert "daily_locked" in result["risk_status"]


def test_strategy_builder_and_dom_http_endpoints(tmp_path: Path) -> None:
    state = StudioState(repo_root=tmp_path)
    server = serve_studio(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(f"{base}/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
            assert "QRL Studio" in html
            assert "/assets/" in html
            assert 'id="root"' in html

        _post_json(f"{base}/api/chart/load", {"source": "demo", "symbol": "NQ", "limit": 90})
        code, res = _post_json(
            f"{base}/api/strategy/backtest",
            {
                "name": "RSI Reversal",
                "long_rules": [{"left": "rsi14", "op": "<", "right": "35"}],
                "short_rules": [{"left": "rsi14", "op": ">", "right": "65"}],
                "daily_loss_limit_usd": 1500,
                "trailing_max_dd_usd": 2500,
            },
        )
        assert code == 200 and len(res["strategy_sha256"]) == 64

        with urllib.request.urlopen(f"{base}/api/dom", timeout=10) as resp:
            dom = json.loads(resp.read().decode("utf-8"))
            assert dom["synthetic"] is True and len(dom["asks"]) == 8
    finally:
        server.shutdown()
        server.server_close()


def test_dom_rejects_non_positive_price() -> None:
    with pytest.raises(RuntimeError, match="strictly positive"):
        build_dom_ladder(0.0)
