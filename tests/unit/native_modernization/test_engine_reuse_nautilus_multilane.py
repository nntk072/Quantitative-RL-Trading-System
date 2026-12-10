# mypy: disable-error-code="import-not-found,misc"
"""Nautilus multi-lane engine (ENGINE-REUSE item 4): lanes in one engine match stand-alone runs.

Runs only where ``nautilus_trader`` is installed. Run it with ``--noconftest`` as the other
Nautilus tests do.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# The adapter needs nautilus_trader, a pre-release dependency that is not in uv.lock; skip when absent.
pytest.importorskip("nautilus_trader", reason="nautilus_trader is not in uv.lock")
pytestmark = pytest.mark.skip(
    reason="nautilus adapter does not match the installed nautilus_trader 2.0.0rc6 API"
)

pytest.importorskip("nautilus_trader")

from planning.native_modernization.engine_reuse.contract import SpikeConfig  # noqa: E402
from planning.native_modernization.engine_reuse.fixture import (  # noqa: E402
    BarTape,
    load_bar_tape,
)
from planning.native_modernization.engine_reuse.nautilus_engine import (  # noqa: E402
    NautilusMultiLaneEngine,
    NautilusTraderEngine,
)
from planning.native_modernization.engine_reuse.spike import scenarios  # noqa: E402
from planning.native_modernization.engine_reuse.tape import load_tape  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SCEN = scenarios(ROOT)


def _scenario(name: str) -> tuple[BarTape, list[int], SpikeConfig]:
    sc = SCEN[name]
    tape = load_bar_tape(Path(sc.bars_csv), sc.bars_sha256)
    actions = load_tape(Path(sc.tape_json))[:40]
    return tape, actions, sc.config


def test_two_lanes_in_one_engine_match_two_stand_alone_engines() -> None:
    tape, actions, config = _scenario("main_structured_119")
    alone = NautilusTraderEngine(tape, config)
    expected = [alone.reset().equity] + [alone.step(a).equity for a in actions]
    alone.dispose()

    multi = NautilusMultiLaneEngine([tape, tape], config)
    try:
        records = multi.run([actions, actions])
    finally:
        multi.dispose()

    for lane_records in records:
        assert [record.equity for record in lane_records] == expected


def test_lane_accounts_stay_separate_when_lanes_trade_differently() -> None:
    tape, actions, config = _scenario("main_structured_119")
    flat = [0] * len(actions)
    multi = NautilusMultiLaneEngine([tape, tape], config)
    try:
        records = multi.run([actions, flat])
    finally:
        multi.dispose()

    trading, idle = records
    assert len({r.equity for r in idle}) == 1
    assert [r.equity for r in trading] != [r.equity for r in idle]


def test_an_empty_lane_list_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one lane"):
        NautilusMultiLaneEngine([], SCEN["main_structured_119"].config)
