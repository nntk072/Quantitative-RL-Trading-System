r"""Full pre-2026 value-level parity: raw MT5 export vs published quote Parquet (plan B5).

Runs the full-window comparison over the real export and the published tick parts. It needs a large allocation
(memory on the order of 32 GB), so it runs only when both paths are given:

    QRL_VALUE_PARITY_SOURCE=<export .csv> QRL_VALUE_PARITY_PARTS=<published tick_parts dir> \\
        pytest tests/integration/market_data/test_value_parity_full.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from planning.native_modernization.data_schemas import value_parity_full as full_mod

SOURCE = os.environ.get("QRL_VALUE_PARITY_SOURCE")
PARTS = os.environ.get("QRL_VALUE_PARITY_PARTS")


@pytest.mark.skipif(
    not (SOURCE and PARTS), reason="set QRL_VALUE_PARITY_SOURCE and QRL_VALUE_PARITY_PARTS"
)
def test_every_pre_2026_row_matches_the_export(tmp_path: Path) -> None:
    import json
    import sys

    out = tmp_path / "value_parity_full.json"
    argv = sys.argv
    sys.argv = [
        "value_parity_full",
        "--source",
        str(SOURCE),
        "--parts",
        str(PARTS),
        "--out",
        str(out),
    ]
    try:
        code = full_mod.main()
    finally:
        sys.argv = argv
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0, doc
    assert doc["all_values_equal"] is True
    assert doc["source_unlocalized"] == 0
    assert doc["row_counts_equal"] is True
