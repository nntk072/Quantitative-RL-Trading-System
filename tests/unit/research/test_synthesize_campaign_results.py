"""Campaign synthesis behavior."""

from __future__ import annotations

from pathlib import Path

from research_tools.evaluation.evidence.synthesize_campaign_results import _breach_inventory


def test_breach_inventory_records_reason_or_says_unrecorded(tmp_path: Path) -> None:
    (tmp_path / "primary_metrics.csv").write_text(
        "variant,seed,exposed_survived,fail_time,fail_reason,"
        "exposed_max_drawdown_pct,exposed_n_trades\n"
        "recorded,42,False,t1,max_drawdown,10.0,5\n"
        "liquidated,43,False,t2,,9.0,4\n"
        "flat,44,False,t3,,6.0,3\n"
        "survivor,45,True,,,1.0,2\n",
        encoding="utf-8",
    )
    account = tmp_path / "account_paths" / "liquidated__seed43"
    account.mkdir(parents=True)
    (account / "exposed_trades.csv").write_text(
        "type,reason\nstop_close,structure_sl\nforced_close,daily_loss\n", encoding="utf-8"
    )

    inventory = _breach_inventory(tmp_path)

    assert dict(zip(inventory["variant"], inventory["fail_reason"], strict=True)) == {
        "recorded": "max_drawdown",
        "liquidated": "daily_loss",
        "flat": "unrecorded",
    }
