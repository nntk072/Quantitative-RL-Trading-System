"""A checkpoint receipt with an unknown schema version is rejected before any other check."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import artifacts.checkpoint_resume as checkpoint_resume


class _ReceiptText:
    """Stands in for the receipt file so the test controls the parsed content."""

    def __init__(self, text: str) -> None:
        self._text = text

    def read_text(self, encoding: str | None = None) -> str:
        return self._text


def test_receipt_with_unsupported_schema_version_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receipt = {"schema_version": 999, "identity": {}}
    monkeypatch.setattr(
        checkpoint_resume,
        "checkpoint_receipt_path",
        lambda checkpoint: _ReceiptText(json.dumps(receipt)),
    )

    with pytest.raises(ValueError, match="unsupported schema"):
        checkpoint_resume.validate_checkpoint_receipt(
            Path("ppo_ckpt_100_steps.zip"),
            expected_identity={},
            maximum_timesteps=1000,
        )
