"""Identity differences between a checkpoint receipt and the current fit are logged only when accepted."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

import training.runner.training as training_runner


class _ReceiptText:
    """Stands in for the receipt file so the test controls the recorded identity."""

    def __init__(self, text: str) -> None:
        self._text = text

    def read_text(self, encoding: str | None = None) -> str:
        return self._text


def test_mismatch_is_logged_when_the_fit_accepts_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    receipt = {"identity": {"seed": 1}}
    monkeypatch.setattr(
        training_runner,
        "checkpoint_receipt_path",
        lambda checkpoint: _ReceiptText(json.dumps(receipt)),
    )

    with caplog.at_level(logging.WARNING, logger=training_runner.log.name):
        training_runner._report_receipt_identity(Path("ppo_ckpt_100_steps.zip"), {"seed": 2}, True)

    assert "identity differs from this fit" in caplog.text
    assert "seed" in caplog.text


def test_nothing_is_read_or_logged_when_the_mismatch_is_not_accepted(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def unexpected(checkpoint: Path) -> None:
        raise AssertionError("receipt must not be read when the mismatch is not accepted")

    monkeypatch.setattr(training_runner, "checkpoint_receipt_path", unexpected)

    with caplog.at_level(logging.WARNING, logger=training_runner.log.name):
        training_runner._report_receipt_identity(Path("ppo_ckpt_100_steps.zip"), {"seed": 2}, False)

    assert caplog.text == ""


def test_unreadable_receipt_counts_as_no_recorded_identity(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class _Missing:
        def read_text(self, encoding: str | None = None) -> str:
            raise OSError("receipt file is missing")

    monkeypatch.setattr(training_runner, "checkpoint_receipt_path", lambda checkpoint: _Missing())

    with caplog.at_level(logging.WARNING, logger=training_runner.log.name):
        training_runner._report_receipt_identity(Path("ppo_ckpt_100_steps.zip"), {"seed": 2}, True)

    assert "identity differs from this fit" in caplog.text
