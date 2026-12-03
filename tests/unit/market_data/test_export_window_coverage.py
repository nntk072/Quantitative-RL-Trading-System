"""Row-count accounting when a parsed export window disagrees with its raw body lines."""

from __future__ import annotations

import pytest

from market_data.export_window import split_export_window, window_frame


def test_window_frame_parses_header_and_body_without_angle_brackets() -> None:
    raw = b"<DATE>\t<VALUE>\n2024.01.02\t1.5\n2024.01.03\t2.5\n"

    frame = window_frame(split_export_window(raw, None))

    assert list(frame.columns) == ["DATE", "VALUE"]
    assert frame["VALUE"].tolist() == ["1.5", "2.5"]


def test_window_frame_refuses_when_a_quoted_field_merges_body_lines() -> None:
    # The quoted VALUE spans two raw lines, so the parser yields one row for two body lines.
    raw = b'<DATE>\t<VALUE>\n2024.01.02\t"first\nhalf"\n'

    window = split_export_window(raw, None)

    with pytest.raises(RuntimeError, match="row count mismatch: parsed 1, lines 2"):
        window_frame(window)
