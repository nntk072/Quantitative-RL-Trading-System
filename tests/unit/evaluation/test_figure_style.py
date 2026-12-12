from __future__ import annotations

import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from evaluation.plotting.shared.figure_output import (  # noqa: E402
    COLUMN_WIDTH_IN,
    FULL_WIDTH_IN,
    MIN_HEIGHT_IN,
    TITLE_SIZE,
    figure_size,
    figure_style,
    save_figure,
)

ROOT = Path(__file__).resolve().parents[3]
BUILDERS = {"subplots", "figure", "subplot_mosaic"}


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _plot_modules():
    for base in (ROOT / "evaluation/plotting", ROOT / "training/reporting"):
        for path in sorted(base.rglob("*.py")):
            if "interactive" in path.parts or "pyplot" not in path.read_text(encoding="utf-8"):
                continue
            yield path
    yield ROOT / "tools/documentation/schematic_diagrams.py"


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def test_plot_modules_use_named_sizes_and_print_widths():
    offenders = []
    for path in _plot_modules():
        for node in ast.walk(_tree(path)):
            if not isinstance(node, ast.keyword):
                continue
            if node.arg == "fontsize" and isinstance(node.value, ast.Constant):
                offenders.append(f"{path.relative_to(ROOT)}:{node.value.lineno} fontsize literal")
            if node.arg == "figsize" and isinstance(node.value, ast.Tuple):
                offenders.append(f"{path.relative_to(ROOT)}:{node.value.lineno} figsize literal")

    assert offenders == []


def test_figure_building_functions_carry_the_publication_style():
    offenders = []
    for path in _plot_modules():
        for node in _tree(path).body:
            if not isinstance(node, ast.FunctionDef):
                continue
            builds = any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr in BUILDERS
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "plt"
                for call in ast.walk(node)
            )
            styled = any(
                isinstance(decorator, ast.Name) and decorator.id == "figure_style"
                for decorator in node.decorator_list
            )
            if builds and not styled:
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.name}")

    assert offenders == []


def test_figure_size_sets_the_print_width_and_keeps_the_aspect_ratio():
    width, height = figure_size(10.0, 4.0)
    assert width == FULL_WIDTH_IN
    assert height == pytest.approx(4.0 * FULL_WIDTH_IN / 10.0)
    width, height = figure_size(6.0, 3.0)
    assert width == COLUMN_WIDTH_IN
    assert height == pytest.approx(3.0 * COLUMN_WIDTH_IN / 6.0)


def test_figure_size_keeps_a_minimum_height_for_short_panels():
    assert figure_size(14.0, 3.0)[1] == MIN_HEIGHT_IN


def test_figure_size_rejects_non_positive_dimensions():
    with pytest.raises(ValueError, match="positive"):
        figure_size(0.0, 4.0)


def test_publication_style_applies_the_type_scale_only_while_building():
    @figure_style
    def build():
        fig, ax = plt.subplots()
        ax.set_title("panel")
        return fig, plt.rcParams["axes.titlesize"]

    before = plt.rcParams["axes.titlesize"]
    fig, inside = build()

    assert inside == TITLE_SIZE
    assert plt.rcParams["axes.titlesize"] == before
    assert fig.axes[0].get_title(loc="left") == "panel"
    assert type(fig.get_layout_engine()).__name__ == "ConstrainedLayoutEngine"


def test_saved_pdf_embeds_text_as_truetype_not_type3(tmp_path):
    @figure_style
    def build():
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        ax.set_title("text")
        return fig

    written = save_figure(build(), tmp_path / "plot", formats=("pdf",))

    data = written[0].read_bytes()
    assert data.startswith(b"%PDF")
    assert b"/Type3" not in data
