from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from matplotlib.text import Annotation
from tools.documentation import schematic_diagrams as diagrams  # noqa: E402

from evaluation.plotting.shared.schematic import Node, canvas, draw_chain  # noqa: E402


@pytest.mark.parametrize(
    "builder",
    [
        diagrams.architecture_figure,
        diagrams.trade_lifecycle_figure,
        diagrams.observation_to_order_figure,
        diagrams.htf_alignment_figure,
        diagrams.reverification_flow_figure,
    ],
)
def test_each_schematic_builds_a_figure(builder):
    fig = builder()
    fig.canvas.draw()
    assert fig.axes
    plt.close(fig)


def test_chain_links_every_consecutive_pair():
    fig, ax = canvas(4.0, 2.0)
    nodes = [Node(0.05 + i * 0.3, 0.3, 0.2, 0.3, f"n{i}") for i in range(3)]
    draw_chain(ax, nodes)
    arrows = [
        child
        for child in ax.get_children()
        if isinstance(child, Annotation) and child.get_text() == ""
    ]
    assert len(arrows) == 2
    plt.close(fig)
