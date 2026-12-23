"""Training-progress plots for RL agents.

Reads a ``training_log.csv`` produced by :class:`ProgressLoggerCallback` and
generates five chart types, each as a white-theme static PNG + interactive HTML.

Charts
------
1. ``learning_curve``  — episode reward mean over timesteps
2. ``losses``          — policy-gradient loss + value loss (dual y-axis)
3. ``entropy_explvar`` — entropy loss + explained variance (dual y-axis)
4. ``kl_clip``         — approx KL + clip fraction (dual y-axis)
5. ``lr``              — learning-rate schedule

Usage::

    from training.reporting.training_curves import save_training_plots
    save_training_plots("model/training_log.csv", out_dir="model/")
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from matplotlib.figure import Figure

from evaluation.plotting.shared.figure_output import NOTE_SIZE, figure_size, figure_style

_C0 = "#1565c0"
_C1 = "#c62828"
_C2 = "#2e7d32"
_C3 = "#e65100"
_C4 = "#6a1b9a"

_WHITE_RC = {
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": "#222222",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "text.color": "#222222",
    "grid.color": "#e6e6e6",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.4,
    "font.size": 10,
}


def _apply_white() -> None:
    """Install the white-theme matplotlib rcParams used by every plot in this module."""
    plt.rcParams.update(_WHITE_RC)


def _save_fig(fig: Figure, path: Path, dpi: int = 150) -> None:
    """Save ``fig`` to ``path`` as a tight-bounding-box image, then close it.

    Creates missing parent directories. Closing the figure releases its pyplot state.

    Args:
        fig: Matplotlib figure to save.
        path: Output image path; the suffix selects the format.
        dpi: Resolution of the saved image, in dots per inch.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _col(df: pd.DataFrame, *keywords: str) -> str | None:
    """Return the first column whose name contains a keyword.

    Keywords are tried in the order given, so an earlier keyword takes precedence over a later one.

    Args:
        df: Training log frame.
        *keywords: Substrings to search for in column names.

    Returns:
        The first matching column name, or ``None`` when no column contains any keyword.
    """
    for kw in keywords:
        for c in df.columns:
            if kw in c:
                return c
    return None


def _exact_col(df: pd.DataFrame, name: str) -> str | None:
    """Return the column equal to ``name`` or ending in ``/name``.

    Substring matches on longer keys are rejected.

    Args:
        df: Training log frame.
        name: Exact column name or the final ``/``-separated segment of a namespaced key.

    Returns:
        The matching column name as a string, or ``None`` when no column matches.
    """
    for column in df.columns:
        text = str(column)
        if text == name or text.endswith("/" + name):
            return text
    return None


def _valid(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Return the ``timestep`` and ``col`` rows where ``col`` is not missing.

    Args:
        df: Training log frame with a ``timestep`` column.
        col: Column to keep; values are not coerced to numbers (see ``_numeric``).

    Returns:
        A two-column frame with rows where ``col`` is NA removed.
    """
    return df[["timestep", col]].dropna()


@figure_style
def plot_learning_curve(
    df: pd.DataFrame, out_path: Path | str | None = None, dpi: int = 150
) -> Figure:
    """Plot rollout episode reward against completed training steps.

    Args:
        df: Training log frame with ``timestep`` and an episode-reward column.
        out_path: Optional output image path; when given the figure is saved there.
        dpi: Resolution used when saving, in dots per inch.

    Returns:
        The matplotlib figure. A placeholder message is drawn when no reward data exists.
    """
    _apply_white()
    col = _col(df, "ep_rew_mean")
    fig, ax = plt.subplots(figsize=figure_size(10, 4))
    if col and len(_valid(df, col)) > 1:
        v = _valid(df, col)
        ax.plot(v["timestep"], v[col], color=_C0, label="Ep. reward mean")
        ax.axhline(0, color="#aaa", linewidth=0.7, linestyle=":")
        ax.set_ylabel("Mean episode reward")
    else:
        ax.text(
            0.5, 0.5, "No episode reward data", ha="center", va="center", transform=ax.transAxes
        )
    ax.set_title("Learning Curve — Episode Reward", fontweight="bold")
    ax.set_xlabel("Timestep")
    ax.legend(fontsize=NOTE_SIZE)
    ax.grid(True)
    if out_path:
        _save_fig(fig, Path(out_path), dpi)
    return fig


@figure_style
def plot_losses(df: pd.DataFrame, out_path: Path | str | None = None, dpi: int = 150) -> Figure:
    """Plot the policy-gradient and value losses over training steps.

    The policy loss uses the left axis and the value loss a twin right axis.

    Args:
        df: Training log frame with ``timestep`` and loss columns.
        out_path: Optional output image path; when given the figure is saved there.
        dpi: Resolution used when saving, in dots per inch.

    Returns:
        The matplotlib figure. A placeholder message is drawn when neither loss has more than one valid row.
    """
    _apply_white()
    pol = _col(df, "policy_gradient_loss", "policy_loss")
    val = _col(df, "value_loss")
    fig, ax = plt.subplots(figsize=figure_size(10, 4))
    plotted = False
    if pol and len(_valid(df, pol)) > 1:
        v = _valid(df, pol)
        ax.plot(v["timestep"], v[pol], color=_C0, label="Policy gradient loss")
        ax.set_ylabel("Policy gradient loss", color=_C0)
        ax.tick_params(axis="y", labelcolor=_C0)
        plotted = True
    if val and len(_valid(df, val)) > 1:
        ax2 = ax.twinx()
        v = _valid(df, val)
        ax2.plot(v["timestep"], v[val], color=_C1, linestyle="--", label="Value loss")
        ax2.set_ylabel("Value loss", color=_C1)
        ax2.tick_params(axis="y", labelcolor=_C1)
        ax2.legend(fontsize=NOTE_SIZE, loc="upper right")
        plotted = True
    if not plotted:
        ax.text(0.5, 0.5, "No loss data yet", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Policy & Value Losses", fontweight="bold")
    ax.set_xlabel("Timestep")
    ax.legend(fontsize=NOTE_SIZE, loc="upper left")
    ax.grid(True)
    if out_path:
        _save_fig(fig, Path(out_path), dpi)
    return fig


@figure_style
def plot_entropy_explvar(
    df: pd.DataFrame, out_path: Path | str | None = None, dpi: int = 150
) -> Figure:
    """Plot policy entropy loss beside explained variance across training updates.

    Entropy uses the left axis and explained variance a twin right axis.

    Args:
        df: Training log frame with ``timestep`` and entropy or explained-variance columns.
        out_path: Optional output image path; when given the figure is saved there.
        dpi: Resolution used when saving, in dots per inch.

    Returns:
        The matplotlib figure. A placeholder message is drawn when neither series has more than one valid row.
    """
    _apply_white()
    ent = _col(df, "entropy_loss", "entropy")
    ev = _col(df, "explained_variance")
    fig, ax = plt.subplots(figsize=figure_size(10, 4))
    plotted = False
    if ent and len(_valid(df, ent)) > 1:
        v = _valid(df, ent)
        ax.plot(v["timestep"], v[ent], color=_C2, label="Entropy loss")
        ax.set_ylabel("Entropy loss", color=_C2)
        ax.tick_params(axis="y", labelcolor=_C2)
        plotted = True
    if ev and len(_valid(df, ev)) > 1:
        ax2 = ax.twinx()
        v = _valid(df, ev)
        ax2.plot(v["timestep"], v[ev], color=_C3, linestyle="--", label="Explained variance")
        ax2.set_ylabel("Explained variance", color=_C3)
        ax2.tick_params(axis="y", labelcolor=_C3)
        ax2.legend(fontsize=NOTE_SIZE, loc="upper right")
        plotted = True
    if not plotted:
        ax.text(
            0.5,
            0.5,
            "No entropy/explained-variance data",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set_title("Entropy & Explained Variance", fontweight="bold")
    ax.set_xlabel("Timestep")
    ax.legend(fontsize=NOTE_SIZE, loc="upper left")
    ax.grid(True)
    if out_path:
        _save_fig(fig, Path(out_path), dpi)
    return fig


@figure_style
def plot_kl_clip(df: pd.DataFrame, out_path: Path | str | None = None, dpi: int = 150) -> Figure:
    """Plot approximate KL divergence and clip fraction over training steps.

    Approximate KL uses the left axis and clip fraction a twin right axis.

    Args:
        df: Training log frame with ``timestep`` and KL or clip-fraction columns.
        out_path: Optional output image path; when given the figure is saved there.
        dpi: Resolution used when saving, in dots per inch.

    Returns:
        The matplotlib figure. A placeholder message is drawn when neither series has more than one valid row.
    """
    _apply_white()
    kl = _col(df, "approx_kl")
    clip = _col(df, "clip_fraction")
    fig, ax = plt.subplots(figsize=figure_size(10, 4))
    plotted = False
    if kl and len(_valid(df, kl)) > 1:
        v = _valid(df, kl)
        ax.plot(v["timestep"], v[kl], color=_C4, label="Approx KL")
        ax.set_ylabel("Approx KL", color=_C4)
        ax.tick_params(axis="y", labelcolor=_C4)
        plotted = True
    if clip and len(_valid(df, clip)) > 1:
        ax2 = ax.twinx()
        v = _valid(df, clip)
        ax2.plot(v["timestep"], v[clip], color=_C1, linestyle="--", label="Clip fraction")
        ax2.set_ylabel("Clip fraction", color=_C1)
        ax2.tick_params(axis="y", labelcolor=_C1)
        ax2.legend(fontsize=NOTE_SIZE, loc="upper right")
        plotted = True
    if not plotted:
        ax.text(0.5, 0.5, "No KL/clip data yet", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Approx KL & Clip Fraction", fontweight="bold")
    ax.set_xlabel("Timestep")
    ax.legend(fontsize=NOTE_SIZE, loc="upper left")
    ax.grid(True)
    if out_path:
        _save_fig(fig, Path(out_path), dpi)
    return fig


@figure_style
def plot_mode_means(
    df: pd.DataFrame,
    out_path: Path | str | None = None,
    dpi: int = 150,
    *,
    title: str = "Mode means",
) -> Figure | None:
    """Plot exit and direction action means, with the mode prior on a second axis.

    Exit and direction means are read from ``mean_exit`` (or ``action/exit_mean``) and
    ``mean_direction``; the prior is read from ``mode_prior``.

    Args:
        df: Training log frame with ``timestep`` and mode columns.
        out_path: Optional output image path; when given the figure is saved there.
        dpi: Resolution used when saving, in dots per inch.
        title: Panel title, naming the arm the log belongs to.

    Returns:
        The matplotlib figure, or ``None`` when the log has none of those columns with more than one valid row.
    """
    exit_col = _exact_col(df, "mean_exit") or _exact_col(df, "action/exit_mean")
    direction_col = _exact_col(df, "mean_direction")
    prior_col = _exact_col(df, "mode_prior")
    present = [
        col
        for col in (exit_col, direction_col, prior_col)
        if col is not None and len(_valid(df, col)) > 1
    ]
    if not present:
        return None
    _apply_white()
    fig, ax = plt.subplots(figsize=figure_size(10, 4))
    if exit_col and exit_col in present:
        v = _valid(df, exit_col)
        ax.plot(v["timestep"], v[exit_col], color=_C0, label="Exit mean")
    if direction_col and direction_col in present:
        v = _valid(df, direction_col)
        ax.plot(v["timestep"], v[direction_col], color=_C2, label="Direction mean")
    ax.set_ylabel("Action mean")
    if prior_col and prior_col in present:
        ax2 = ax.twinx()
        v = _valid(df, prior_col)
        ax2.plot(v["timestep"], v[prior_col], color=_C4, linestyle="--", label="Mode prior")
        ax2.set_ylabel("Mode prior", color=_C4)
        ax2.tick_params(axis="y", labelcolor=_C4)
        ax2.legend(fontsize=NOTE_SIZE, loc="upper right")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Timestep")
    ax.legend(fontsize=NOTE_SIZE, loc="upper left")
    ax.grid(True)
    if out_path:
        _save_fig(fig, Path(out_path), dpi)
    return fig


@figure_style
def plot_learning_rate(
    df: pd.DataFrame, out_path: Path | str | None = None, dpi: int = 150
) -> Figure:
    """Plot the learner's recorded learning-rate schedule over training steps.

    Args:
        df: Training log frame with ``timestep`` and ``learning_rate`` columns.
        out_path: Optional output image path; when given the figure is saved there.
        dpi: Resolution used when saving, in dots per inch.

    Returns:
        The matplotlib figure. A placeholder message is drawn when no learning-rate data exists.
    """
    _apply_white()
    lr = _col(df, "learning_rate")
    fig, ax = plt.subplots(figsize=figure_size(10, 3))
    if lr and len(_valid(df, lr)) > 1:
        v = _valid(df, lr)
        ax.plot(v["timestep"], v[lr], color=_C3, label="Learning rate")
        ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-4, 4))
    else:
        ax.text(0.5, 0.5, "No learning rate data", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Learning Rate Schedule", fontweight="bold")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Learning rate")
    ax.legend(fontsize=NOTE_SIZE)
    ax.grid(True)
    if out_path:
        _save_fig(fig, Path(out_path), dpi)
    return fig


def _save_training_html(df: pd.DataFrame, out_dir: Path) -> None:
    """Write the Plotly HTML versions of the training charts into ``out_dir``.

    Returns without writing anything when Plotly cannot be imported.

    Args:
        df: Training log frame.
        out_dir: Existing directory that receives the HTML files.
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        return

    T = "plotly_white"

    def _write(fig: go.Figure, name: str) -> None:
        """Write a Plotly figure as an HTML file in ``out_dir``.

        Args:
            fig: Plotly figure to write.
            name: File name relative to ``out_dir``.
        """
        fig.write_html(str(out_dir / name), include_plotlyjs="cdn")

    def _dual(
        col_a: str | None, name_a: str, col_b: str | None, name_b: str, title: str, fname: str
    ) -> None:
        """Write one Plotly chart with a primary and an optional secondary y-axis.

        Returns without writing when neither column is given.

        Args:
            col_a: Column plotted on the primary y-axis, or ``None`` to skip it.
            name_a: Legend label for ``col_a``.
            col_b: Column plotted on the secondary y-axis, or ``None`` to skip it.
            name_b: Legend label for ``col_b``.
            title: Chart title.
            fname: HTML file name written under ``out_dir``.
        """
        if not (col_a or col_b):
            return
        fig = make_subplots(specs=[[{"secondary_y": bool(col_b)}]])
        if col_a:
            v = _valid(df, col_a)
            fig.add_trace(go.Scatter(x=v["timestep"], y=v[col_a], name=name_a), secondary_y=False)
        if col_b:
            v = _valid(df, col_b)
            fig.add_trace(
                go.Scatter(x=v["timestep"], y=v[col_b], name=name_b, line=dict(dash="dash")),
                secondary_y=True,
            )
        fig.update_layout(template=T, title=title, xaxis_title="Timestep", height=400)
        _write(fig, fname)

    col = _col(df, "ep_rew_mean")
    if col and len(_valid(df, col)) > 1:
        v = _valid(df, col)
        fig = go.Figure(go.Scatter(x=v["timestep"], y=v[col], mode="lines", name="Ep. reward mean"))
        fig.update_layout(
            template=T,
            title="Learning Curve — Episode Reward",
            xaxis_title="Timestep",
            yaxis_title="Mean episode reward",
            height=400,
        )
        _write(fig, "learning_curve.html")

    _dual(
        _col(df, "policy_gradient_loss", "policy_loss"),
        "Policy gradient loss",
        _col(df, "value_loss"),
        "Value loss",
        "Policy & Value Losses",
        "losses.html",
    )

    _dual(
        _col(df, "entropy_loss", "entropy"),
        "Entropy loss",
        _col(df, "explained_variance"),
        "Explained variance",
        "Entropy & Explained Variance",
        "entropy_explvar.html",
    )

    _dual(
        _col(df, "approx_kl"),
        "Approx KL",
        _col(df, "clip_fraction"),
        "Clip fraction",
        "Approx KL & Clip Fraction",
        "kl_clip.html",
    )

    lr = _col(df, "learning_rate")
    if lr and len(_valid(df, lr)) > 1:
        v = _valid(df, lr)
        fig = go.Figure(go.Scatter(x=v["timestep"], y=v[lr], name="Learning rate"))
        fig.update_layout(
            template=T,
            title="Learning Rate Schedule",
            xaxis_title="Timestep",
            yaxis_title="Learning rate",
            height=350,
        )
        _write(fig, "lr.html")

    exit_col = _exact_col(df, "mean_exit") or _exact_col(df, "action/exit_mean")
    direction_col = _exact_col(df, "mean_direction")
    prior_col = _exact_col(df, "mode_prior")
    mode_cols = [
        col
        for col in (exit_col, direction_col, prior_col)
        if col is not None and len(_valid(df, col)) > 1
    ]
    if mode_cols:
        fig = make_subplots(specs=[[{"secondary_y": prior_col in mode_cols}]])
        if exit_col in mode_cols:
            v = _valid(df, exit_col or "")
            fig.add_trace(
                go.Scatter(x=v["timestep"], y=v[exit_col], name="Exit mean"), secondary_y=False
            )
        if direction_col in mode_cols:
            v = _valid(df, direction_col or "")
            fig.add_trace(
                go.Scatter(x=v["timestep"], y=v[direction_col], name="Direction mean"),
                secondary_y=False,
            )
        if prior_col in mode_cols:
            v = _valid(df, prior_col or "")
            fig.add_trace(
                go.Scatter(
                    x=v["timestep"], y=v[prior_col], name="Mode prior", line=dict(dash="dash")
                ),
                secondary_y=True,
            )
        fig.update_layout(template=T, title="Mode means", xaxis_title="Timestep", height=400)
        _write(fig, "mode_means.html")


def save_training_plots(
    log_path: Path | str,
    out_dir: Path | str,
    dpi: int = 150,
    save_html: bool = True,
) -> None:
    """Write the training-progress PNG charts from a CSV log into ``out_dir``.

    Returns without writing when the log is missing or empty. HTML charts are written
    through ``_save_training_html`` when ``save_html`` is true.

    Args:
        log_path: CSV training log.
        out_dir: Output directory, created if absent.
        dpi: Resolution of the PNG charts, in dots per inch.
        save_html: Whether to also write the Plotly HTML charts.
    """
    log_path = Path(log_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not log_path.exists() or log_path.stat().st_size == 0:
        return

    df = pd.read_csv(log_path)

    plot_learning_curve(df, out_path=out_dir / "learning_curve.png", dpi=dpi)
    plot_losses(df, out_path=out_dir / "losses.png", dpi=dpi)
    plot_entropy_explvar(df, out_path=out_dir / "entropy_explvar.png", dpi=dpi)
    plot_kl_clip(df, out_path=out_dir / "kl_clip.png", dpi=dpi)
    plot_learning_rate(df, out_path=out_dir / "lr.png", dpi=dpi)
    plot_mode_means(df, out_path=out_dir / "mode_means.png", dpi=dpi)

    if save_html:
        _save_training_html(df, out_dir)


_DASH_COLORS = (_C0, _C1, _C2, _C3, _C4, "#00838f", "#6d4c41", "#ad1457", "#455a64")

_EVALUATION_CHARTS: tuple[tuple[str, tuple[tuple[str, str], ...], str, str, float | None], ...] = (
    (
        "dashboard_return",
        (("return_pct", "Return"), ("eval_max_drawdown_pct", "Max drawdown")),
        "Training-prefix monitor: return and drawdown",
        "Percent",
        100.0,
    ),
    (
        "dashboard_pnl",
        (("eval_total_pnl", "Net PnL"), ("avg_trade", "Average trade PnL")),
        "Training-prefix monitor: PnL",
        "Account currency",
        None,
    ),
    (
        "dashboard_sharpe",
        (("sharpe", "Sharpe"), ("sortino", "Sortino")),
        "Training-prefix monitor: risk-adjusted ratios",
        "Ratio",
        None,
    ),
    (
        "dashboard_profit_factor",
        (("profit_factor", "Profit factor"),),
        "Training-prefix monitor: profit factor",
        "Ratio",
        None,
    ),
    (
        "dashboard_win_rate",
        (("win_rate", "Win rate"),),
        "Training-prefix monitor: win rate",
        "Percent",
        1.0,
    ),
    (
        "dashboard_trade_count",
        (("n_trades", "Completed positions"),),
        "Training-prefix monitor: completed positions",
        "Positions",
        None,
    ),
    (
        "dashboard_turnover",
        (("turnover", "Turnover"),),
        "Training-prefix monitor: turnover",
        "Turnover per bar",
        None,
    ),
)

_REWARD_PLOT_COLS: tuple[tuple[str, str], ...] = (
    ("pnl", "PnL reward contribution"),
    ("equity_growth", "Log equity growth reward"),
    ("dsr", "Differential Sharpe reward"),
    ("soft_daily", "Daily penalty"),
    ("soft_year", "Year penalty"),
    ("soft_trailing", "Trailing penalty"),
    ("strategy", "Entry shaping reward"),
    ("breach", "Breach penalty"),
    ("sweep", "Sweep reward"),
    ("peak_dd", "Peak drawdown penalty"),
    ("daily_room", "Daily room penalty"),
    ("max_loss_room", "Max-loss room penalty"),
    ("entry_friction", "Entry friction penalty"),
    ("realized_r", "Realized R reward"),
)

_RISK_PLOT_COLS: tuple[tuple[str, str], ...] = (
    ("daily_loss", "Daily loss limit"),
    ("trailing_dd", "Trailing DD limit"),
    ("max_drawdown", "Max drawdown limit"),
    ("structure_sl", "Structural stop"),
    ("structure_tp", "Structural take profit"),
    ("ema_21_exit", "EMA 21 exit"),
    ("session_end", "Session end"),
    ("peak_dd_behavior", "Peak DD behavior"),
    ("other", "Other / unlisted"),
)


def _numeric(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Return the ``timestep`` and ``col`` rows with ``col`` coerced to numbers.

    Values that do not parse as numbers become missing and their rows are dropped.

    Args:
        df: Training log frame with a ``timestep`` column.
        col: Column to coerce.

    Returns:
        A two-column frame of numeric rows. The frame is empty when ``col`` is absent.
    """
    if col not in df.columns:
        return df.iloc[0:0]
    out = df[["timestep", col]].copy()
    out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna()


def _has_points(df: pd.DataFrame, cols: tuple[str, ...]) -> bool:
    """Return whether any of ``cols`` has at least one numeric value.

    Args:
        df: Training log frame.
        cols: Column names to test.

    Returns:
        ``True`` when at least one listed column has a numeric row.
    """
    return any(len(_numeric(df, col)) > 0 for col in cols)


@figure_style
def _line_chart(
    df: pd.DataFrame,
    cols: tuple[tuple[str, str], ...],
    title: str,
    ylabel: str,
    out_path: Path,
    dpi: int,
    percent_xmax: float | None = None,
) -> bool:
    """Plot the columns that have numeric data as one line chart and save it.

    Args:
        df: Training log frame with ``timestep`` and the chart columns.
        cols: Pairs of (column name, legend label) to plot, in legend order.
        title: Chart title.
        ylabel: Y-axis label.
        out_path: Output image path.
        dpi: Resolution used when saving, in dots per inch.
        percent_xmax: When set, format the y-axis as percentages with this maximum.

    Returns:
        ``True`` when a chart was saved; ``False`` when no listed column has numeric data.
    """
    present = [(col, label) for col, label in cols if len(_numeric(df, col)) > 0]
    if not present:
        return False
    _apply_white()
    fig, ax = plt.subplots(figsize=figure_size(10, 4))
    for i, (col, label) in enumerate(present):
        v = _numeric(df, col)
        ax.plot(
            v["timestep"],
            v[col],
            color=_DASH_COLORS[i % len(_DASH_COLORS)],
            marker="o",
            markersize=3,
            label=label,
        )
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Timestep")
    ax.set_ylabel(ylabel)
    if percent_xmax is not None:
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=percent_xmax))
    ax.legend(fontsize=NOTE_SIZE, ncol=2)
    ax.grid(True)
    _save_fig(fig, out_path, dpi)
    return True


def _html_lines(
    df: pd.DataFrame,
    cols: tuple[tuple[str, str], ...],
    title: str,
    out_path: Path,
) -> None:
    """Write the numeric columns as a Plotly line-and-marker HTML chart.

    Returns without writing when Plotly cannot be imported or no listed column has numeric data.

    Args:
        df: Training log frame with ``timestep`` and the chart columns.
        cols: Pairs of (column name, legend label) to plot.
        title: Chart title.
        out_path: Output HTML path.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        return
    present = [(col, label) for col, label in cols if len(_numeric(df, col)) > 0]
    if not present:
        return
    fig = go.Figure()
    for col, label in present:
        v = _numeric(df, col)
        fig.add_trace(go.Scatter(x=v["timestep"], y=v[col], mode="lines+markers", name=label))
    fig.update_layout(template="plotly_white", title=title, xaxis_title="Timestep", height=420)
    fig.write_html(str(out_path), include_plotlyjs="cdn")


@figure_style
def save_dashboard_plots(
    log_path: Path | str,
    out_dir: Path | str,
    dpi: int = 150,
    save_html: bool = True,
) -> None:
    """Write the dashboard PNG and HTML charts from the CSV log written during ``learn()``.

    Returns without writing when the log is missing, empty, or has no ``timestep`` column.

    Args:
        log_path: Dashboard CSV log.
        out_dir: Output directory, created if absent.
        dpi: Resolution of the PNG charts, in dots per inch.
        save_html: Whether to also write the Plotly HTML charts.
    """
    log_path = Path(log_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not log_path.exists() or log_path.stat().st_size == 0:
        return
    try:
        df = pd.read_csv(log_path)
    except pd.errors.EmptyDataError:
        return
    if df.empty or "timestep" not in df.columns:
        return

    charts = (
        *_EVALUATION_CHARTS,
        (
            "dashboard_reward",
            _REWARD_PLOT_COLS,
            "Dashboard reward parts",
            "Reward component",
            None,
        ),
        (
            "dashboard_risk",
            _RISK_PLOT_COLS,
            "Close reasons (% of closes; includes other/unlisted)",
            "Share of closes",
            1.0,
        ),
        (
            "dashboard_grad_norm",
            (("grad_norm", "grad norm"),),
            "Dashboard grad norm",
            "Gradient norm",
            None,
        ),
    )
    for name, cols, title, ylabel, percent_xmax in charts:
        if (
            _line_chart(
                df,
                cols,
                title,
                ylabel,
                out_dir / f"{name}.png",
                dpi,
                percent_xmax,
            )
            and save_html
        ):
            _html_lines(df, cols, title, out_dir / f"{name}.html")

    behavior = (
        ("action_mean", "action mean"),
        ("action_std", "action std"),
        ("long", "long"),
        ("short", "short"),
        ("flat", "flat"),
    )
    if _has_points(df, tuple(col for col, _ in behavior)):
        _apply_white()
        fig, axes = plt.subplots(2, 1, figsize=figure_size(10, 6), sharex=True)
        for col, label, color in (
            ("action_mean", "action mean", _C0),
            ("action_std", "action std", _C1),
        ):
            v = _numeric(df, col)
            if len(v):
                axes[0].plot(v["timestep"], v[col], color=color, label=label)
        for col, label, color in (
            ("long", "long", _C2),
            ("short", "short", _C1),
            ("flat", "flat", _C3),
        ):
            v = _numeric(df, col)
            if len(v):
                axes[1].plot(v["timestep"], v[col], color=color, label=label)
        axes[0].set_title("Dashboard behavior", fontweight="bold")
        axes[0].set_ylabel("Action")
        axes[1].set_ylabel("Position share")
        axes[1].set_xlabel("Timestep")
        for ax in axes:
            ax.legend(fontsize=NOTE_SIZE)
            ax.grid(True)
        _save_fig(fig, out_dir / "dashboard_behavior.png", dpi)
        if save_html:
            _html_lines(df, behavior, "Dashboard behavior", out_dir / "dashboard_behavior.html")
