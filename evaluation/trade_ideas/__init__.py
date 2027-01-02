"""Trade-idea report: each entry idea tested alone on every timeframe, after cost, from replayed signals.

Stages, each a module here and a subcommand of ``research_tools/evaluation/evaluation/run_trade_idea_report.py``:

1. ``outcomes``: the trade rule on every replayed signal (stop beyond the zone, real-level targets).
2. ``costs``: the cost of every trade from the tick quotes (``costs.tick_costs``).
3. ``report``: statistics (``statistics``) and the PDF (``report``).

Report settings come from ``evaluation.trade_idea_report`` in the resolved config. The study's periods, report years,
sample orders and evidence note come from the registered study file ``config/research/trade_idea_periods.yaml``.
The report is descriptive. Its evidence note says which periods have already been inspected.
"""

__all__: list[str] = []
