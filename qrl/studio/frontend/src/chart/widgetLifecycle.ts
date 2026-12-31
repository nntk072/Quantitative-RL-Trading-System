type ChartWidget = { __qrlDispose?: (() => void) | null; _chartApi?: { getChart?: () => unknown } | null };

/** Release the Pro widget's component tree, listeners and chart instance. */
export function disposeChartWidget(widget: ChartWidget | null | undefined): void {
  if (!widget) return;
  const dispose = widget.__qrlDispose;
  if (typeof dispose !== "function") return;
  widget.__qrlDispose = null;
  dispose();
}

/** Fail early if the build did not expose the pinned widget's disposer. */
export function requireChartLifecycle(widget: ChartWidget): void {
  if (typeof widget.__qrlDispose !== "function" || typeof widget._chartApi?.getChart !== "function")
    throw new Error("Chart widget lifecycle is unavailable");
}
