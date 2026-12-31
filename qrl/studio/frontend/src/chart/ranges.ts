export const chartRanges = ["1D", "5D", "1M", "3M", "6M", "YTD", "1Y", "5Y", "All"] as const;
export type ChartRange = typeof chartRanges[number];

/** The chart API returns candle timestamps in Unix seconds. */
export function rangeStartMs(range: ChartRange, endMs: number): number {
  const start = new Date(endMs);
  if (range === "All") return -Infinity;
  if (range === "YTD") start.setUTCMonth(0, 1);
  else if (range.endsWith("D")) start.setUTCDate(start.getUTCDate() - parseInt(range));
  else if (range.endsWith("M")) {
    const day = start.getUTCDate();
    start.setUTCDate(1);
    start.setUTCMonth(start.getUTCMonth() - parseInt(range));
    const last = new Date(Date.UTC(start.getUTCFullYear(), start.getUTCMonth() + 1, 0)).getUTCDate();
    start.setUTCDate(Math.min(day, last));
  } else start.setUTCFullYear(start.getUTCFullYear() - parseInt(range));
  return start.getTime();
}

export function barsInRange(bars: readonly { time: number }[], range: ChartRange): number {
  if (!bars.length) return 0;
  const start = rangeStartMs(range, Number(bars[bars.length - 1].time) * 1000);
  return bars.filter(bar => Number(bar.time) * 1000 >= start).length;
}

/** Choose a readable interval that the selected provider can supply. */
export function rangeTimeframe(range: ChartRange, source: string): string {
  const preferred: Record<ChartRange, string> = {
    "1D": "M5", "5D": "M15", "1M": "H1", "3M": "H4",
    "6M": "D1", YTD: "D1", "1Y": "D1", "5Y": "W1", All: "MN1",
  };
  return source === "yfinance" && preferred[range] === "H4" ? "D1" : preferred[range];
}
