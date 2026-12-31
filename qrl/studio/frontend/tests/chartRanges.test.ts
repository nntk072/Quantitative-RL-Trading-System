import test from "node:test";
import assert from "node:assert/strict";
import { barsInRange, rangeStartMs, rangeTimeframe } from "../src/chart/ranges.ts";

test("range fitting compares Unix seconds with calendar boundaries in milliseconds", () => {
  const end = Date.UTC(2026, 11, 31, 12);
  const bars = [3, 2, 1, 0].map(days => ({ time: (end - days * 86400000) / 1000 }));
  assert.equal(barsInRange(bars, "1D"), 2);
  assert.equal(barsInRange(bars, "5D"), 4);
  assert.equal(barsInRange(bars, "All"), 4);
  assert.equal(barsInRange([], "1D"), 0);
});

test("calendar ranges clamp month ends and respect provider intervals", () => {
  assert.equal(rangeStartMs("1M", Date.UTC(2026, 2, 31)), Date.UTC(2026, 1, 28));
  assert.equal(rangeStartMs("YTD", Date.UTC(2026, 11, 31)), Date.UTC(2026, 0, 1));
  assert.equal(rangeTimeframe("3M", "yfinance"), "D1");
  assert.equal(rangeTimeframe("3M", "binance"), "H4");
});
