import test from "node:test";
import assert from "node:assert/strict";
import { statusValues, chartMarkers } from "../src/chart/content.ts";

const bar = { time: 100, close_time: 160, open: 100, high: 105, low: 98, close: 102, volume: 12, session_id: "A" };
const flags = { showOhlc: false, showBarChange: true, showVolume: true, showExecutions: true, showNewsMarkers: true, showSessionBreaks: true };

test("status fields can be independently hidden", () => {
  assert.deepEqual(statusValues(bar, { close: 100 }, flags, 2), [
    { label: "Δ", value: "+2.00 (+2.00%)" }, { label: "Vol", value: "12" },
  ]);
  assert.deepEqual(statusValues(bar, null, { ...flags, showOhlc: true, showBarChange: false, showVolume: false }, 2).map(x => x.label), ["O", "H", "L", "C"]);
});

test("markers require matching instruments and actual timestamps, and honor each toggle", () => {
  const bars = [{ ...bar, session_id: "B" }, { ...bar, time: 160, close_time: 220, session_id: "C" }];
  const trades = [{ symbol: "US100", entry_time: 120, entry_price: 101, exit_time: 180, exit_price: 103 },
    { symbol: "OTHER", entry_time: 120, entry_price: 100 }, { entry_time: 120, entry_price: 100 }];
  const news = [{ utc_time: "1970-01-01T00:02:10Z", summary: "Release" }];
  const markers = chartMarkers(bars, trades, news, "US100", flags, 1);
  assert.deepEqual(markers.map(m => m.kind), ["execution", "execution", "news", "session"]);
  assert.deepEqual(chartMarkers(bars, trades, news, "US100", { ...flags, showExecutions: false, showNewsMarkers: false, showSessionBreaks: false }, 1), []);
});

test("unknown sessions and future replay bars do not create markers", () => {
  const bars = [{ ...bar, session_id: undefined }, { ...bar, time: 160, close_time: 220, session_id: undefined }];
  assert.deepEqual(chartMarkers(bars, [], [{ utc_time: "1970-01-01T00:03:00Z" }], "US100", flags, 0), []);
});
