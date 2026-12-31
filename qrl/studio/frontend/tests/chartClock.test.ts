import test from "node:test";
import assert from "node:assert/strict";
import { createChartClock, updateChartClock, remainingSeconds, advanceSimulation, utcStreamBounds } from "../src/chart/clock.ts";

const open = Date.UTC(2026, 11, 29, 9, 30);
const close = open + 900_000;
const initial = () => createChartClock({ sourceId: "demo", symbol: "US100", timeframe: "M15", generation: 1, mode: "sim" });

test("paused M15 retains source time through wall clock changes and resumes by elapsed time", () => {
  let clock = updateChartClock(initial(), { generation: 1, sequence: 1, barOpen: open, barClose: close, asOf: open + 440_000 });
  assert.equal(remainingSeconds(clock), 460);
  clock = { ...clock, state: "running" };
  clock = advanceSimulation(clock, 5000);
  assert.equal(remainingSeconds(clock), 455);
  clock = { ...clock, state: "paused" };
  assert.equal(remainingSeconds(advanceSimulation(clock, 1_200_000)), 455);
});

test("old generations and out-of-order events cannot change a chart", () => {
  const clock = updateChartClock(initial(), { generation: 1, sequence: 2, barOpen: open, barClose: close, asOf: open + 1000 });
  assert.equal(updateChartClock(clock, { generation: 0, sequence: 3, barOpen: open, barClose: close, asOf: open + 2000 }), clock);
  assert.equal(updateChartClock(clock, { generation: 1, sequence: 1, barOpen: open, barClose: close, asOf: open + 2000 }), clock);
});

test("closed history and unknown boundaries have explicit labels", () => {
  assert.equal(remainingSeconds(initial()), null);
  const closed = updateChartClock(initial(), { generation: 1, sequence: 1, barOpen: open, barClose: close, asOf: close, closed: true });
  assert.equal(remainingSeconds(closed), 0);
});

test("simulation stops at a boundary until a new bar is confirmed", () => {
  const clock = updateChartClock({ ...initial(), state: "running" }, { generation: 1, sequence: 1, barOpen: open, barClose: close, asOf: close - 1000 });
  assert.equal(advanceSimulation(clock, 5000).asOf, close);
  assert.equal(remainingSeconds(advanceSimulation(clock, 5000)), 0);
});

test("UTC stream calendar handles Monday weeks and variable month lengths", () => {
  const week = utcStreamBounds(Date.UTC(2026, 11, 27, 12), "W1")!;
  assert.equal(week.open, Date.UTC(2026, 11, 21));
  assert.equal(week.close, Date.UTC(2026, 11, 28));
  const month = utcStreamBounds(Date.UTC(2028, 1, 15), "MN1")!;
  assert.equal(month.open, Date.UTC(2028, 1, 1));
  assert.equal(month.close, Date.UTC(2028, 2, 1));
});

test("a confirmed next candle advances once and rejects a duplicate event", () => {
  const clock = advanceSimulation(updateChartClock({ ...initial(), state: "running" }, {
    generation: 1, sequence: 1, barOpen: open, barClose: close, asOf: close - 1000,
  }), 1000);
  const event = { generation: 1, sequence: 2, barOpen: close, barClose: close + 900_000, asOf: close };
  const next = updateChartClock(clock, event);
  assert.equal(remainingSeconds(next), 900);
  assert.equal(updateChartClock(next, event), next);
});

test("unknown close and non-simulation clocks never advance from elapsed time", () => {
  const stream = updateChartClock({ ...initial(), mode: "stream", state: "running" }, {
    generation: 1, sequence: 1, barOpen: open, barClose: close, asOf: open,
  });
  assert.equal(advanceSimulation(stream, 5000), stream);
  const unknown = updateChartClock(initial(), {
    generation: 1, sequence: 1, barOpen: open, barClose: null, asOf: open,
  });
  assert.equal(remainingSeconds(unknown), null);
});

test("delayed events cannot rewind source time and an explicit early close is respected", () => {
  const earlyClose = open + 120_000;
  const clock = updateChartClock({ ...initial(), mode: "stream", state: "running" }, {
    generation: 1, sequence: 2, barOpen: open, barClose: earlyClose, asOf: open + 60_000,
  });
  assert.equal(remainingSeconds(clock), 60);
  assert.equal(updateChartClock(clock, {
    generation: 1, sequence: 3, barOpen: open, barClose: earlyClose, asOf: open + 30_000,
  }), clock);
  const closed = updateChartClock(clock, {
    generation: 1, sequence: 4, barOpen: open, barClose: earlyClose, asOf: earlyClose, closed: true,
  });
  assert.equal(remainingSeconds(closed), 0);
});
