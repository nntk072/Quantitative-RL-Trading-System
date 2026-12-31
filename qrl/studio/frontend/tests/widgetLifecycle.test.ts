import test from "node:test";
import assert from "node:assert/strict";
import { disposeChartWidget, requireChartLifecycle } from "../src/chart/widgetLifecycle.ts";

test("widget disposal runs once and requires the lifecycle hook", () => {
  let calls = 0;
  const widget = { __qrlDispose: () => { calls++; }, _chartApi: { getChart: () => ({}) } };
  requireChartLifecycle(widget);
  disposeChartWidget(widget);
  disposeChartWidget(widget);
  assert.equal(calls, 1);
  assert.throws(() => requireChartLifecycle({}), /lifecycle/);
  assert.throws(() => requireChartLifecycle({ __qrlDispose: () => {} }), /lifecycle/);
});
