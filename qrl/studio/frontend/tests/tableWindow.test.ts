import test from "node:test";
import assert from "node:assert/strict";
import { tableWindow } from "../src/tableWindow.ts";

test("table window preserves the full scroll height and bounds rendered rows", () => {
  const window = tableWindow(200, 3600, 216, 36);
  assert.deepEqual(window, { start: 95, end: 111, before: 3420, after: 3204 });
  assert.equal(window.before + (window.end - window.start) * 36 + window.after, 200 * 36);
});

test("table window handles empty, initial and out-of-range scroll positions", () => {
  assert.deepEqual(tableWindow(0, 0, 240, 36), { start: 0, end: 0, before: 0, after: 0 });
  assert.equal(tableWindow(200, -10, 216, 36).start, 0);
  assert.equal(tableWindow(200, 100000, 216, 36).end, 200);
  assert.throws(() => tableWindow(1, 0, 1, 0), RangeError);
});
