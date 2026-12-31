import test from "node:test";
import assert from "node:assert/strict";
import { ChartFrameBatch } from "../src/chart/frameBatch.ts";

test("burst rendering coalesces bars while counting every source event", () => {
  const batch = new ChartFrameBatch<number>();
  for (let i = 0; i < 10000; i++) batch.add(Math.floor(i / 4000), i);
  assert.equal(batch.size, 3);
  assert.deepEqual(batch.drain(), { bars: [3999, 7999, 9999], ticks: 10000 });
  assert.deepEqual(batch.drain(), { bars: [], ticks: 0 });
});
