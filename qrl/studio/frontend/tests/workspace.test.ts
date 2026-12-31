import test from "node:test";
import assert from "node:assert/strict";
import { drawingScope, nextChartGroup, updateChartLink } from "../src/chart/groups.ts";
import { canPoll, draftStorageKey, readDraft, workspaceTab } from "../src/workspace.ts";

test("chart groups isolate sources and timeframes retain their drawing scope", () => {
  const a = updateChartLink({}, "A", { symbol: "NQ", source: "demo" });
  const b = updateChartLink(a, "B", { symbol: "ES", source: "local_csv", file_path: "data/es.csv" });
  assert.equal(b.A?.symbol, "NQ");
  assert.equal(updateChartLink(b, "none", { symbol: "X", source: "demo" }), b);
  assert.equal(nextChartGroup("none"), "A");
  assert.notEqual(drawingScope("tab", "acc1", "demo", "NQ", "M15"),
                  drawingScope("tab", "acc2", "demo", "NQ", "M15"));
  assert.notEqual(drawingScope("tab", "acc1", "demo", "NQ", "M15"),
                  drawingScope("tab", "acc1", "demo", "NQ", "H1"));
});

test("workspace validates draft types and limits polling to visible views", () => {
  const store = new Map<string, string>();
  Object.defineProperty(globalThis, "sessionStorage", { configurable: true, value: {
    getItem: (key: string) => store.get(key) ?? null,
  } });
  store.set(draftStorageKey("a", "steps"), "123");
  assert.equal(readDraft("a", "steps", 42), 123);
  assert.equal(readDraft("b", "steps", 42), 42);
  store.set(draftStorageKey("a", "steps"), '"wrong"');
  assert.equal(readDraft("a", "steps", 42), 42);
  assert.equal(workspaceTab("unknown"), "terminal");
  assert.equal(canPoll(false, true), false);
  assert.equal(canPoll(true, false), false);
  assert.equal(canPoll(true, true), true);
});
