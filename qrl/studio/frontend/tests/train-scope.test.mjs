import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const train = readFileSync(new URL("../src/components/TrainTab.tsx", import.meta.url), "utf8");
const app = readFileSync(new URL("../src/App.tsx", import.meta.url), "utf8");

test("HPO is a synthetic preview without a form selection action", () => {
  assert.match(train, /Synthetic HPO preview/i);
  assert.match(train, /objective: "synthetic_penalty"/);
  assert.doesNotMatch(train, /applyBestHpoParams|Apply Best|Run Walk-Forward HPO/);
});
test("training launch remains gated and resource errors are unavailable", () => {
  assert.match(train, /<button[^>]*disabled[^>]*>\s*\{studioText\("Start Training"\)\}/s);
  assert.match(app, /\.catch\(\(\) => \{\s*setHwOk\(false\);\s*setHwText\("Resources unavailable"\)/);
  assert.doesNotMatch(app, /Local Ready/);
});
