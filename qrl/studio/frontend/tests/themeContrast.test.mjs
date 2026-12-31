import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const css = readFileSync(new URL("../src/styles.css", import.meta.url), "utf8");
function tokens(selector) {
  const block = css.match(selector)?.[1];
  assert.ok(block, "Theme block exists");
  return Object.fromEntries([...block.matchAll(/--([\w-]+):\s*(#[\da-f]{6});/gi)]
    .map(([, name, value]) => [name, value]));
}
function luminance(hex) {
  const rgb = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map(v => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
  return rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
}
function contrast(a, b) {
  const [low, high] = [luminance(a), luminance(b)].sort((x, y) => x - y);
  return (high + 0.05) / (low + 0.05);
}
test("theme text tokens and primary button fills meet normal text contrast", () => {
  const dark = tokens(/:root\s*\{([^}]+)\}/);
  const light = { ...dark, ...tokens(/body\.light-theme\s*\{([^}]+)\}/) };
  for (const [name, theme] of Object.entries({ dark, light })) {
    for (const foreground of ["text", "muted", "accent", "ok", "warn", "bad"]) {
      for (const background of ["bg", "surface", "panel", "card"]) {
        assert.ok(contrast(theme[foreground], theme[background]) >= 4.5,
          `${name} ${foreground} on ${background}`);
      }
    }
    assert.ok(contrast("#ffffff", theme["accent-fill"]) >= 4.5, `${name} primary button`);
    assert.ok(contrast("#ffffff", theme["bad-fill"]) >= 4.5, `${name} danger button`);
    assert.ok(contrast("#052e16", theme["ok-fill"]) >= 4.5, `${name} success button`);
  }
});
