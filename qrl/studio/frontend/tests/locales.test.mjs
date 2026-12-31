import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";
import { englishMessages } from "../src/locales/en.ts";
import { vietnameseMessages } from "../src/locales/vi.ts";
import { setStudioLocale, studioText } from "../src/i18n.ts";
import { migratePlatformSettings } from "../src/settings/platformSettings.ts";

test("language catalogs have matching messages and placeholders", () => {
  const placeholders = s => [...s.matchAll(/\{\d+\}/g)].map(m => m[0]).sort();
  assert.deepEqual(Object.keys(vietnameseMessages).sort(), [...englishMessages].sort());
  for (const key of englishMessages) {
    assert.ok(vietnameseMessages[key].trim(), key);
    assert.deepEqual(placeholders(vietnameseMessages[key]), placeholders(key), key);
  }
});

test("literal UI messages are registered in the catalogs", () => {
  const keys = new Set(englishMessages);
  const missing = [];
  function scan(dir) {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const file = join(dir, entry.name);
      if (entry.isDirectory()) { scan(file); continue; }
      if (!/\.tsx?$/.test(file) || file.includes("/locales/")) continue;
      const source = ts.createSourceFile(file, readFileSync(file, "utf8"), ts.ScriptTarget.Latest, true);
      function visit(node) {
        if (ts.isCallExpression(node) && ts.isIdentifier(node.expression) &&
            node.expression.text === "studioText" && node.arguments[0] &&
            ts.isStringLiteral(node.arguments[0]) && !keys.has(node.arguments[0].text))
          missing.push(file + ": " + node.arguments[0].text);
        ts.forEachChild(node, visit);
      }
      visit(source);
    }
  }
  scan(fileURLToPath(new URL("../src", import.meta.url)));
  assert.deepEqual(missing, []);
});

test("visible JSX text and local errors use the language catalogs", () => {
  const keys = new Set(englishMessages);
  const missing = [];
  // Language names, environment variables, and shell commands retain their spelling.
  const verbatim = new Set(["English", "Tiếng Việt", "QRL_STUDIO_API_TOKEN"]);
  function scan(dir) {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const file = join(dir, entry.name);
      if (entry.isDirectory()) { if (entry.name !== "locales") scan(file); continue; }
      if (!/\.tsx?$/.test(file)) continue;
      const source = ts.createSourceFile(file, readFileSync(file, "utf8"), ts.ScriptTarget.Latest, true);
      function record(node, value) {
        const text = value.replace(/&[a-z]+;/gi, "").replace(/\s+/g, " ").trim();
        if (!/[A-Za-z]{2}/.test(text) || verbatim.has(text)) return;
        const line = source.getLineAndCharacterOfPosition(node.getStart(source)).line + 1;
        missing.push(file + ":" + line + ": " + text);
      }
      function visit(node) {
        if (ts.isJsxText(node)) {
          const tag = ts.isJsxElement(node.parent) ? node.parent.openingElement.tagName.getText(source) : "";
          if (!["code", "pre", "style", "script"].includes(tag)) record(node, node.text);
        }
        if (ts.isJsxAttribute(node) && /^(title|placeholder|aria-label|alt|label|description)$/.test(node.name.getText(source))
          && node.initializer && ts.isStringLiteral(node.initializer)) record(node, node.initializer.text);
        if (ts.isJsxExpression(node) && (ts.isJsxElement(node.parent) || ts.isJsxFragment(node.parent)) && node.expression &&
          !(ts.isJsxElement(node.parent) && ["code", "pre", "style", "script"].includes(node.parent.openingElement.tagName.getText(source)))) {
          const expression = node.expression;
          if (ts.isStringLiteral(expression) || ts.isNoSubstitutionTemplateLiteral(expression)) record(expression, expression.text);
          if (ts.isConditionalExpression(expression)) {
            for (const branch of [expression.whenTrue, expression.whenFalse])
              if (ts.isStringLiteral(branch) || ts.isNoSubstitutionTemplateLiteral(branch)) record(branch, branch.text);
          }
        }
        if (ts.isNewExpression(node) && node.expression.getText(source) === "Error" && node.arguments?.length === 1
          && ts.isStringLiteral(node.arguments[0]) && !keys.has(node.arguments[0].text)) record(node, node.arguments[0].text);
        if (ts.isCallExpression(node) && ts.isIdentifier(node.expression) &&
          /^set.*(Error|Msg|Message|Status)$/.test(node.expression.text) && node.arguments.length) {
          const value = node.arguments[0];
          if (ts.isStringLiteral(value) && value.text && !keys.has(value.text)) record(value, value.text);
          if (ts.isTemplateExpression(value)) record(value, value.getText(source));
        }
        if (ts.isPropertyAssignment(node) && node.name.getText(source) === "key" &&
          ts.isStringLiteral(node.initializer) && !keys.has(node.initializer.text) &&
          ts.isObjectLiteralExpression(node.parent) && ts.isCallExpression(node.parent.parent) &&
          ts.isIdentifier(node.parent.parent.expression) &&
          /^(setTrainMsg|setArchiveMsg|setOpsOut|setMaintenance)$/.test(node.parent.parent.expression.text))
          record(node, node.initializer.text);
        ts.forEachChild(node, visit);
      }
      visit(source);
    }
  }
  scan(fileURLToPath(new URL("../src", import.meta.url)));
  assert.deepEqual(missing, []);
});

test("language settings migrate and reject unsupported values", () => {
  assert.equal(migratePlatformSettings({ privacyMode: true }).language, "en");
  assert.equal(migratePlatformSettings({ settings: { language: "vi" } }).language, "vi");
  assert.throws(() => migratePlatformSettings({ language: "xx" }));
  setStudioLocale("vi");
  assert.equal(studioText("Go to {0}", ["ABC"]), "Đi đến ABC");
  setStudioLocale("en");
  assert.equal(studioText("Go to {0}", ["ABC"]), "Go to ABC");
});
