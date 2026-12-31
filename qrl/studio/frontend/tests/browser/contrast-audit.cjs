/* Inspect visible text contrast in the isolated Studio browser fixture. */
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const assert = require("node:assert/strict");

async function inspectText(page) {
  return page.evaluate(() => {
    const parse = color => {
      const match = color.match(/^rgba?\(([^)]+)\)$/);
      if (!match) return null;
      const parts = match[1].split(/[ ,/]+/).filter(Boolean).map(Number);
      return parts.length >= 3 && parts.every(Number.isFinite)
        ? [parts[0], parts[1], parts[2], parts[3] ?? 1] : null;
    };
    const over = (front, back) => {
      const a = front[3] + back[3] * (1 - front[3]);
      return a ? [0, 1, 2].map(i => (front[i] * front[3] + back[i] * back[3] * (1 - front[3])) / a).concat(a)
        : [0, 0, 0, 0];
    };
    const luminance = rgba => {
      const c = rgba.slice(0, 3).map(v => v / 255)
        .map(v => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
      return c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722;
    };
    const visible = (el, rect) => {
      let left = Math.max(0, rect.left), right = Math.min(innerWidth, rect.right);
      let top = Math.max(0, rect.top), bottom = Math.min(innerHeight, rect.bottom);
      for (let p = el; p; p = p.parentElement) {
        const s = getComputedStyle(p), r = p.getBoundingClientRect();
        if (s.display === "none" || s.visibility === "hidden" || Number(s.opacity) === 0) return false;
        if (/(hidden|clip|auto|scroll)/.test(s.overflowX)) { left = Math.max(left, r.left); right = Math.min(right, r.right); }
        if (/(hidden|clip|auto|scroll)/.test(s.overflowY)) { top = Math.max(top, r.top); bottom = Math.min(bottom, r.bottom); }
      }
      return right > left && bottom > top;
    };
    const results = { measured: 0, unresolved: 0, failures: [] };
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    for (let node; (node = walker.nextNode());) {
      const text = node.textContent.trim(), el = node.parentElement;
      if (!text || !el || el.closest("script,style,svg,canvas,[aria-hidden=true],:disabled")) continue;
      const range = document.createRange();
      range.selectNodeContents(node);
      if (![...range.getClientRects()].some(rect => visible(el, rect))) continue;
      const style = getComputedStyle(el);
      let fg = parse(style.color), bg = [0, 0, 0, 0], unresolved = !fg;
      for (let p = el; p && !unresolved; p = p.parentElement) {
        const s = getComputedStyle(p), layer = parse(s.backgroundColor);
        if (!layer || s.backgroundImage !== "none" || s.mixBlendMode !== "normal" || s.filter !== "none") {
          unresolved = true; break;
        }
        fg = over(fg, layer); bg = over(bg, layer);
        fg[3] *= Number(s.opacity); bg[3] *= Number(s.opacity);
      }
      if (unresolved) { results.unresolved++; continue; }
      fg = over(fg, [255, 255, 255, 1]); bg = over(bg, [255, 255, 255, 1]);
      const l = [luminance(fg), luminance(bg)].sort((a, b) => a - b);
      const ratio = (l[1] + 0.05) / (l[0] + 0.05);
      const size = parseFloat(style.fontSize), weight = Number(style.fontWeight);
      const minimum = size >= 24 || size >= 18.66 && weight >= 700 ? 3 : 4.5;
      results.measured++;
      if (ratio + 0.01 < minimum) results.failures.push({
        text: text.slice(0, 80), tag: el.tagName, className: String(el.className).slice(0, 80),
        ratio: Number(ratio.toFixed(2)), minimum, color: style.color,
        ancestry: [...(function* () { for (let p = el; p; p = p.parentElement) yield `${p.tagName}.${String(p.className).slice(0, 50)}:${getComputedStyle(p).backgroundColor}`; })()].slice(0, 7),
      });
    }
    return results;
  });
}

(async () => {
  const browser = await chromium.launch();
  const results = [];
  try {
    for (const theme of ["dark", "light"]) {
      const context = await browser.newContext({ viewport: { width: 1280, height: 720 },
        reducedMotion: "reduce", locale: theme === "light" ? "vi-VN" : "en-US" });
      const page = await context.newPage(), errors = [];
      const url = process.env.STUDIO_URL;
      page.setDefaultTimeout(5000);
      page.on("pageerror", e => { errors.push(e.message); console.error("Page error", e.message); });
      await page.route("**/*", route => new URL(route.request().url()).origin === url
        ? route.continue() : route.abort());
      await page.routeWebSocket("**/*", socket => socket.close());
      await page.goto(url);
      await page.evaluate(value => localStorage.setItem("qrl_studio_theme_v2", value), theme);
      await page.reload();
      const tabs = page.locator("button[id^=rail-tab-]");
      const count = await tabs.count();
      assert.ok(count >= 9);
      for (const zoom of [1, 2]) {
        await page.evaluate(value => { document.documentElement.style.zoom = String(value); }, zoom);
        for (let i = 0; i < count; i++) {
          const tab = tabs.nth(i);
          const title = await tab.getAttribute("title");
          await tab.click();
          await page.waitForTimeout(100);
          assert.deepEqual(errors, [], `Page errors on ${title}`);
          const audit = await inspectText(page);
          results.push({ theme, zoom, tab: title, ...audit });
        }
      }
      assert.deepEqual(errors, []);
      await context.close();
    }
    console.log(JSON.stringify({ method: "visible DOM text, solid backgrounds; CSS zoom emulation", results }, null, 2));
    assert.equal(results.reduce((n, r) => n + r.failures.length, 0), 0, "Text contrast failures");
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
