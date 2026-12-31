/* Check keyboard focus and theme application in the installed Studio. */
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const url = process.env.STUDIO_URL;

async function textContrast(locator) {
  return locator.evaluate(el => {
    const style = getComputedStyle(el);
    const rgb = value => value.match(/[\d.]+/g).slice(0, 3).map(Number);
    const luminance = value => {
      const channels = rgb(value).map(v => v / 255)
        .map(v => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
      return channels[0] * 0.2126 + channels[1] * 0.7152 + channels[2] * 0.0722;
    };
    const colors = [luminance(style.color), luminance(style.backgroundColor)].sort((a, b) => a - b);
    return (colors[1] + 0.05) / (colors[0] + 0.05);
  });
}

(async () => {
  const browser = await chromium.launch();
  const results = [];
  try {
    for (const [width, height, theme] of [[1440, 900, "dark"], [1280, 720, "light"],
      [768, 900, "dark"], [390, 844, "light"]]) {
      const context = await browser.newContext({ viewport: { width, height }, reducedMotion: "reduce" });
      const page = await context.newPage();
      const errors = [];
      page.on("pageerror", e => errors.push(e.message));
      page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
      await page.route("**/*", route => new URL(route.request().url()).origin === url
        ? route.continue() : route.abort());
      await page.routeWebSocket("**/*", socket => socket.close());
      await page.goto(url);
      await page.evaluate(value => localStorage.setItem("qrl_studio_theme_v2", value), theme);
      await page.reload();
      await page.locator(".kline-host").first().waitFor({ state: "visible" });
      await page.locator("#chart-countdown-badge").waitFor({ state: "visible" });
      const layout = await page.evaluate(() => {
        const bounds = el => {
          const r = el.getBoundingClientRect();
          return { left: r.left, right: r.right, top: r.top, bottom: r.bottom };
        };
        const header = document.querySelector("header.topbar");
        const badge = document.querySelector("#chart-countdown-badge");
        const plot = document.querySelector(".kline-host");
        return {
          width: innerWidth,
          controls: [...header.querySelectorAll("button, select")].map(bounds),
          badge: badge && bounds(badge),
          plot: plot && bounds(plot),
        };
      });
      assert.ok(layout.controls.every(r => r.left >= 0 && r.right <= layout.width + 1),
        `Header controls must fit at ${width}px`);
      if (layout.badge && layout.plot) {
        const a = layout.badge, b = layout.plot;
        assert.ok(b.bottom - b.top >= 100, `Plot needs usable height at ${width}px`);
        assert.ok(a.right <= b.left || a.left >= b.right || a.bottom <= b.top || a.top >= b.bottom,
          `Status must not cover the plot at ${width}px`);
      }
      assert.equal(await page.locator("body").evaluate(el => el.classList.contains("light-theme")),
        theme === "light");
      const tools = page.getByRole("button", { name: "Workspace tools" });
      const contrast = { workspaceTools: await textContrast(tools) };
      await tools.click();
      const close = page.locator("#close-workspace-tools");
      contrast.Close = await textContrast(close);
      const navigation = page.locator(".assistant-drawer > nav");
      for (const name of ["Assistant", "Notebook", "Editor", "Recovery"]) {
        contrast[name] = await textContrast(navigation.getByRole("button", { name, exact: true }));
      }
      for (const [name, ratio] of Object.entries(contrast)) assert.ok(ratio >= 4.5, `${name}: ${ratio}`);
      assert.equal(await close.evaluate(el => document.activeElement === el), true);
      await page.keyboard.press("Tab");
      await page.keyboard.press("Shift+Tab");
      const focus = await close.evaluate(el => ({
        active: document.activeElement === el,
        visible: el.matches(":focus-visible"),
        outline: getComputedStyle(el).outlineStyle,
        width: parseFloat(getComputedStyle(el).outlineWidth),
      }));
      assert.equal(focus.active && focus.visible && focus.outline !== "none" && focus.width >= 2, true);
      await page.keyboard.press("Escape");
      assert.equal(await tools.evaluate(el => document.activeElement === el), true);
      assert.equal(await page.getByLabel("Local workspace tools").count(), 0);
      assert.deepEqual(errors, []);
      if (process.env.STUDIO_SCREENSHOTS) {
        fs.mkdirSync(process.env.STUDIO_SCREENSHOTS, { recursive: true });
        await page.screenshot({ path: `${process.env.STUDIO_SCREENSHOTS}/theme-${width}.png` });
      }
      results.push({ width, height, theme, reducedMotion: true, focusRestored: true, focus, contrast });
      await context.close();
    }
    const restored = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await restored.newPage();
    await page.route("**/*", route => new URL(route.request().url()).origin === url
      ? route.continue() : route.abort());
    await page.routeWebSocket("**/*", socket => socket.close());
    await page.goto(url);
    const preset = page.locator('select[title="Workspace layout preset"]');
    await preset.selectOption("strategy");
    await page.setViewportSize({ width: 390, height: 844 });
    await page.reload();
    await preset.waitFor();
    assert.equal(await preset.inputValue(), "custom");
    await preset.selectOption("focus");
    assert.equal(await preset.inputValue(), "focus");
    await restored.close();
    console.log(JSON.stringify({ results }, null, 2));
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
