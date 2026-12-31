/* Exercise portable Studio interactions in each supported browser engine. */
const assert = require("node:assert/strict");
const playwright = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const { selectChartSymbol } = require("./chart-navigation.cjs");

(async () => {
  const engine = process.env.STUDIO_BROWSER_ENGINE;
  assert.ok(["chromium", "firefox", "webkit"].includes(engine));
  const browser = await playwright[engine].launch({ headless: true });
  const errors = [];
  try {
    for (const [width, height] of [[1440, 900], [390, 844]]) {
      const context = await browser.newContext({ viewport: { width, height }, reducedMotion: "reduce" });
      const page = await context.newPage();
      page.setDefaultTimeout(15000);
      page.on("pageerror", error => errors.push(error.message));
      await page.route("**/*", route => new URL(route.request().url()).origin === process.env.STUDIO_URL
        ? route.continue() : route.abort());
      await page.routeWebSocket("**/*", socket => socket.close());
      await page.goto(process.env.STUDIO_URL);
      await page.getByRole("button", { name: "Workspace tools" }).waitFor();
      await page.locator(".kline-host canvas").first().waitFor();
      await selectChartSymbol(page, "NQ", "NQ=F");
      await page.getByRole("button", { name: "Indicators", exact: true }).click();
      const picker = page.getByRole("dialog", { name: "Indicators" });
      await picker.getByPlaceholder("Search indicators").fill("RSI");
      await picker.getByRole("button", { name: /RSI Relative Strength Index/ }).click();
      await page.keyboard.press("Escape");
      await page.getByRole("button", { name: "Go to date", exact: true }).click();
      await page.getByRole("dialog", { name: "Go to date" }).getByLabel("Year").waitFor();
      await page.keyboard.press("Escape");
      await page.getByRole("button", { name: "Workspace tools" }).click();
      await page.getByRole("button", { name: "Assistant", exact: true }).click();
      await page.keyboard.press("Escape");
      await context.close();
    }
    assert.deepEqual(errors, [], "Browser page errors");
    console.log("Studio browser compatibility passed:", engine);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
