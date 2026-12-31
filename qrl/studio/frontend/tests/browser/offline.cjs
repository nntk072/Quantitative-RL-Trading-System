/* Verify an interrupted draft preview never launches work on reconnect. */
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch();
  const result = { errors: [], launchRequests: 0, previewRequests: 0 };
  try {
    const context = await browser.newContext();
    const page = await context.newPage();
    page.on("pageerror", e => result.errors.push(e.message));
    page.on("request", r => {
      const path = new URL(r.url()).pathname;
      if (r.method() === "POST" && /\/api\/(jobs|actions\/submit|train\/start)/.test(path)) result.launchRequests++;
      if (r.method() === "POST" && path === "/api/train/plan") result.previewRequests++;
    });
    await page.route("**/*", route => new URL(route.request().url()).origin === process.env.STUDIO_URL
      ? route.continue() : route.abort());
    let releaseSchema;
    const schemaHeld = new Promise(resolve => { releaseSchema = resolve; });
    await page.route("**/api/config/schema", async route => {
      const response = await route.fetch();
      await schemaHeld;
      await route.fulfill({ response });
    });
    await page.routeWebSocket("**/*", ws => ws.close());
    await page.goto(process.env.STUDIO_URL);
    await page.locator(".qrl-chart-status").getByText("index points", { exact: true }).waitFor();
    await page.getByTitle("Train & Fine-Tune", { exact: true }).click();
    await page.locator(".field").filter({ hasText: "Registered empirical study" }).locator("select").selectOption("fixture.study");
    await page.getByPlaceholder("42, 43, 44").fill("42, 43");
    releaseSchema();
    await page.getByText("Your edits were preserved while configuration defaults loaded.").waitFor();
    await context.setOffline(true);
    await page.getByRole("button", { name: "Resolve draft" }).click();
    await page.waitForTimeout(1000);
    assert.equal(await page.locator("pre.log-box").filter({ hasText: "draft_only" }).count(), 0);
    await context.setOffline(false);
    await page.waitForTimeout(1000);
    assert.equal(result.launchRequests, 0);
    assert.equal(await page.getByPlaceholder("42, 43, 44").inputValue(), "42, 43");
    const response = page.waitForResponse(r => r.url().endsWith("/api/train/plan") && r.status() === 200);
    await page.getByRole("button", { name: "Resolve draft" }).click();
    const plan = await (await response).json();
    assert.equal(plan.matrix.length, 2);
    await page.locator("pre.log-box").filter({ hasText: "draft_only" }).waitFor();
    assert.equal(result.launchRequests, 0);
    await page.locator("#rail-tab-files").click();
    await page.locator('td[title="fixture-listing"]').click();
    await page.locator('td[title="fixture-listing/item-000.txt"]').waitFor();
    const listing = page.locator("#disk-browser-panel .scroll-box");
    const rows = listing.locator("tr.virtual-table-row");
    await rows.first().waitFor();
    assert.ok(await rows.count() < 40, "Large listings should render a bounded set of rows");
    await listing.evaluate(element => { element.scrollTop = element.scrollHeight; });
    try {
      await page.locator('td[title="fixture-listing/item-179.txt"]').waitFor({ timeout: 5000 });
    } catch (error) {
      console.error("Listing scroll diagnostics", await listing.evaluate(element => ({
        top: element.scrollTop, height: element.clientHeight, total: element.scrollHeight,
        titles: [...element.querySelectorAll("td[title]")].map(cell => cell.title),
      })));
      throw error;
    }
    await page.locator("#chk-disk-select-all").check();
    assert.ok(await listing.locator('input[data-path="fixture-listing/item-179.txt"]').isChecked());
    await page.locator('button[data-rename-path="fixture-listing/item-179.txt"]').click();
    await page.locator("#input-disk-rename").fill("renamed.txt");
    await page.locator("#input-disk-rename").press("Escape");
    await page.getByPlaceholder("Filter...").fill("item-000");
    await page.locator('td[title="fixture-listing/item-000.txt"]').waitFor();
    assert.equal(await rows.count(), 1);
    result.virtualTable = true;
    await page.getByPlaceholder("Filter...").fill("");
    await page.getByRole("button", { name: "↑", exact: true }).click();
    await page.locator('td[title="fixture-other"]').waitFor();
    let releaseOld, markOld;
    const oldHeld = new Promise(resolve => { releaseOld = resolve; });
    const oldRequested = new Promise(resolve => { markOld = resolve; });
    await page.route(/\/api\/disk\/list\?/, async route => {
      if (new URL(route.request().url()).searchParams.get("path") !== "fixture-listing") return route.fallback();
      const response = await route.fetch();
      markOld();
      await oldHeld;
      return route.fulfill({ response });
    });
    await page.locator('td[title="fixture-listing"]').click();
    await oldRequested;
    await page.locator('td[title="fixture-other"]').click();
    await page.locator('td[title="fixture-other/other.txt"]').waitFor();
    const oldResponse = page.waitForResponse(r => r.url().includes("path=fixture-listing"));
    releaseOld();
    await oldResponse;
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    assert.equal(await page.locator(".disk-crumb").innerText(), "/fixture-other");
    result.staleListingIgnored = true;
    await page.locator("#rail-tab-terminal").click();
    await page.getByRole("button", { name: "+ Panel", exact: true }).click();
    await page.locator(".ctx-menu").getByText("Trade Ledger & Journal", { exact: true }).click();
    await page.locator("#tab-bottom-history").click();
    const history = page.getByLabel("Paper trade history");
    const historyRows = history.locator("tr.virtual-table-row");
    await historyRows.first().waitFor();
    assert.ok(await historyRows.count() < 40, "Trade history should render a bounded set of rows");
    assert.equal(await historyRows.first().locator("td").first().innerText(), "180");
    await history.evaluate(element => { element.scrollTop = element.scrollHeight; });
    try {
      await historyRows.last().locator("td").first().filter({ hasText: /^1$/ }).waitFor({ timeout: 5000 });
    } catch (error) {
      console.error("History scroll diagnostics", await history.evaluate(element => ({
        top: element.scrollTop, height: element.clientHeight, total: element.scrollHeight,
        ids: [...element.querySelectorAll("tr.virtual-table-row td:first-child")].map(cell => cell.textContent),
      })));
      throw error;
    }
    result.virtualTradeHistory = true;
    assert.deepEqual(result.errors, []);
    result.verified = true;
    console.log(JSON.stringify(result, null, 2));
    await context.close();
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
