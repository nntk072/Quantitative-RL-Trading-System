/* Select a chart instrument through the same search dialog as a user. */
async function selectChartSymbol(page, query, ticker) {
  await page.locator(".chart-nav-symbol").click();
  await page.getByPlaceholder("Search symbols").fill(query);
  await page.locator(".chart-nav-results button").filter({ hasText: ticker }).first().click();
  await page.locator(".chart-nav-symbol").filter({ hasText: ticker }).waitFor();
  await page.waitForFunction(() => !document.querySelector(".studio-source-status")?.textContent?.includes("Loading market data"));
}

module.exports = { selectChartSymbol };
