/* Measure local UI responses and pan/zoom with synthetic streaming charts. */
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const assert = require("node:assert/strict");
const { selectChartSymbol } = require("./chart-navigation.cjs");
const url = process.env.STUDIO_URL;
const stats = values => {
  const sorted = [...values].sort((a, b) => a - b);
  assert.ok(sorted.length);
  const middle = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  return { n: sorted.length, median_ms: median,
    p95_ms: sorted[Math.ceil(sorted.length * 0.95) - 1] };
};

(async () => {
  const browser = await chromium.launch();
  const result = { errors: [], chart_responses: 0, chart_payload_bytes: 0, sent_ticks: 0, responses: {} };
  const timers = new Set();
  const sentAt = new Map();
  let inject = false, streamChartLoaded = false, closing = false, page;
  try {
    page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    page.on("pageerror", error => result.errors.push(error.message));
    await page.route("**/*", async route => {
      try {
        const request = route.request(), target = new URL(request.url());
        if (target.origin !== url) return route.abort();
        if (["/api/chart/load", "/api/chart/preview"].includes(target.pathname)) {
          const payload = request.postDataJSON();
          const synthetic = payload?.source === "binance";
          const response = await route.fetch(synthetic ? {
            postData: JSON.stringify({ ...payload, source: "demo", symbol: "US100.cash" }),
          } : {});
          const data = await response.json();
          if (synthetic) data.source = "binance";
          if (inject && Array.isArray(data.candles) && data.candles.length) {
            const first = data.candles[0];
            const periods = { M1: 60, M5: 300, M15: 900, M30: 1800, H1: 3600, H4: 14400, D1: 86400, W1: 604800 };
            const step = periods[payload?.timeframe] || 900;
            const end = Math.floor(Date.now() / (step * 1000)) * step;
            data.candles = Array.from({ length: 10000 }, (_, i) => {
              const time = end - (9999 - i) * step, wave = Math.sin(i / 30);
              return { ...first, time, close_time: time + step, open: 100 + wave,
                high: 102 + wave, low: 98 + wave, close: 100 + wave, volume: 10 };
            });
            result.chart_responses++;
            result.chart_payload_bytes += Buffer.byteLength(JSON.stringify(data));
            if (synthetic) streamChartLoaded = true;
          }
          return route.fulfill({ response, json: data });
        }
        return route.continue();
      } catch (error) {
        if (!closing) result.errors.push(String(error));
        await route.abort().catch(() => {});
      }
    });
    await page.routeWebSocket("**/*", socket => {
      if (!socket.url().includes("aggTrade")) return socket.close();
      const timer = setInterval(() => {
        for (let i = 0; i < 10; i++) {
          const id = ++result.sent_ticks;
          const time = Date.now();
          sentAt.set(id, time);
          socket.send(JSON.stringify({ p: (100 + id / 100).toFixed(2), q: "0.01", T: time, a: id }));
        }
      }, 50);
      timers.add(timer);
      socket.onClose(() => { clearInterval(timer); timers.delete(timer); });
    });
    await page.goto(url);
    await page.locator("#kline-pro-host canvas").first().waitFor();
    await page.evaluate(() => {
      const taskButton = [...document.querySelectorAll("button")].find(button => button.textContent.trim() === "Task center");
      if (!taskButton) throw Error("Task center button missing");
      taskButton.setAttribute("data-perf-task-center", "");
      window.__studioPerf = { samples: [], spec: null, down: null };
      document.addEventListener("pointerdown", event => {
        const state = window.__studioPerf;
        if (state.spec && event.target.closest(state.spec.target)) state.down = event.timeStamp;
      }, true);
      document.addEventListener("click", event => {
        const state = window.__studioPerf, spec = state.spec;
        if (!spec || !event.target.closest(spec.target)) return;
        const start = state.down ?? event.timeStamp;
        state.spec = null;
        state.down = null;
        let frames = 0;
        const check = () => {
          if (document.querySelector(spec.visible)) {
            requestAnimationFrame(() => state.samples.push(performance.now() - start));
          } else if (++frames < 30) requestAnimationFrame(check);
          else state.samples.push(null);
        };
        requestAnimationFrame(check);
      }, true);
    });
    async function measure(target, visible) {
      const index = await page.evaluate(spec => {
        const state = window.__studioPerf;
        state.spec = spec;
        return state.samples.length;
      }, { target, visible });
      await page.locator(target).click();
      await page.waitForFunction(i => window.__studioPerf.samples.length > i, index);
      const value = await page.evaluate(i => window.__studioPerf.samples[i], index);
      assert.notEqual(value, null, "Expected visible response: " + visible);
      return value;
    }
    const modal = [], tabs = [], visibility = [];
    for (let i = 0; i < 30; i++) {
      modal.push(await measure("button[data-perf-task-center]", ".task-center[open] .task-center-header"));
      await page.locator(".task-center").getByRole("button", { name: "Close", exact: true }).click();
    }
    for (let i = 0; i < 30; i++) {
      const tab = i % 2 ? "terminal" : "overview";
      tabs.push(await measure("#rail-tab-" + tab, "#rail-tab-" + tab + ".active"));
    }
    await page.locator("#btn-toggle-buysell").waitFor();
    for (let i = 0; i < 30; i++) {
      const visible = await page.locator("#onchart-buysell-pill").count();
      visibility.push(await measure("#btn-toggle-buysell", visible ? "#btn-toggle-buysell:not(.active)" : "#btn-toggle-buysell.active"));
    }
    result.responses = { task_center: stats(modal), tab: stats(tabs), visibility: stats(visibility) };
    inject = true;
    await selectChartSymbol(page, "BTC", "BTCUSDT");
    for (let i = 0; i < 600 && !streamChartLoaded; i++) await page.waitForTimeout(100);
    assert.ok(streamChartLoaded, "Synthetic stream chart did not load");
    await page.waitForFunction(() => Boolean(document.querySelector("#chart-countdown-timer")?.textContent?.trim()), null, { timeout: 60000 });
    const clock = page.locator('button[title="Pause or resume the chart clock"]');
    if ((await clock.innerText()).includes("Play")) await clock.click();
    await page.waitForFunction(() => Number(document.querySelector("#chart-countdown-badge")?.dataset.ticks) > 0);
    await page.locator('select[title="Workspace layout preset"]').selectOption("quad");
    for (let i = 0; i < 600 && result.chart_responses < 4; i++) await page.waitForTimeout(100);
    assert.ok(result.chart_responses >= 4, "Expected four 10,000-bar responses");
    await page.waitForFunction(() => document.querySelectorAll(".extra-chart-bar").length === 3 &&
      [...document.querySelectorAll(".chart-pane-root .kline-host")].filter(host => host.querySelector("canvas")).length >= 4, null, { timeout: 60000 });
    await page.evaluate(() => {
      const price = document.querySelector("#chart-countdown-price");
      window.__studioPerf.priceSamples = [];
      window.__studioPerf.observer = new MutationObserver(() => {
        const id = Math.round((Number(price.textContent) - 100) * 100);
        window.__studioPerf.priceSamples.push({ id, at: Date.now() });
      });
      window.__studioPerf.observer.observe(price, { childList: true, characterData: true, subtree: true });
    });
    const host = page.locator("#kline-pro-host");
    const box = await host.boundingBox();
    assert.ok(box && box.width > 20 && box.height > 20);
    const x = box.x + box.width / 2, y = box.y + box.height / 2;
    await page.mouse.move(x, y);
    const ticksAtFrameStart = result.sent_ticks;
    const browserCdp = await browser.newBrowserCDPSession();
    const initialProcesses = (await browserCdp.send("SystemInfo.getProcessInfo")).processInfo;
    const cpuStart = new Map(initialProcesses.map(process => [process.id, process.cpuTime]));
    const frameStartTime = Date.now();
    const frames = page.evaluate(() => new Promise(resolve => {
      const times = [];
      let last = null, start = performance.now();
      function frame(t) {
        if (last !== null) times.push(t - last);
        last = t;
        if (t - start >= 4000) resolve(times);
        else requestAnimationFrame(frame);
      }
      requestAnimationFrame(frame);
    }));
    for (let i = 0; i < 12; i++) {
      await page.mouse.wheel(0, i % 2 ? 120 : -120);
      await page.mouse.down();
      await page.mouse.move(x + (i % 2 ? -25 : 25), y, { steps: 3 });
      await page.mouse.up();
      await page.mouse.move(x, y);
      await page.waitForTimeout(100);
    }
    const frameTimes = await frames;
    result.frames = stats(frameTimes);
    const finalProcesses = (await browserCdp.send("SystemInfo.getProcessInfo")).processInfo;
    const cpuSeconds = finalProcesses.reduce((total, process) =>
      total + Math.max(0, process.cpuTime - (cpuStart.get(process.id) ?? 0)), 0);
    result.browser_cpu = { seconds: cpuSeconds, cores: cpuSeconds / ((Date.now() - frameStartTime) / 1000) };
    result.js_heap_bytes = await page.evaluate(() => performance.memory?.usedJSHeapSize ?? null);
    await browserCdp.detach();
    result.sent_during_pan_zoom = result.sent_ticks - ticksAtFrameStart;
    result.processed_ticks = Number(await page.locator("#chart-countdown-badge").getAttribute("data-ticks"));
    await page.waitForFunction(start => window.__studioPerf.priceSamples.some(sample => sample.at >= start),
      frameStartTime, { timeout: 10000 });
    const displayed = await page.evaluate(() => window.__studioPerf.priceSamples);
    const lag = displayed.filter(s => s.at >= frameStartTime && sentAt.has(s.id))
      .map(s => s.at - sentAt.get(s.id)).filter(ms => ms >= 0);
    assert.ok(lag.length, "No synthetic prices reached the visible badge");
    result.display_lag = stats(lag);
    result.note = "Input measures pointerdown to a second animation frame after the expected DOM state. Frame times use requestAnimationFrame during pan, zoom and synthetic streaming. Display lag measures sent price to badge DOM update for displayed batches. Headless host results do not establish reference-desktop performance.";
    assert.ok(result.sent_ticks > 0 && result.processed_ticks > 0);
    assert.deepEqual(result.errors, []);
    console.log(JSON.stringify(result, null, 2));
  } finally {
    closing = true;
    for (const timer of timers) clearInterval(timer);
    if (page) await page.unrouteAll({ behavior: "wait" });
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
