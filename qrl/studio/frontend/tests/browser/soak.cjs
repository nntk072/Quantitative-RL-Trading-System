/* Exercise Studio lifecycle transitions against an isolated synthetic feed. */
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const { selectChartSymbol } = require("./chart-navigation.cjs");
const url = process.env.STUDIO_URL;
const seconds = Number(process.env.SOAK_SECONDS);
const interval = Number(process.env.SOAK_INTERVAL);
const tickMs = Number(process.env.SOAK_TICK_MS || 50);
const ticksPerBurst = Number(process.env.SOAK_TICKS_PER_BURST || 10);

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  page.setDefaultTimeout(10000);
  const errors = [], samples = [];
  let sockets = 0, sent = 0, maxSockets = 0;
  const feedTimers = new Set();
  page.on("pageerror", e => errors.push(e.message));
  await page.addInitScript(() => {
    const timers = new Map();
    const timeout = window.setTimeout.bind(window);
    const interval = window.setInterval.bind(window);
    const clearTimeout = window.clearTimeout.bind(window);
    const clearInterval = window.clearInterval.bind(window);
    window.setTimeout = (fn, delay, ...args) => {
      if (typeof fn !== "function") return timeout(fn, delay, ...args);
      const id = timeout(() => { timers.delete(id); if (typeof fn === "function") fn(...args); }, delay);
      timers.set(id, "timeout"); return id;
    };
    window.setInterval = (fn, delay, ...args) => {
      const id = interval(fn, delay, ...args);
      timers.set(id, "interval"); return id;
    };
    window.clearTimeout = id => { timers.delete(id); clearTimeout(id); };
    window.clearInterval = id => { timers.delete(id); clearInterval(id); };
    window.__soakTimers = () => ({
      timeouts: [...timers.values()].filter(x => x === "timeout").length,
      intervals: [...timers.values()].filter(x => x === "interval").length,
    });
  });
  await page.route("**/*", async route => {
    const req = route.request(), target = new URL(req.url());
    if (target.origin !== url) return route.abort();
    if (target.pathname === "/api/chart/load") {
      const data = req.postDataJSON();
      if (data.source === "binance") {
        const response = await route.fetch({
          postData: JSON.stringify({ ...data, source: "demo", symbol: "US100.cash" }),
        });
        const body = await response.json(); body.source = "binance";
        return route.fulfill({ response, json: body });
      }
    }
    return route.continue();
  });
  await page.routeWebSocket("**/*", ws => {
    if (!ws.url().includes("aggTrade")) return ws.close();
    sockets++; maxSockets = Math.max(maxSockets, sockets);
    const timer = setInterval(() => {
      for (let i = 0; i < ticksPerBurst; i++) {
        sent++;
        ws.send(JSON.stringify({ p: String(100 + Math.sin(sent / 100)), q: "0.01", T: Date.now(), a: sent }));
      }
    }, tickMs);
    feedTimers.add(timer);
    let closed = false;
    ws.onClose(() => {
      if (closed) return;
      closed = true; clearInterval(timer); feedTimers.delete(timer); sockets--; void ws.close();
    });
  });
  const cdp = await page.context().newCDPSession(page);
  const browserCdp = await browser.newBrowserCDPSession();
  let previousProcesses = new Map(), previousCpuSample = 0, totalCpuSeconds = 0;
  try {
    await page.goto(url);
    const clock = page.locator('button[title="Pause or resume the chart clock"]');
    const ticks = () => page.locator("#chart-countdown-badge").evaluate(el => Number(el.dataset.ticks));
    const waitForTicksAfter = previous => page.waitForFunction(
      count => Number(document.querySelector("#chart-countdown-badge")?.dataset.ticks) > count,
      previous,
      { timeout: 10000 },
    );
    const cycle = async () => {
      await selectChartSymbol(page, "NQ", "NQ=F");
      await page.waitForTimeout(500);
      await page.locator("#rail-tab-overview").click();
      await page.locator("#rail-tab-terminal").click();
      await selectChartSymbol(page, "BTC", "BTCUSDT");
      await clock.waitFor();
      // The fixture returns a closed demo chart for the synthetic live feed.
      // Wait for that chart to load before starting its socket.
      await page.waitForFunction(() => document.querySelector("#chart-countdown-timer")?.textContent === "Closed");
      const beforeStart = await ticks();
      if ((await clock.innerText()).includes("Play")) await clock.click();
      try {
        await waitForTicksAfter(beforeStart);
      } catch (error) {
        console.error("Stream did not advance", { sockets, sent, clock: await clock.innerText(),
          badge: await page.locator("#chart-countdown-badge").innerText(), symbol: await page.locator(".chart-nav-symbol").innerText() });
        throw error;
      }
      await clock.click();
      const beforeResume = await ticks();
      await clock.click();
      await waitForTicksAfter(beforeResume);
      for (let i = 0; i < 50 && sockets === 0; i++) await page.waitForTimeout(100);
      if (sockets !== 1) throw Error("Expected one connected synthetic socket, got " + sockets);
    };
    const sample = async () => {
      await cdp.send("HeapProfiler.collectGarbage");
      const dom = await cdp.send("Memory.getDOMCounters");
      const heap = await cdp.send("Runtime.getHeapUsage");
      const performance = await cdp.send("Performance.getMetrics");
      const taskDuration = performance.metrics.find(m => m.name === "TaskDuration")?.value ?? null;
      const { processInfo } = await browserCdp.send("SystemInfo.getProcessInfo");
      const now = Date.now();
      const processes = new Map(processInfo.map(p => [p.id, p.cpuTime]));
      let cpuDelta = 0;
      if (previousCpuSample) {
        for (const [id, cpuTime] of processes) {
          cpuDelta += Math.max(0, cpuTime - (previousProcesses.get(id) ?? 0));
        }
        totalCpuSeconds += cpuDelta;
      }
      const cpuCores = previousCpuSample ? cpuDelta / ((now - previousCpuSample) / 1000) : null;
      previousProcesses = processes;
      previousCpuSample = now;
      const timers = await page.evaluate(() => window.__soakTimers());
      samples.push({ elapsed_ms: Date.now() - started, sockets, ...dom, ...timers,
        heap_bytes: heap.usedSize, renderer_task_seconds: taskDuration,
        browser_cpu_seconds: totalCpuSeconds, browser_cpu_cores: cpuCores });
    };
    await cycle(); // Warm the same view before comparing lifecycle samples.
    const started = Date.now();
    await cdp.send("Performance.enable");
    await sample();
    const deadline = started + seconds * 1000;
    while (Date.now() < deadline) {
      await page.waitForTimeout(Math.min(interval * 1000, Math.max(0, deadline - Date.now())));
      await cycle();
      await sample();
    }
    const processed = Number(await page.locator("#chart-countdown-badge").getAttribute("data-ticks"));
    const first = samples[0], last = samples.at(-1);
    const growth = Object.fromEntries(["sockets", "jsEventListeners", "intervals", "timeouts", "documents", "nodes"]
      .map(key => [key, last[key] - first[key]]));
    const counters = ["sockets", "jsEventListeners", "intervals", "timeouts", "documents", "nodes"];
    const sustainedGrowth = [];
    for (let i = 4; i < samples.length; i++) {
      const window = samples.slice(i - 4, i + 1);
      for (const key of counters) {
        if (window.slice(1).every((sample, j) => sample[key] > window[j][key])) {
          sustainedGrowth.push({ counter: key, ending_sample: i });
        }
      }
    }
    const result = { seconds, interval, tickMs, ticksPerBurst, sent, processed, maxSockets, errors, samples, growth, sustainedGrowth,
      note: "Fewer than five samples cannot assess sustained growth. Browser CPU is sampled from live processes and may omit processes that exit between samples. Heap and timing values are diagnostic." };
    console.log(JSON.stringify(result, null, 2));
    if (errors.length || sent < 1 || processed < 1 || sockets !== 1 || maxSockets > 1 || sustainedGrowth.length) process.exitCode = 1;
  } finally {
    for (const timer of feedTimers) clearInterval(timer);
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
