"""TradingView-grade KLineChart Pro terminal, model indicators, live ticks, replay, and alerts UI."""

from __future__ import annotations

CHART_PANEL_HTML = """
<section id="tab-terminal" class="workspace active">
  <div class="card" style="padding:10px 14px;">
    <div class="toolbar" style="justify-content:space-between;">
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:flex-end;">
        <div class="field" style="min-width:165px;">
          <label>Data Source (100% Free)</label>
          <select id="chart-source">
            <option value="demo">Offline Demo (Synthetic)</option>
            <option value="binance">Binance 24/7 Live (Crypto)</option>
            <option value="yfinance">Yahoo Finance (Free Live)</option>
            <option value="local_csv">Local MT5 CSV</option>
          </select>
        </div>
        <div class="field" style="min-width:108px;">
          <label>Symbol</label>
          <input id="chart-symbol" value="US100.cash" />
        </div>
        <div class="field" style="min-width:74px;">
          <label>TF</label>
          <select id="chart-tf">
            <option value="M1">M1</option><option value="M5">M5</option>
            <option value="M15" selected>M15</option><option value="M30">M30</option>
            <option value="H1">H1</option><option value="H4">H4</option><option value="D1">D1</option>
          </select>
        </div>
        <div class="field" style="min-width:76px;">
          <label>Bars</label>
          <select id="chart-limit">
            <option value="150">150</option><option value="250" selected>250</option>
            <option value="500">500</option><option value="1000">1000</option>
          </select>
        </div>
        <div class="field" style="min-width:155px;">
          <label>Local CSV (optional)</label>
          <input id="chart-file" placeholder="data/US100.cash_M15.csv" />
        </div>
        <button class="btn" onclick="fetchChart()">Fetch</button>
        <div class="field" style="min-width:138px;">
          <label>Auto-Model Backtest</label>
          <select id="bt-strategy">
            <option value="ema_fvg">EMA + Causal FVG</option>
            <option value="breakout">5-Bar Breakout</option>
            <option value="mean_reversion">Bollinger Mean Rev</option>
          </select>
        </div>
        <button class="btn btn-ok" onclick="runAutoBacktest()">Backtest</button>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
        <select id="model-ind-select" style="max-width:165px;padding:4px 6px;font-size:11.5px;" onchange="quickPlotModelIndicator()">
          <option value="">Model Indicator...</option>
        </select>
        <button class="btn btn-sec btn-sm" id="btn-live-tick" onclick="toggleLiveTick()"><span class="live-dot off" id="live-dot"></span>Live Tick</button>
        <button class="btn btn-sec btn-sm" onclick="openAlertModal()">Alerts (<span id="alert-count">0</span>)</button>
        <button class="btn btn-sec btn-sm" id="btn-theme" onclick="toggleStudioTheme()">Light</button>
        <button class="btn btn-sec btn-sm" id="btn-drawer" onclick="toggleTradeDrawer()">Hide Trade Panel</button>
      </div>
    </div>
    <div class="toolbar" style="margin-top:8px;justify-content:space-between;">
      <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
        <span class="muted" style="font-weight:600;">Replay:</span>
        <button class="btn btn-sec btn-sm" onclick="replayBack()">&#9664;</button>
        <button class="btn btn-sm" id="btn-play" onclick="toggleReplay()">&#9654; Play</button>
        <button class="btn btn-sec btn-sm" onclick="replayStep()">Step &#9654;</button>
        <input id="replay-slider" type="range" min="1" max="250" value="250" style="width:150px;" oninput="scrubReplay(this.value)" />
        <span id="replay-pos" class="muted" style="font-family:monospace;">250/250</span>
        <select id="replay-speed" style="padding:3px 6px;font-size:11.5px;">
          <option value="550">1x</option><option value="180" selected>3x</option><option value="60">10x</option><option value="25">20x</option>
        </select>
        <button class="btn btn-bad btn-sm" onclick="resetPaper()">Reset</button>
      </div>
      <div style="display:flex;gap:8px;align-items:center;">
        <button class="btn btn-sec btn-sm" onclick="addQuickRrOverlay('long')">+ Long R:R</button>
        <button class="btn btn-sec btn-sm" onclick="addQuickRrOverlay('short')">+ Short R:R</button>
        <span id="chart-engine-badge" class="badge b-info">Loading Chart...</span>
        <span id="chart-hud" class="muted" style="font-family:ui-monospace,monospace;">Ready</span>
      </div>
    </div>
  </div>

  <div class="kpi-strip" id="val-kpis"></div>
  <div id="tearsheet-strip" class="card" style="display:none;padding:10px 14px;"></div>

  <div class="split-terminal" id="terminal-grid">
    <div>
      <div class="card" style="padding:8px;">
        <div id="kline-pro-host"></div>
        <canvas id="tv-canvas" class="chart" height="430" style="display:none;height:430px;cursor:crosshair;border:none;border-radius:6px;"></canvas>
        <canvas id="eq-canvas" class="chart" height="145" style="margin-top:8px;height:145px;"></canvas>
      </div>

      <div class="card">
        <h3><span>Trade Ledger &amp; Execution Markers</span><span id="ledger-count" class="badge b-info">0 trades</span></h3>
        <div class="scroll-box">
          <table class="grid">
            <thead>
              <tr><th>#</th><th>Mode</th><th>Side</th><th>Entry</th><th>Exit</th><th>Qty</th><th>PnL ($)</th><th>R</th><th>Reason</th></tr>
            </thead>
            <tbody id="trade-ledger-body"><tr><td colspan="9" class="muted">Run a backtest or place a manual order to populate trades.</td></tr></tbody>
          </table>
        </div>
      </div>
    </div>

    <div id="trade-drawer">
      <div class="card">
        <h3><span>Manual Order Ticket</span><span id="rr-badge" class="badge b-info">R:R -</span></h3>
        <div class="muted" style="margin-bottom:8px;">Click <b>+ Long R:R</b> / <b>+ Short R:R</b> or click any DOM price level to auto-fill.</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:8px;">
          <button class="btn btn-ok btn-sm" id="side-long" onclick="setOrderSide('long')">Buy / Long</button>
          <button class="btn btn-sec btn-sm" id="side-short" onclick="setOrderSide('short')">Sell / Short</button>
        </div>
        <input type="hidden" id="ord-side" value="long" />
        <div class="form-grid">
          <div class="field"><label>Entry Price</label><input id="ord-entry" type="number" step="0.01" oninput="updateRrBadge()" /></div>
          <div class="field"><label>Quantity</label><input id="ord-qty" type="number" step="0.01" value="1" /></div>
          <div class="field"><label>Stop Loss</label><input id="ord-sl" type="number" step="0.01" oninput="updateRrBadge()" /></div>
          <div class="field"><label>Take Profit</label><input id="ord-tp" type="number" step="0.01" oninput="updateRrBadge()" /></div>
        </div>
        <div style="display:flex;gap:6px;margin-top:10px;">
          <button class="btn" style="flex:1;" onclick="submitManualOrder()">Place Order</button>
          <button class="btn btn-bad" style="flex:1;" onclick="closeManualOrder()">Flatten</button>
        </div>
        <div id="order-msg" class="muted" style="margin-top:8px;">No open position.</div>
      </div>

      <div class="card">
        <h3><span>TopstepX DOM Price Ladder</span><span class="badge b-warn">SYNTHETIC</span></h3>
        <div id="dom-ladder"><div class="muted">Fetch a chart to load DOM ladder.</div></div>
        <div style="display:flex;gap:5px;margin-top:8px;align-items:center;">
          <input id="dom-sweep-qty" type="number" step="1" min="1" value="5" style="width:62px;" title="Sweep Qty" />
          <button class="btn btn-ok btn-sm" style="flex:1;" onclick="sweepDom(true)">Sweep Buy</button>
          <button class="btn btn-bad btn-sm" style="flex:1;" onclick="sweepDom(false)">Sweep Sell</button>
        </div>
        <div id="dom-sweep-msg" class="muted" style="margin-top:6px;">Simulate L2 sweep across DOM levels.</div>
      </div>

      <div class="card">
        <h3><span>Quick Qty &amp; Risk Rules</span></h3>
        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:4px;margin-bottom:8px;">
          <button class="qty-chip" onclick="document.getElementById('ord-qty').value=1">1</button>
          <button class="qty-chip" onclick="document.getElementById('ord-qty').value=2">2</button>
          <button class="qty-chip" onclick="document.getElementById('ord-qty').value=5">5</button>
          <button class="qty-chip" onclick="document.getElementById('ord-qty').value=10">10</button>
        </div>
        <div class="risk-meter"><div class="muted">Daily Loss Limit: <b>$2,000</b></div><div class="bar-track"><div class="bar-fill" id="dll-bar" style="width:0%"></div></div></div>
        <div class="risk-meter"><div class="muted">Trailing Max DD: <b>$3,000</b></div><div class="bar-track"><div class="bar-fill" id="tdd-bar" style="width:0%"></div></div></div>
      </div>

      <div class="card">
        <h3><span>Data Illustration Summary</span><span id="data-mode-badge" class="badge b-warn">-</span></h3>
        <div id="data-summary" class="muted">Fetch a chart to inspect range, volatility, FVG &amp; swing counts.</div>
      </div>
    </div>
  </div>

  <div class="tv-modal-backdrop" id="alert-modal" onclick="if (event.target === this) closeAlertModal();">
    <div class="tv-modal">
      <h3 style="margin-top:0;display:flex;justify-content:space-between;align-items:center;">
        <span>Price Alert Manager</span>
        <button class="btn btn-sec btn-sm" onclick="closeAlertModal()">&times;</button>
      </h3>
      <div class="form-grid">
        <div class="field"><label>Symbol</label><input id="al-symbol" value="US100.cash" /></div>
        <div class="field"><label>Condition</label>
          <select id="al-cond">
            <option value="crosses_above">Crosses Above</option>
            <option value="crosses_below">Crosses Below</option>
            <option value="greater_than">&gt;= Greater Than</option>
            <option value="less_than">&lt;= Less Than</option>
          </select>
        </div>
        <div class="field"><label>Target Price</label><input id="al-price" type="number" step="0.01" /></div>
        <div class="field"><label>Message</label><input id="al-msg" placeholder="Breakout alert!" /></div>
      </div>
      <div style="display:flex;gap:8px;margin-top:10px;align-items:center;justify-content:space-between;">
        <label class="chk"><input type="checkbox" id="al-once" checked /> Trigger once</label>
        <button class="btn btn-ok" onclick="createAlertRule()">Create Alert</button>
      </div>
      <div class="scroll-box" style="max-height:220px;margin-top:12px;">
        <table class="grid">
          <thead><tr><th>Symbol</th><th>Rule</th><th>Status</th><th></th></tr></thead>
          <tbody id="alert-rules-body"><tr><td colspan="4" class="muted">No alerts yet.</td></tr></tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="toast-box" id="toast-box"></div>
</section>
"""

CHART_JS = """
const tvState = {
  candles: [],
  overlays: { ema20: [], ema50: [], bb_upper: [], bb_lower: [], fvg_zones: [], swings: [] },
  indicators: {},
  markers: [],
  equity: [100000],
  drawdown: [0],
  trades: [],
  openPos: null,
  cursorIdx: 0,
  timer: null,
  liveTickTimer: null,
  liveWs: null,
  theme: 'dark',
  symbol: 'US100.cash',
  source: 'demo',
  timeframe: 'M15',
  klinePro: null,
  datafeedCallback: null,
  customSeriesMap: {},
  alertRules: [],
  activeOverlayIds: []
};

function hasKlinePro() {
  return Boolean(window.klinecharts && window.klinechartspro && window.klinechartspro.KLineChartPro);
}

function showToast(text, level) {
  const box = document.getElementById('toast-box');
  if (!box) return;
  const el = document.createElement('div');
  el.className = 'toast-item';
  if (level === 'warn') el.style.borderColor = '#f59e0b';
  if (level === 'ok') el.style.borderColor = '#26a69a';
  el.textContent = text;
  box.appendChild(el);
  setTimeout(() => { el.remove(); }, 5000);
}

function playBeep() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.value = 660;
    gain.gain.value = 0.05;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    setTimeout(() => { osc.stop(); ctx.close(); }, 180);
  } catch (e) {}
}

function _tfToPeriod(tf) {
  const map = {
    M1: { multiplier: 1, timespan: 'minute', text: '1m' },
    M3: { multiplier: 3, timespan: 'minute', text: '3m' },
    M5: { multiplier: 5, timespan: 'minute', text: '5m' },
    M15: { multiplier: 15, timespan: 'minute', text: '15m' },
    M30: { multiplier: 30, timespan: 'minute', text: '30m' },
    H1: { multiplier: 1, timespan: 'hour', text: '1h' },
    H4: { multiplier: 4, timespan: 'hour', text: '4h' },
    D1: { multiplier: 1, timespan: 'day', text: '1D' }
  };
  return map[String(tf || 'M15').toUpperCase()] || map.M15;
}

function _periodToTf(period) {
  if (!period) return 'M15';
  const mult = Number(period.multiplier || 1);
  const span = String(period.timespan || 'minute').toLowerCase();
  if (span === 'minute') return 'M' + mult;
  if (span === 'hour') return 'H' + mult;
  if (span === 'day') return 'D' + mult;
  return 'M15';
}

function _toKlineBars(candles) {
  return (candles || []).map(c => ({
    timestamp: Number(c.time) * 1000,
    open: Number(c.open),
    high: Number(c.high),
    low: Number(c.low),
    close: Number(c.close),
    volume: Number(c.volume || 0)
  }));
}

function setOrderSide(side) {
  document.getElementById('ord-side').value = side;
  document.getElementById('side-long').className = side === 'long' ? 'btn btn-ok btn-sm' : 'btn btn-sec btn-sm';
  document.getElementById('side-short').className = side === 'short' ? 'btn btn-bad btn-sm' : 'btn btn-sec btn-sm';
  updateRrBadge();
}

function setOrdEntryPrice(price) {
  document.getElementById('ord-entry').value = price;
  updateRrBadge();
}

function updateRrBadge() {
  const e = Number(document.getElementById('ord-entry').value);
  const sl = Number(document.getElementById('ord-sl').value);
  const tp = Number(document.getElementById('ord-tp').value);
  const risk = Math.abs(e - sl), rew = Math.abs(tp - e);
  document.getElementById('rr-badge').textContent = risk > 0 ? 'R:R 1:' + (rew / risk).toFixed(2) : 'R:R -';
}

function toggleTradeDrawer() {
  const grid = document.getElementById('terminal-grid');
  const drawer = document.getElementById('trade-drawer');
  const btn = document.getElementById('btn-drawer');
  if (!grid || !drawer) return;
  const hidden = drawer.classList.toggle('hidden');
  grid.classList.toggle('drawer-collapsed', hidden);
  if (btn) btn.textContent = hidden ? 'Show Trade Panel' : 'Hide Trade Panel';
  setTimeout(() => { window.dispatchEvent(new Event('resize')); drawEquityCurve(); }, 80);
}

function toggleStudioTheme() {
  tvState.theme = tvState.theme === 'dark' ? 'light' : 'dark';
  document.body.classList.toggle('light-theme', tvState.theme === 'light');
  const btn = document.getElementById('btn-theme');
  if (btn) btn.textContent = tvState.theme === 'dark' ? 'Light' : 'Dark';
  if (tvState.klinePro && typeof tvState.klinePro.setTheme === 'function') {
    tvState.klinePro.setTheme(tvState.theme);
  }
  const kpRoot = document.querySelector('#kline-pro-host .klinecharts-pro');
  if (kpRoot) kpRoot.setAttribute('data-theme', tvState.theme);
  drawCharts();
}

function _registerQrlKlineExtensions() {
  if (!window.klinecharts || tvState._extRegistered) return;
  tvState._extRegistered = true;
  window.klinecharts.registerIndicator({
    name: 'QRL_VWAP',
    shortName: 'VWAP',
    series: 'price',
    figures: [{ key: 'vwap', title: 'VWAP: ', type: 'line' }],
    calc: dataList => {
      let cumPV = 0, cumV = 0;
      return dataList.map(k => {
        const typ = (k.high + k.low + k.close) / 3;
        const v = k.volume > 0 ? k.volume : 1;
        cumPV += typ * v;
        cumV += v;
        return { vwap: cumPV / cumV };
      });
    }
  });
  window.klinecharts.registerIndicator({
    name: 'QRL_MODEL',
    shortName: 'MODEL',
    calcParams: [],
    figures: [{ key: 'val', title: 'VAL: ', type: 'line' }],
    calc: dataList => {
      const m = tvState.customSeriesMap || {};
      return dataList.map(k => {
        const key = Math.floor(k.timestamp / 1000);
        return { val: m[key] != null ? Number(m[key]) : undefined };
      });
    }
  });
  window.klinecharts.registerOverlay({
    name: 'qrlPositionBox',
    totalStep: 3,
    needDefaultPointFigure: true,
    createPointFigures: ({ coordinates }) => {
      if (coordinates.length < 2) return [];
      const x1 = Math.min(coordinates[0].x, coordinates[1].x);
      const x2 = Math.max(coordinates[0].x, coordinates[1].x);
      const y1 = Math.min(coordinates[0].y, coordinates[1].y);
      const y2 = Math.max(coordinates[0].y, coordinates[1].y);
      return [{
        type: 'rect',
        attrs: { x: x1, y: y1, width: Math.max(4, x2 - x1), height: Math.max(2, y2 - y1) },
        styles: { style: 'stroke_fill', color: 'rgba(38,166,154,0.18)', borderColor: '#26a69a', borderSize: 1 }
      }];
    }
  });
}

function _getChartApi() {
  if (!tvState.klinePro) return null;
  if (typeof tvState.klinePro.getChart === 'function') return tvState.klinePro.getChart();
  if (tvState.klinePro._chart) return tvState.klinePro._chart;
  return null;
}

class QrlStudioDatafeed {
  async searchSymbols(search) {
    const r = await fetch('/api/symbols/search?q=' + encodeURIComponent(search || ''), { headers: authHeaders() });
    if (!r.ok) return [];
    const d = await r.json();
    return (d.symbols || []).map(s => ({
      ticker: s.ticker,
      name: s.name,
      shortName: s.ticker,
      exchange: s.exchange,
      market: s.market,
      priceCurrency: 'USD',
      type: s.source,
      pricePrecision: s.price_precision || 2,
      volumePrecision: 2
    }));
  }
  async getHistoryKLineData(symbol, period) {
    const tf = _periodToTf(period);
    const src = (symbol && symbol.type && ['demo', 'binance', 'yfinance', 'local_csv'].includes(symbol.type))
      ? symbol.type
      : (document.getElementById('chart-source').value || 'demo');
    const sym = (symbol && symbol.ticker) ? symbol.ticker : (document.getElementById('chart-symbol').value.trim() || 'US100.cash');
    document.getElementById('chart-source').value = src;
    document.getElementById('chart-symbol').value = sym;
    document.getElementById('chart-tf').value = tf;
    if (tvState.candles.length && tvState.symbol === sym && tvState.timeframe === tf && tvState.source === src) {
      return _toKlineBars(tvState.candles.slice(0, tvState.cursorIdx + 1));
    }
    const r = await fetch('/api/chart/load', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({
        source: src,
        symbol: sym,
        timeframe: tf,
        limit: Number(document.getElementById('chart-limit').value || 250),
        file_path: document.getElementById('chart-file').value.trim() || null
      })
    });
    if (!r.ok) return [];
    const data = await r.json();
    _applyLoadedChartData(data);
    return _toKlineBars(tvState.candles.slice(0, tvState.cursorIdx + 1));
  }
  subscribe(symbol, period, callback) {
    tvState.datafeedCallback = callback;
    if (tvState.liveWs) { try { tvState.liveWs.close(); } catch (e) {} tvState.liveWs = null; }
    if (symbol && symbol.type === 'binance') {
      const pair = String(symbol.ticker).toLowerCase().replace(/[^a-z0-9]/g, '');
      const interval = (period && period.text ? period.text : '15m').toLowerCase();
      try {
        const ws = new WebSocket('wss://stream.binance.com:9443/ws/' + pair + '@kline_' + interval);
        ws.onmessage = ev => {
          try {
            const msg = JSON.parse(ev.data);
            if (!msg.k) return;
            const k = msg.k;
            const bar = {
              timestamp: Number(k.t),
              open: Number(k.o),
              high: Number(k.h),
              low: Number(k.l),
              close: Number(k.c),
              volume: Number(k.v)
            };
            callback(bar);
            _onPriceUpdate(bar.close);
          } catch (err) {}
        };
        tvState.liveWs = ws;
      } catch (e) {}
    }
  }
  unsubscribe() {
    if (tvState.liveWs) { try { tvState.liveWs.close(); } catch (e) {} tvState.liveWs = null; }
    tvState.datafeedCallback = null;
  }
}

function _ensureKlinePro() {
  const host = document.getElementById('kline-pro-host');
  const fallback = document.getElementById('tv-canvas');
  const badge = document.getElementById('chart-engine-badge');
  if (!hasKlinePro() || !host) {
    if (host) host.style.display = 'none';
    if (fallback) fallback.style.display = 'block';
    if (badge) { badge.className = 'badge b-warn'; badge.textContent = 'Canvas Fallback'; }
    return null;
  }
  _registerQrlKlineExtensions();
  host.style.display = 'block';
  if (fallback) fallback.style.display = 'none';
  if (badge) { badge.className = 'badge b-ok'; badge.textContent = 'KLineChart Pro'; }
  if (tvState.klinePro) return tvState.klinePro;
  tvState.klinePro = new window.klinechartspro.KLineChartPro({
    container: host,
    symbol: {
      exchange: tvState.source === 'binance' ? 'BINANCE' : 'QRL',
      market: tvState.source === 'binance' ? 'crypto' : 'index',
      name: tvState.symbol,
      shortName: tvState.symbol,
      ticker: tvState.symbol,
      priceCurrency: 'USD',
      type: tvState.source,
      pricePrecision: 2,
      volumePrecision: 2
    },
    period: _tfToPeriod(tvState.timeframe),
    subIndicators: ['VOL'],
    mainIndicators: ['EMA'],
    theme: tvState.theme,
    locale: 'en-US',
    datafeed: new QrlStudioDatafeed()
  });
  return tvState.klinePro;
}

function _applyLoadedChartData(data) {
  tvState.candles = data.candles || [];
  tvState.overlays = data.overlays || { ema20: [], ema50: [], bb_upper: [], bb_lower: [], fvg_zones: [], swings: [] };
  tvState.indicators = data.indicators || {};
  tvState.symbol = data.symbol || 'US100.cash';
  tvState.source = data.source || 'demo';
  tvState.timeframe = data.timeframe || 'M15';
  tvState.markers = [];
  tvState.trades = [];
  tvState.openPos = null;
  tvState.equity = [100000];
  tvState.drawdown = [0];
  tvState.cursorIdx = Math.max(0, tvState.candles.length - 1);
  _syncReplayControls();
  renderTearsheet(null);

  if (tvState.candles.length) {
    const last = tvState.candles[tvState.cursorIdx].close;
    document.getElementById('ord-entry').value = last.toFixed(2);
    document.getElementById('ord-sl').value = (last * 0.995).toFixed(2);
    document.getElementById('ord-tp').value = (last * 1.01).toFixed(2);
    document.getElementById('al-symbol').value = tvState.symbol;
    document.getElementById('al-price').value = last.toFixed(2);
    document.getElementById('chart-hud').textContent = tvState.symbol + ' ' + tvState.timeframe + ' · ' + last.toFixed(2);
    updateRrBadge();
  }
  const badge = document.getElementById('data-mode-badge');
  if (badge) {
    badge.className = data.is_synthetic_demo ? 'badge b-warn' : 'badge b-ok';
    badge.textContent = data.is_synthetic_demo ? 'DEMO' : data.source.toUpperCase();
  }
  const s = data.summary || {};
  const sumEl = document.getElementById('data-summary');
  if (sumEl) {
    sumEl.innerHTML =
      '<div><b>' + data.symbol + ' (' + data.timeframe + ')</b> &middot; ' + data.bar_count + ' bars</div>' +
      '<div>Range: ' + (s.first_label || '-') + ' &rarr; ' + (s.last_label || '-') + '</div>' +
      '<div>High / Low: ' + s.max_price + ' / ' + s.min_price + '</div>' +
      '<div>Return: <b>' + s.total_return_pct + '%</b> &middot; Avg Range: ' + s.avg_bar_range_pct + '%</div>' +
      '<div>Causal FVGs: <b>' + s.fvg_count + '</b> &middot; Swings: <b>' + s.swing_count + '</b></div>';
  }
  renderValuationKpis({ final_equity: 100000, net_pnl_usd: 0, return_pct: 0, max_drawdown_pct: 0, sharpe_ratio: 0, win_rate_pct: 0, profit_factor: 0, expectancy_usd: 0 });
  renderTradeLedger([]);
  refreshDom();
}

function _syncReplayControls() {
  const slider = document.getElementById('replay-slider');
  const pos = document.getElementById('replay-pos');
  const total = Math.max(1, tvState.candles.length);
  const cur = Math.min(total, tvState.cursorIdx + 1);
  if (slider) { slider.max = String(total); slider.value = String(cur); }
  if (pos) { pos.textContent = cur + '/' + total; }
}

function _pushBarsToKlinePro() {
  const api = _getChartApi();
  if (!api || !tvState.candles.length) return;
  const bars = _toKlineBars(tvState.candles.slice(0, tvState.cursorIdx + 1));
  if (typeof api.applyNewData === 'function') {
    api.applyNewData(bars, false);
  }
}

async function fetchChart() {
  const payload = {
    source: document.getElementById('chart-source').value,
    symbol: document.getElementById('chart-symbol').value.trim(),
    timeframe: document.getElementById('chart-tf').value,
    limit: Number(document.getElementById('chart-limit').value || 250),
    file_path: document.getElementById('chart-file').value.trim() || null
  };
  const r = await fetch('/api/chart/load', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(payload)
  });
  const data = await r.json();
  if (!r.ok) {
    document.getElementById('order-msg').textContent = 'Error: ' + (data.error || 'failed to load chart');
    showToast('Chart load error: ' + (data.error || 'failed'), 'warn');
    return;
  }
  _applyLoadedChartData(data);
  const kp = _ensureKlinePro();
  if (kp && typeof kp.setSymbol === 'function') {
    kp.setSymbol({
      exchange: tvState.source === 'binance' ? 'BINANCE' : 'QRL',
      market: tvState.source === 'binance' ? 'crypto' : 'index',
      name: tvState.symbol,
      shortName: tvState.symbol,
      ticker: tvState.symbol,
      priceCurrency: 'USD',
      type: tvState.source,
      pricePrecision: 2,
      volumePrecision: 2
    });
    if (typeof kp.setPeriod === 'function') kp.setPeriod(_tfToPeriod(tvState.timeframe));
    setTimeout(() => { _pushBarsToKlinePro(); _syncChartOverlays(); }, 180);
  }
  drawCharts();
}

function plotModelIndicatorOnChart(audit) {
  if (!audit || !audit.values || !audit.timestamps) return;
  const map = {};
  for (let i = 0; i < audit.timestamps.length; i++) {
    map[audit.timestamps[i]] = audit.values[i];
  }
  tvState.customSeriesMap = map;
  const api = _getChartApi();
  if (api && typeof api.createIndicator === 'function') {
    const isMain = audit.pane === 'main';
    api.createIndicator(
      'QRL_MODEL',
      isMain,
      isMain ? { id: 'candle_pane' } : { id: 'qrl_model_pane', height: 110 }
    );
  }
  showToast('Plotted model indicator: ' + audit.name + ' (' + (audit.causal_passed ? 'CAUSAL PASS' : 'LEAK') + ')', 'ok');
}

async function quickPlotModelIndicator() {
  const sel = document.getElementById('model-ind-select');
  if (!sel || !sel.value) return;
  const f = (window._labFeatures || _labFeatures || []).find(x => x.name === sel.value);
  if (!f) return;
  await evaluateLabFeature(true, {
    name: f.name,
    expression: f.expression,
    pane: f.pane || 'sub',
    symbol: tvState.symbol,
    timeframe: tvState.timeframe
  });
}

function addQuickRrOverlay(side) {
  if (!tvState.candles.length) return;
  const last = tvState.candles[tvState.cursorIdx];
  const p = Number(last.close);
  const sl = side === 'long' ? p * 0.995 : p * 1.005;
  const tp = side === 'long' ? p * 1.01 : p * 0.99;
  setOrderSide(side);
  document.getElementById('ord-entry').value = p.toFixed(2);
  document.getElementById('ord-sl').value = sl.toFixed(2);
  document.getElementById('ord-tp').value = tp.toFixed(2);
  updateRrBadge();
  const api = _getChartApi();
  if (api && typeof api.createOverlay === 'function') {
    const t1 = Math.max(0, tvState.cursorIdx - 8);
    api.createOverlay({
      name: 'qrlPositionBox',
      points: [
        { timestamp: tvState.candles[t1].time * 1000, value: tp },
        { timestamp: last.time * 1000, value: sl }
      ]
    });
  }
  showToast((side === 'long' ? 'Long' : 'Short') + ' R:R ticket ready @ ' + p.toFixed(2), 'ok');
}

function _syncChartOverlays() {
  const api = _getChartApi();
  if (!api || typeof api.createOverlay !== 'function') return;
  (tvState.activeOverlayIds || []).forEach(id => {
    try { api.removeOverlay(id); } catch (e) {}
  });
  tvState.activeOverlayIds = [];
  if (tvState.openPos) {
    [['entry_price', 'ENTRY'], ['stop_price', 'SL'], ['target_price', 'TP']].forEach(([k]) => {
      const id = api.createOverlay({
        name: 'horizontalStraightLine',
        points: [{ value: Number(tvState.openPos[k]) }]
      });
      if (id) tvState.activeOverlayIds.push(id);
    });
  }
  (tvState.alertRules || []).filter(r => r.active && r.symbol.toUpperCase() === tvState.symbol.toUpperCase()).forEach(r => {
    const id = api.createOverlay({
      name: 'horizontalStraightLine',
      points: [{ value: Number(r.target_price) }]
    });
    if (id) tvState.activeOverlayIds.push(id);
  });
}

let _lastTickPrice = null;
async function _onPriceUpdate(newPrice) {
  const prev = _lastTickPrice == null ? newPrice : _lastTickPrice;
  _lastTickPrice = newPrice;
  document.getElementById('chart-hud').textContent = tvState.symbol + ' ' + tvState.timeframe + ' · ' + Number(newPrice).toFixed(2);
  if (!tvState.alertRules || !tvState.alertRules.some(r => r.active)) return;
  const r = await fetch('/api/alerts/evaluate', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ symbol: tvState.symbol, prev_price: prev, current_price: newPrice })
  });
  if (!r.ok) return;
  const d = await r.json();
  (d.triggered || []).forEach(al => {
    playBeep();
    showToast('ALERT: ' + al.message + ' @ ' + Number(newPrice).toFixed(2), 'warn');
  });
  if (d.triggered && d.triggered.length) refreshAlertRules();
}

function toggleLiveTick() {
  const dot = document.getElementById('live-dot');
  if (tvState.liveTickTimer) {
    clearInterval(tvState.liveTickTimer);
    tvState.liveTickTimer = null;
    if (dot) dot.classList.add('off');
    showToast('Live Tick stopped', 'warn');
    return;
  }
  if (!tvState.candles.length) return;
  if (dot) dot.classList.remove('off');
  showToast('Live Tick started (500ms)', 'ok');
  tvState.liveTickTimer = setInterval(() => {
    const idx = tvState.candles.length - 1;
    const bar = tvState.candles[idx];
    if (!bar) return;
    const step = (Math.random() - 0.495) * (bar.close * 0.0008);
    bar.close = Number((bar.close + step).toFixed(2));
    bar.high = Number(Math.max(bar.high, bar.close).toFixed(2));
    bar.low = Number(Math.min(bar.low, bar.close).toFixed(2));
    bar.volume = Number(((bar.volume || 10) + Math.round(Math.random() * 12)).toFixed(2));
    if (tvState.cursorIdx === idx) {
      if (tvState.datafeedCallback) {
        tvState.datafeedCallback({
          timestamp: bar.time * 1000,
          open: bar.open,
          high: bar.high,
          low: bar.low,
          close: bar.close,
          volume: bar.volume
        });
      } else {
        _pushBarsToKlinePro();
      }
      _onPriceUpdate(bar.close);
    }
  }, 500);
}

function openAlertModal() {
  document.getElementById('alert-modal').classList.add('open');
  refreshAlertRules();
}
function closeAlertModal() {
  document.getElementById('alert-modal').classList.remove('open');
}
async function refreshAlertRules() {
  const r = await fetch('/api/alerts/rules', { headers: authHeaders() });
  if (!r.ok) return;
  const d = await r.json();
  tvState.alertRules = d.rules || [];
  const activeCount = tvState.alertRules.filter(x => x.active).length;
  const cnt = document.getElementById('alert-count');
  if (cnt) cnt.textContent = String(activeCount);
  const body = document.getElementById('alert-rules-body');
  if (body) {
    body.innerHTML = tvState.alertRules.map(x =>
      '<tr><td><b>' + x.symbol + '</b></td><td>' + x.condition + ' ' + x.target_price +
      '</td><td><span class="badge ' + (x.active ? 'b-ok' : 'b-warn') + '">' +
      (x.active ? 'ACTIVE' : ('HIT ' + x.trigger_count)) + '</span></td><td>' +
      '<button class="btn btn-bad btn-sm" onclick="deleteAlertRule(\\'' + x.alert_id + '\\')">&times;</button></td></tr>'
    ).join('') || '<tr><td colspan="4" class="muted">No alerts yet.</td></tr>';
  }
  _syncChartOverlays();
}
async function createAlertRule() {
  const payload = {
    symbol: document.getElementById('al-symbol').value.trim() || tvState.symbol,
    condition: document.getElementById('al-cond').value,
    target_price: Number(document.getElementById('al-price').value),
    message: document.getElementById('al-msg').value.trim(),
    once: document.getElementById('al-once').checked
  };
  const r = await fetch('/api/alerts/rules', {
    method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify(payload)
  });
  if (r.ok) {
    showToast('Alert created for ' + payload.symbol + ' @ ' + payload.target_price, 'ok');
    refreshAlertRules();
  } else {
    const d = await r.json();
    showToast('Alert error: ' + (d.error || 'failed'), 'warn');
  }
}
async function deleteAlertRule(id) {
  await fetch('/api/alerts/rules/delete', {
    method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify({ alert_id: id })
  });
  refreshAlertRules();
}

function updateRiskMeters(val) {
  const dllBar = document.getElementById('dll-bar');
  const tddBar = document.getElementById('tdd-bar');
  const dllLim = Math.max(1, Number((document.getElementById('sb-dll') || {}).value || 2000));
  const tddLim = Math.max(1, Number((document.getElementById('sb-tdd') || {}).value || 3000));
  const netPnl = Number(val.net_pnl_usd || 0);
  const dllPct = Math.min(100, (Math.max(0, -netPnl) / dllLim) * 100);
  if (dllBar) {
    dllBar.style.width = dllPct.toFixed(1) + '%';
    dllBar.className = dllPct >= 70 ? 'bar-fill bar-fill-warn' : 'bar-fill';
  }
  const peakBase = Math.max(100000, Number(val.final_equity || 100000));
  const tddPct = Math.min(100, (Math.max(0, (Number(val.max_drawdown_pct || 0) / 100) * peakBase) / tddLim) * 100);
  if (tddBar) {
    tddBar.style.width = tddPct.toFixed(1) + '%';
    tddBar.className = tddPct >= 70 ? 'bar-fill bar-fill-warn' : 'bar-fill';
  }
}

function renderTearsheet(ts) {
  const el = document.getElementById('tearsheet-strip');
  if (!el) return;
  if (!ts) { el.style.display = 'none'; el.innerHTML = ''; return; }
  const monthlyEntries = Object.entries(ts.monthly_pnl || {});
  const monthlyHtml = monthlyEntries.length
    ? monthlyEntries.map(([m, p]) => {
        const cls = Number(p) >= 0 ? 'pos' : 'neg';
        return '<span class="badge ' + (Number(p) >= 0 ? 'b-ok' : 'b-bad') + '" style="margin-right:4px;">' +
          m + ': <span class="' + cls + '">' + (Number(p) >= 0 ? '+$' : '-$') + Math.abs(Number(p)).toFixed(2) + '</span></span>';
      }).join('')
    : '<span class="muted">No monthly attribution yet.</span>';
  el.style.display = 'block';
  el.innerHTML =
    '<div style="display:flex;flex-wrap:wrap;gap:14px;align-items:center;justify-content:space-between;">' +
      '<div><b>Tearsheet</b> &middot; ' +
        'Win Streak: <b class="pos">' + (ts.max_consecutive_wins || 0) + '</b> &middot; ' +
        'Loss Streak: <b class="neg">' + (ts.max_consecutive_losses || 0) + '</b> &middot; ' +
        'Avg Win: <b class="pos">$' + Number(ts.avg_win_usd || 0).toFixed(2) + '</b> &middot; ' +
        'Avg Loss: <b class="neg">$' + Number(ts.avg_loss_usd || 0).toFixed(2) + '</b>' +
      '</div>' +
      '<div>' + monthlyHtml + '</div>' +
    '</div>';
}

function renderValuationKpis(val) {
  const el = document.getElementById('val-kpis');
  if (!el || !val) return;
  const pnlCls = val.net_pnl_usd > 0 ? 'pos' : (val.net_pnl_usd < 0 ? 'neg' : 'neu');
  const items = [
    ['Final Equity', '$' + Number(val.final_equity).toLocaleString(), 'neu'],
    ['Net PnL', (val.net_pnl_usd >= 0 ? '+$' : '-$') + Math.abs(val.net_pnl_usd).toFixed(2), pnlCls],
    ['Return', (val.return_pct >= 0 ? '+' : '') + val.return_pct + '%', pnlCls],
    ['Max Drawdown', '-' + val.max_drawdown_pct + '%', val.max_drawdown_pct > 5 ? 'neg' : 'neu'],
    ['Sharpe Ratio', val.sharpe_ratio, val.sharpe_ratio >= 1 ? 'pos' : 'neu'],
    ['Win Rate', val.win_rate_pct + '%', val.win_rate_pct >= 50 ? 'pos' : 'neu'],
    ['Profit Factor', val.profit_factor, val.profit_factor >= 1.2 ? 'pos' : 'neu'],
    ['Expectancy', '$' + val.expectancy_usd, val.expectancy_usd > 0 ? 'pos' : 'neg']
  ];
  el.innerHTML = items.map(([l, v, c]) => '<div class="kpi-box"><div class="lbl">' + l + '</div><div class="val ' + c + '">' + v + '</div></div>').join('');
  updateRiskMeters(val);
}

function renderTradeLedger(trades) {
  document.getElementById('ledger-count').textContent = trades.length + ' trades';
  const body = document.getElementById('trade-ledger-body');
  if (!trades.length) {
    body.innerHTML = '<tr><td colspan="9" class="muted">No closed trades yet.</td></tr>';
    return;
  }
  body.innerHTML = trades.slice().reverse().map(t => {
    const pCls = t.pnl_usd >= 0 ? 'pos' : 'neg';
    const sBadge = t.side === 'long' ? '<span class="badge b-ok">LONG</span>' : '<span class="badge b-bad">SHORT</span>';
    return '<tr><td>' + t.trade_id + '</td><td>' + t.mode + '</td><td>' + sBadge + '</td><td>' + t.entry_price +
      '</td><td>' + t.exit_price + '</td><td>' + t.qty + '</td><td class="' + pCls + '">' +
      (t.pnl_usd >= 0 ? '+' : '') + t.pnl_usd.toFixed(2) + '</td><td class="' + pCls + '">' +
      t.r_multiple.toFixed(2) + 'R</td><td>' + t.exit_reason + '</td></tr>';
  }).join('');
}

async function refreshDom() {
  const el = document.getElementById('dom-ladder');
  if (!el) return;
  const r = await fetch('/api/dom', { headers: authHeaders() });
  const d = await r.json();
  const asks = (d.asks || []).map(a => '<div class="dom-row dom-ask" onclick="setOrdEntryPrice(' + a.price + ')"><span></span><span>' + a.price.toFixed(2) + '</span><span style="text-align:right;">' + a.size + '</span></div>').join('');
  const bids = (d.bids || []).map(b => '<div class="dom-row dom-bid" onclick="setOrdEntryPrice(' + b.price + ')"><span>' + b.size + '</span><span>' + b.price.toFixed(2) + '</span><span></span></div>').join('');
  el.innerHTML = asks + '<div class="dom-mid">MID ' + d.mid_price.toFixed(2) + '</div>' + bids;
}

async function sweepDom(isBuy) {
  const qty = Math.max(1, Number((document.getElementById('dom-sweep-qty') || {}).value || 5));
  const r = await fetch('/api/dom/sweep', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ is_buy: Boolean(isBuy), qty: qty })
  });
  const d = await r.json();
  const msg = document.getElementById('dom-sweep-msg');
  if (!msg) return;
  if (!r.ok) { msg.innerHTML = '<span class="neg">' + (d.error || 'DOM sweep failed') + '</span>'; return; }
  msg.innerHTML = '<span class="badge ' + (isBuy ? 'b-ok' : 'b-bad') + '">' + (isBuy ? 'BUY' : 'SELL') +
    '</span> Filled: <b>' + d.filled_qty + '</b> / ' + qty +
    (d.avg_price != null ? (' @ <b>' + d.avg_price + '</b>') : '') +
    ' &middot; Engine: <code>' + d.backend + '</code>';
}

async function runAutoBacktest() {
  if (!tvState.candles.length) await fetchChart();
  const strat = document.getElementById('bt-strategy').value;
  const r = await fetch('/api/backtest/run', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ strategy: strat, initial_equity: 100000, risk_per_trade_pct: 0.01, rr_ratio: 2.0 })
  });
  const data = await r.json();
  if (!r.ok) { document.getElementById('order-msg').textContent = 'Error: ' + data.error; return; }
  tvState.markers = data.markers || [];
  tvState.trades = data.trades || [];
  tvState.equity = data.equity_curve || [100000];
  tvState.drawdown = data.drawdown_curve || [0];
  tvState.cursorIdx = Math.max(0, tvState.candles.length - 1);
  _syncReplayControls();
  renderValuationKpis(data.valuation);
  renderTearsheet(data.tearsheet);
  renderTradeLedger(tvState.trades);
  drawCharts();
  showToast('Backtest complete: ' + tvState.trades.length + ' trades', 'ok');
}

async function scrubReplay(val) {
  if (!tvState.candles.length) return;
  tvState.cursorIdx = Math.max(0, Math.min(tvState.candles.length - 1, Number(val) - 1));
  _syncReplayControls();
  _pushBarsToKlinePro();
  drawEquityCurve();
}

async function replayStep() {
  if (!tvState.candles.length) return;
  const next = Math.min(tvState.candles.length - 1, tvState.cursorIdx + 1);
  const r = await fetch('/api/trade/replay-step', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ bar_idx: next })
  });
  const data = await r.json();
  tvState.cursorIdx = data.cursor_idx;
  tvState.openPos = data.open_position;
  tvState.trades = data.trades || [];
  tvState.equity = data.equity_curve || [100000];
  tvState.drawdown = data.drawdown_curve || [0];
  _syncReplayControls();
  renderValuationKpis(data.valuation);
  renderTradeLedger(tvState.trades);
  _pushBarsToKlinePro();
  _syncChartOverlays();
  drawEquityCurve();
  const bar = tvState.candles[tvState.cursorIdx];
  if (bar) _onPriceUpdate(bar.close);
  if (tvState.cursorIdx >= tvState.candles.length - 1 && tvState.timer) toggleReplay();
}

function replayBack() {
  tvState.cursorIdx = Math.max(0, tvState.cursorIdx - 1);
  _syncReplayControls();
  _pushBarsToKlinePro();
  drawCharts();
}

function toggleReplay() {
  const btn = document.getElementById('btn-play');
  if (tvState.timer) {
    clearInterval(tvState.timer); tvState.timer = null; btn.innerHTML = '&#9654; Play';
  } else {
    if (tvState.cursorIdx >= tvState.candles.length - 1) tvState.cursorIdx = Math.min(20, tvState.candles.length - 1);
    tvState.timer = setInterval(replayStep, Number(document.getElementById('replay-speed').value || 180));
    btn.innerHTML = '&#9208; Pause';
  }
}

async function resetPaper() {
  if (tvState.timer) toggleReplay();
  const r = await fetch('/api/trade/reset', { method: 'POST', headers: authHeaders() });
  const data = await r.json();
  tvState.openPos = null; tvState.trades = []; tvState.markers = [];
  tvState.equity = data.equity_curve || [100000]; tvState.drawdown = [0];
  tvState.cursorIdx = Math.min(40, Math.max(0, tvState.candles.length - 1));
  _syncReplayControls();
  renderValuationKpis(data.valuation); renderTradeLedger([]); renderTearsheet(null);
  document.getElementById('order-msg').textContent = 'Paper session reset.';
  _pushBarsToKlinePro();
  _syncChartOverlays();
  drawCharts();
}

async function submitManualOrder() {
  const payload = {
    action: 'open',
    side: document.getElementById('ord-side').value,
    bar_idx: tvState.cursorIdx,
    entry_price: Number(document.getElementById('ord-entry').value),
    stop_price: Number(document.getElementById('ord-sl').value),
    target_price: Number(document.getElementById('ord-tp').value),
    qty: Number(document.getElementById('ord-qty').value)
  };
  const r = await fetch('/api/trade/manual', {
    method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify(payload)
  });
  const data = await r.json();
  if (!r.ok) { document.getElementById('order-msg').textContent = 'Rejected: ' + data.error; return; }
  tvState.openPos = data.open_position;
  document.getElementById('order-msg').innerHTML = '<span class="badge b-ok">OPEN ' + data.open_position.side.toUpperCase() + '</span> @ ' + data.open_position.entry_price;
  renderValuationKpis(data.valuation);
  _syncChartOverlays();
  drawEquityCurve();
}

async function closeManualOrder() {
  const r = await fetch('/api/trade/manual', {
    method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify({ action: 'close', bar_idx: tvState.cursorIdx })
  });
  const data = await r.json();
  if (!r.ok) { document.getElementById('order-msg').textContent = data.error; return; }
  tvState.openPos = null; tvState.trades = data.trades || []; tvState.equity = data.equity_curve || [100000];
  document.getElementById('order-msg').textContent = 'Position flattened.';
  renderValuationKpis(data.valuation); renderTradeLedger(tvState.trades); _syncChartOverlays(); drawEquityCurve();
}

function drawEquityCurve() {
  const eqC = document.getElementById('eq-canvas');
  if (!eqC) return;
  eqC.width = eqC.clientWidth || 900;
  const ectx = eqC.getContext('2d');
  const left = 10, right = eqC.width - 20;
  ectx.clearRect(0, 0, eqC.width, eqC.height);
  const eq = tvState.equity.length ? tvState.equity : [100000];
  let eMin = Math.min(...eq), eMax = Math.max(...eq);
  if (eMax === eMin) { eMin -= 100; eMax += 100; }
  ectx.strokeStyle = '#38bdf8'; ectx.lineWidth = 1.8; ectx.beginPath();
  eq.forEach((v, i) => {
    const x = left + (i / Math.max(eq.length - 1, 1)) * (right - left);
    const y = (eqC.height - 16) - ((v - eMin) / (eMax - eMin)) * (eqC.height - 32);
    if (i === 0) ectx.moveTo(x, y); else ectx.lineTo(x, y);
  });
  ectx.stroke();
  ectx.fillStyle = tvState.theme === 'light' ? '#334155' : '#94a3b8';
  ectx.font = '11px monospace';
  ectx.fillText('Equity Curve: $' + eq[eq.length - 1].toLocaleString(undefined, { minimumFractionDigits: 2 }), left + 6, 15);
}

function _drawCanvasFallback() {
  const canvas = document.getElementById('tv-canvas');
  if (!canvas || !tvState.candles.length) return;
  canvas.style.display = 'block';
  const width = canvas.clientWidth || 900;
  canvas.width = width;
  const height = canvas.height;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, width, height);
  const slice = tvState.candles.slice(Math.max(0, tvState.cursorIdx - 119), tvState.cursorIdx + 1);
  if (!slice.length) return;
  let minP = Infinity, maxP = -Infinity;
  slice.forEach(c => { minP = Math.min(minP, c.low); maxP = Math.max(maxP, c.high); });
  const pad = (maxP - minP) * 0.08 || 1; minP -= pad; maxP += pad;
  const stepX = (width - 78) / Math.max(slice.length, 1);
  const yOf = p => (height - 26) - ((p - minP) / (maxP - minP)) * (height - 42);
  slice.forEach((c, i) => {
    const x = 10 + (i + 0.5) * stepX;
    const col = c.close >= c.open ? '#26a69a' : '#ef5350';
    ctx.strokeStyle = col; ctx.fillStyle = col;
    ctx.beginPath(); ctx.moveTo(x, yOf(c.high)); ctx.lineTo(x, yOf(c.low)); ctx.stroke();
    const w = Math.max(2, stepX * 0.65);
    ctx.fillRect(x - w / 2, yOf(Math.max(c.open, c.close)), w, Math.max(1.5, Math.abs(yOf(c.open) - yOf(c.close))));
  });
}

function drawCharts() {
  if (!tvState.candles.length) return;
  if (hasKlinePro()) {
    _ensureKlinePro();
    _pushBarsToKlinePro();
    _syncChartOverlays();
  } else {
    _drawCanvasFallback();
  }
  drawEquityCurve();
}
"""
