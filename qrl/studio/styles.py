"""CSS design tokens and layout styles for QRL Studio v2 (zero external CDN)."""

from __future__ import annotations

STUDIO_CSS = """
:root {
  --bg: #131722;
  --surface: #1e222d;
  --panel: #181c27;
  --card: #242936;
  --border: #2a2e39;
  --text: #d1d4dc;
  --muted: #787b86;
  --accent: #2962ff;
  --accent-dim: rgba(41, 98, 255, 0.16);
  --ok: #26a69a;
  --ok-dim: rgba(38, 166, 154, 0.16);
  --warn: #f59e0b;
  --bad: #ef5350;
  --bad-dim: rgba(239, 83, 80, 0.16);
  --purple: #ab47bc;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  font-size: 13px;
  line-height: 1.45;
  display: flex;
  flex-direction: column;
  min-height: 100vh;
}
header.topbar {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 0 18px;
  height: 54px;
  display: flex;
  align-items: center;
  gap: 18px;
  position: sticky;
  top: 0;
  z-index: 20;
}
.brand {
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 700;
  font-size: 15px;
  letter-spacing: 0.2px;
  color: #f8fafc;
  white-space: nowrap;
}
.brand-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: linear-gradient(135deg, var(--accent), var(--ok));
  box-shadow: 0 0 10px rgba(56, 189, 248, 0.7);
}
nav.tabs {
  display: flex;
  gap: 4px;
  flex: 1;
  overflow-x: auto;
}
nav.tabs button {
  background: transparent;
  border: 1px solid transparent;
  color: var(--muted);
  padding: 6px 10px;
  border-radius: 7px;
  cursor: pointer;
  font-size: 12.5px;
  font-weight: 500;
  white-space: nowrap;
  transition: all 0.12s ease;
}
nav.tabs button:hover { color: var(--text); background: var(--card); }
nav.tabs button.active {
  color: var(--accent);
  background: var(--accent-dim);
  border-color: rgba(56, 189, 248, 0.35);
}
.hw-pill {
  display: flex;
  align-items: center;
  gap: 8px;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 4px 11px;
  font-size: 11.5px;
  color: var(--text);
  white-space: nowrap;
}
.dot-ok { width: 8px; height: 8px; border-radius: 50%; background: var(--ok); display: inline-block; }
.dot-warn { width: 8px; height: 8px; border-radius: 50%; background: var(--warn); display: inline-block; }
main.shell { padding: 14px 18px 28px; flex: 1; max-width: 1680px; width: 100%; margin: 0 auto; }
section.workspace { display: none; }
section.workspace.active { display: block; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px;
  margin-bottom: 12px;
}
.card h3 {
  margin: 0 0 10px 0;
  font-size: 13px;
  font-weight: 600;
  color: #f1f5f9;
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.split-terminal { display: grid; grid-template-columns: 1fr 330px; gap: 12px; align-items: start; }
.split-terminal.drawer-collapsed { grid-template-columns: 1fr; }
#trade-drawer.hidden { display: none; }
#kline-pro-host {
  width: 100%;
  height: 600px;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  background: #131722;
}
.tv-action-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 8px;
}
.tv-modal-backdrop {
  display: none;
  position: fixed;
  inset: 0;
  background: rgba(2, 6, 23, 0.72);
  z-index: 80;
  align-items: center;
  justify-content: center;
}
.tv-modal-backdrop.open { display: flex; }
.tv-modal {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px;
  width: min(520px, 92vw);
  max-height: 82vh;
  overflow: auto;
}
.toast-box {
  position: fixed;
  right: 18px;
  bottom: 18px;
  z-index: 95;
  display: flex;
  flex-direction: column;
  gap: 8px;
  pointer-events: none;
}
.toast-item {
  background: var(--card);
  border: 1px solid var(--accent);
  color: var(--text);
  border-radius: 8px;
  padding: 10px 14px;
  font-size: 12.5px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
}
body.light-theme {
  --bg: #f1f5f9;
  --surface: #ffffff;
  --panel: #f8fafc;
  --card: #e2e8f0;
  --border: #cbd5e1;
  --text: #0f172a;
  --muted: #475569;
}
body.light-theme .card h3,
body.light-theme .brand { color: #0f172a; }
.klinecharts-pro-watermark { display: none !important; }
.live-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--ok); display: inline-block; margin-right: 4px; }
.live-dot.off { background: var(--muted); }
.split-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; align-items: start; }
.split-train { display: grid; grid-template-columns: 400px 1fr; gap: 12px; align-items: start; }
@media (max-width: 1100px) {
  .split-terminal, .split-2, .split-train { grid-template-columns: 1fr; }
}
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
  gap: 8px;
  margin-bottom: 12px;
}
.kpi-box {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 9px 11px;
}
.kpi-box .lbl { font-size: 11px; color: var(--muted); }
.kpi-box .val { font-size: 16px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
.pos { color: var(--ok); }
.neg { color: var(--bad); }
.neu { color: var(--accent); }
.toolbar { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 8px; }
.field { display: flex; flex-direction: column; gap: 3px; min-width: 110px; }
.field label { font-size: 11px; color: var(--muted); }
input, select {
  background: var(--bg);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 6px 8px;
  font-size: 12.5px;
  font-family: inherit;
}
input:focus, select:focus { outline: none; border-color: var(--accent); }
.btn {
  background: var(--accent);
  color: #06101e;
  border: none;
  border-radius: 6px;
  padding: 7px 12px;
  font-weight: 600;
  font-size: 12.5px;
  cursor: pointer;
  white-space: nowrap;
}
.btn:hover { filter: brightness(1.08); }
.btn-sec { background: var(--card); color: var(--text); border: 1px solid var(--border); }
.btn-ok { background: var(--ok); color: #052e16; }
.btn-bad { background: var(--bad); color: #fff; }
.btn-sm { padding: 4px 9px; font-size: 11.5px; }
.tool-btn.active { background: var(--accent-dim); color: var(--accent); border-color: var(--accent); }
.chk { display: inline-flex; align-items: center; gap: 4px; font-size: 12px; color: var(--muted); cursor: pointer; }
.chk input { margin: 0; accent-color: var(--accent); }
table.grid { width: 100%; border-collapse: collapse; font-size: 12px; }
table.grid th {
  text-align: left;
  color: var(--muted);
  font-weight: 500;
  padding: 6px 8px;
  border-bottom: 1px solid var(--border);
  position: sticky;
  top: 0;
  background: var(--surface);
}
table.grid td { padding: 6px 8px; border-bottom: 1px solid rgba(37, 52, 81, 0.55); font-variant-numeric: tabular-nums; }
table.grid tr:hover td { background: rgba(56, 189, 248, 0.05); }
.scroll-box { max-height: 260px; overflow: auto; border: 1px solid var(--border); border-radius: 6px; }
.badge {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
}
.b-ok { background: var(--ok-dim); color: var(--ok); }
.b-bad { background: var(--bad-dim); color: var(--bad); }
.b-info { background: var(--accent-dim); color: var(--accent); }
.b-warn { background: rgba(245, 158, 11, 0.16); color: var(--warn); }
.bar-track { height: 8px; background: var(--bg); border-radius: 999px; overflow: hidden; margin-top: 6px; border: 1px solid var(--border); }
.bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--ok)); border-radius: 999px; }
.bar-fill-warn { background: linear-gradient(90deg, var(--warn), var(--bad)); }
.log-box {
  background: #020617;
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 10px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11.5px;
  max-height: 240px;
  overflow: auto;
  white-space: pre-wrap;
  color: #cbd5e1;
}
.banner {
  padding: 9px 12px;
  border-radius: 7px;
  font-size: 12.5px;
  margin-bottom: 10px;
  border: 1px solid var(--border);
  background: var(--panel);
}
.banner-ok { background: var(--ok-dim); border-color: rgba(34, 197, 94, 0.4); color: #86efac; }
.banner-bad { background: var(--bad-dim); border-color: rgba(239, 68, 68, 0.4); color: #fca5a5; }
.banner-warn { background: rgba(245, 158, 11, 0.14); border-color: rgba(245, 158, 11, 0.4); color: #fcd34d; }
.form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.muted { color: var(--muted); font-size: 11.5px; }
.cmd-copy {
  background: #020617;
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px 10px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11.5px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}
canvas.chart {
  width: 100%;
  background: #131722;
  border: 1px solid var(--border);
  border-radius: 6px;
  display: block;
}
.chart-wrap { position: relative; width: 100%; height: 430px; background: #131722; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
.dom-row { display: grid; grid-template-columns: 1fr 1fr 1fr; padding: 3px 8px; font-family: ui-monospace, monospace; font-size: 11.5px; cursor: pointer; border-bottom: 1px solid rgba(42,46,57,0.5); }
.dom-row:hover { background: rgba(41,98,255,0.18); }
.dom-ask { background: rgba(239,83,80,0.09); color: #ef9a9a; }
.dom-bid { background: rgba(38,166,154,0.09); color: #80cbc4; }
.dom-mid { background: var(--card); color: #f8fafc; font-weight: 700; text-align: center; padding: 4px; font-size: 12px; }
.rule-row { display: grid; grid-template-columns: 1fr 130px 1fr 34px; gap: 6px; align-items: center; margin-bottom: 6px; }
.qty-chip { background: var(--card); border: 1px solid var(--border); color: var(--text); border-radius: 4px; padding: 4px 0; cursor: pointer; font-weight: 600; font-size: 11.5px; }
.qty-chip:hover { border-color: var(--accent); color: #fff; }
.risk-meter { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; margin-bottom: 8px; }
"""
