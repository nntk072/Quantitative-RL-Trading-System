"""Polished QuantConnect + TradingView single-page HTML for QRL Studio v2 (zero CDN)."""

from __future__ import annotations

from .chart_ui import CHART_JS, CHART_PANEL_HTML
from .styles import STUDIO_CSS

_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>QRL Studio — TradingView Research Terminal, Feature Lab &amp; RL Training</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@klinecharts/pro@0.1.1/dist/klinecharts-pro.css" />
  <script src="https://cdn.jsdelivr.net/npm/klinecharts@9.8.12/dist/umd/klinecharts.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/@klinecharts/pro@0.1.1/dist/klinecharts-pro.umd.js"></script>
  <style>__CSS__</style>
</head>
<body>
  <header class="topbar">
    <div class="brand"><span class="brand-dot"></span><span>QRL Studio</span></div>
    <nav class="tabs">
      <button class="active" onclick="showTab('terminal', this)">Terminal</button>
      <button onclick="showTab('builder', this)">Strategy Builder</button>
      <button onclick="showTab('train', this)">Train</button>
      <button onclick="showTab('compute', this)">Compute</button>
      <button onclick="showTab('data', this)">Data</button>
      <button onclick="showTab('ops', this)">Live Ops</button>
    </nav>
    <div style="display:flex;align-items:center;gap:8px;">
      <input id="auth-token" type="password" placeholder="API Token (opt)" style="width:128px;padding:4px 8px;font-size:11.5px;" />
      <div class="hw-pill" id="hw-pill"><span class="dot-ok"></span><span>Detecting hardware...</span></div>
    </div>
  </header>

  <main class="shell">
    __CHART_PANEL__

    <section id="tab-builder" class="workspace">
      <div class="split-2">
        <div class="card">
          <h3><span>Composer-Style No-Code Strategy Builder</span><span class="badge b-ok">Zero Code</span></h3>
          <div class="muted" style="margin-bottom:8px;">Click a preset or add your own indicator rules, then run &amp; plot directly on the TradingView chart.</div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px;">
            <button class="btn btn-sec btn-sm" onclick="applyPreset('ema_cross')">Preset: EMA Cross</button>
            <button class="btn btn-sec btn-sm" onclick="applyPreset('rsi_rev')">Preset: RSI Reversal</button>
            <button class="btn btn-sec btn-sm" onclick="applyPreset('vwap_pull')">Preset: VWAP Pullback</button>
            <button class="btn btn-sec btn-sm" onclick="applyPreset('bb_break')">Preset: Bollinger Breakout</button>
          </div>
          <div style="display:flex;gap:6px;align-items:center;margin-bottom:8px;">
            <select id="sb-saved-presets" style="flex:1;"><option value="">Saved presets...</option></select>
            <button class="btn btn-sec btn-sm" onclick="loadSavedPreset()">Load</button>
            <button class="btn btn-sec btn-sm" onclick="saveCurrentPreset()">Save Preset</button>
          </div>
          <datalist id="sb-operands">
            <option value="close"></option>
            <option value="ema_fast"></option>
            <option value="ema_slow"></option>
            <option value="sma20"></option>
            <option value="vwap"></option>
            <option value="rsi14"></option>
            <option value="macd"></option>
            <option value="macd_signal"></option>
            <option value="bb_upper"></option>
            <option value="bb_lower"></option>
            <option value="30"></option>
            <option value="70"></option>
            <option value="0"></option>
          </datalist>
          <div class="form-grid" style="margin-bottom:8px;">
            <div class="field"><label>Strategy Name</label><input id="sb-name" value="My Visual Strategy" /></div>
            <div class="field"><label>Rule Combine</label><select id="sb-combine"><option value="and">ALL rules (AND)</option><option value="or">ANY rule (OR)</option></select></div>
          </div>
          <div class="muted" style="font-weight:600;margin-bottom:4px;">LONG Entry Rules</div>
          <div id="sb-long-rules"></div>
          <button class="btn btn-sec btn-sm" style="margin-bottom:10px;" onclick="addRuleRow('long', 'ema_fast', 'crosses_above', 'ema_slow')">+ Add Long Rule</button>
          <div class="muted" style="font-weight:600;margin-bottom:4px;">SHORT Entry Rules</div>
          <div id="sb-short-rules"></div>
          <button class="btn btn-sec btn-sm" style="margin-bottom:10px;" onclick="addRuleRow('short', 'ema_fast', 'crosses_below', 'ema_slow')">+ Add Short Rule</button>
        </div>

        <div class="card">
          <h3><span>TopstepX Account Risk &amp; Bracket Rules</span><span id="sb-risk-badge" class="badge b-ok">SAFE</span></h3>
          <div class="form-grid">
            <div class="field"><label>Initial Equity ($)</label><input id="sb-eq" type="number" value="100000" /></div>
            <div class="field"><label>Risk Per Trade (%)</label><input id="sb-risk-pct" type="number" step="0.1" value="1.0" /></div>
            <div class="field"><label>Stop ATR Mult</label><input id="sb-atr-mult" type="number" step="0.1" value="1.5" /></div>
            <div class="field"><label>Reward : Risk Ratio</label><input id="sb-rr" type="number" step="0.1" value="2.0" /></div>
            <div class="field"><label>Daily Loss Limit ($)</label><input id="sb-dll" type="number" value="2000" /></div>
            <div class="field"><label>Trailing Max DD ($)</label><input id="sb-tdd" type="number" value="3000" /></div>
          </div>
          <button class="btn btn-ok" style="width:100%;margin-top:12px;" onclick="runCustomStrategy()">Run Strategy &amp; Plot on TradingView Chart</button>
          <div id="sb-result" class="muted" style="margin-top:10px;">Configure rules on the left and click Run.</div>
        </div>
      </div>
    </section>

    <section id="tab-train" class="workspace">
      <div class="split-train">
        <div>
          <div class="card">
            <h3><span>Model Config &amp; Fine-Tune Launcher</span><span class="badge b-ok">Locked-OOS Guard</span></h3>
            <div class="form-grid">
              <div class="field"><label>Variant</label><select id="tr-variant"></select></div>
              <div class="field"><label>Algorithm</label><select id="tr-algo"><option value="ppo">PPO</option><option value="sac">SAC</option></select></div>
              <div class="field"><label>Symbol</label><input id="tr-symbol" value="US100.cash" /></div>
              <div class="field"><label>Timesteps</label><input id="tr-steps" type="number" value="100000" /></div>
              <div class="field"><label>Learning Rate</label><input id="tr-lr" type="number" step="0.0001" value="0.0003" /></div>
              <div class="field"><label>Batch Size</label><select id="tr-batch"><option>64</option><option selected>128</option><option>256</option><option>512</option></select></div>
              <div class="field"><label>Seed</label><input id="tr-seed" type="number" value="42" /></div>
              <div class="field"><label>Period Role</label><select id="tr-role"><option value="development_validation">Development / Validation</option><option value="train_only">Train Only</option></select></div>
            </div>
            <div class="field" style="margin-top:8px;">
              <label>Base Checkpoint (Optional Fine-Tune)</label>
              <select id="tr-ckpt"><option value="">Start fresh (no checkpoint)</option></select>
            </div>
            <div style="display:flex;gap:8px;margin-top:10px;">
              <button class="btn btn-sec" style="flex:1;" onclick="launchTrain(true)">Validate Config (Dry-Run)</button>
              <button class="btn btn-ok" style="flex:1;" onclick="launchTrain(false)">Start Training Job</button>
            </div>
            <div id="train-msg" class="muted" style="margin-top:8px;">Loaded from <code>config/base/default.yaml</code>.</div>
            <div style="margin-top:10px;padding-top:8px;border-top:1px solid var(--border);">
              <div class="muted" style="font-weight:600;margin-bottom:4px;">Promoted Causal Feature Set (from DuckDB Feature Lab):</div>
              <div id="tr-promoted-features" class="muted">Loading promoted features...</div>
            </div>
          </div>

          <div class="card">
            <h3><span>Purged Walk-Forward HPO</span><span class="badge b-info">Seeded</span></h3>
            <div class="form-grid">
              <div class="field"><label>Trials</label><input id="hpo-trials" type="number" value="10" /></div>
              <div class="field"><label>Seed</label><input id="hpo-seed" type="number" value="42" /></div>
              <div class="field"><label>LR Min</label><input id="hpo-lr-min" type="number" step="0.0001" value="0.0001" /></div>
              <div class="field"><label>LR Max</label><input id="hpo-lr-max" type="number" step="0.0001" value="0.005" /></div>
            </div>
            <button class="btn" style="margin-top:8px;" onclick="runVisualHpo()">Run Walk-Forward HPO</button>
            <div id="hpo-summary" class="muted" style="margin-top:8px;"></div>
          </div>
        </div>

        <div>
          <div class="card">
            <h3><span>Training Curves (Reward &amp; Loss)</span><span id="curve-run-lbl" class="badge b-info">Select a run</span></h3>
            <canvas id="train-curve-canvas" class="chart" height="230"></canvas>
          </div>
          <div class="card">
            <h3><span>Discovered Runs in outputs/</span><button class="btn btn-sec btn-sm" onclick="refreshRuns()">Refresh</button></h3>
            <div class="scroll-box" style="max-height:160px;">
              <table class="grid"><thead><tr><th>Run</th><th>Progress</th><th>Manifest</th><th>Metrics</th><th></th></tr></thead><tbody id="runs-body"></tbody></table>
            </div>
          </div>
          <div class="card">
            <h3><span>Managed Job Queue &amp; Live Logs</span><button class="btn btn-sec btn-sm" onclick="refreshJobs()">Refresh</button></h3>
            <div class="scroll-box" style="max-height:150px;margin-bottom:8px;">
              <table class="grid"><thead><tr><th>ID</th><th>Kind</th><th>Status</th><th>Exit</th><th></th></tr></thead><tbody id="jobs-body"></tbody></table>
            </div>
            <div id="job-log-box" class="log-box">Select a job to inspect logs.</div>
          </div>
        </div>
      </div>
    </section>

    <section id="tab-compute" class="workspace">
      <div class="kpi-strip" id="hw-kpis"></div>
      <div class="split-2">
        <div class="card">
          <h3><span>Local Machine Capacity &amp; Auto-Tuning</span><button class="btn btn-sec btn-sm" onclick="refreshCompute()">Re-scan Hardware</button></h3>
          <div id="hw-bars"></div>
        </div>
        <div class="card">
          <h3><span>Triton / Laptop Multi-Machine Sync</span><span id="slurm-badge" class="badge b-info">-</span></h3>
          <div class="muted" style="margin-bottom:8px;">Use these commands to view this Studio from any laptop or sync data/checkpoints with Triton:</div>
          <div class="cmd-copy"><span>ssh -N -L 8080:127.0.0.1:8080 nguyenl37@login5.triton.aalto.fi</span><button class="btn btn-sec btn-sm" onclick="copyText('ssh -N -L 8080:127.0.0.1:8080 nguyenl37@login5.triton.aalto.fi')">Copy</button></div>
          <div class="cmd-copy"><span>rsync -avz data/ nguyenl37@login5.triton.aalto.fi:&lt;repo&gt;/data/</span><button class="btn btn-sec btn-sm" onclick="copyText('rsync -avz data/ nguyenl37@login5.triton.aalto.fi:<repo>/data/')">Copy</button></div>
          <div class="scroll-box" style="max-height:210px;">
            <table class="grid"><thead><tr><th>Job ID</th><th>Name</th><th>Partition</th><th>State</th><th>Elapsed</th><th>Node/Reason</th></tr></thead><tbody id="slurm-body"></tbody></table>
          </div>
        </div>
      </div>
      <div class="split-2">
        <div class="card">
          <h3><span>Slurm Partition Inventory (Read-Only)</span><span id="slurm-inv-badge" class="badge b-info">-</span></h3>
          <div style="margin-bottom:8px;">
            <button class="btn btn-sec btn-sm" onclick="refreshSlurmInventory()">Refresh Partitions</button>
          </div>
          <div class="scroll-box" style="max-height:210px;">
            <table class="grid"><thead><tr><th>Partition</th><th>Avail</th><th>Limit</th><th>Nodes</th><th>State</th><th>GRES</th></tr></thead><tbody id="slurm-inv-body"><tr><td colspan="6" class="muted">Click Refresh Partitions to query sinfo.</td></tr></tbody></table>
          </div>
        </div>
        <div class="card">
          <h3><span>Safe Slurm Batch Script Generator</span><span class="badge b-ok">Preview Only</span></h3>
          <div class="form-grid">
            <div class="field"><label>Job Name</label><input id="sbatch-name" value="qrl-train" /></div>
            <div class="field"><label>Partition</label><input id="sbatch-part" value="gpu-h200-141g-short" /></div>
            <div class="field"><label>GPUs</label><input id="sbatch-gpus" type="number" min="0" value="1" /></div>
            <div class="field"><label>CPUs</label><input id="sbatch-cpus" type="number" min="1" value="8" /></div>
            <div class="field"><label>Memory (GB)</label><input id="sbatch-mem" type="number" min="1" value="32" /></div>
            <div class="field"><label>Walltime</label><input id="sbatch-time" value="04:00:00" /></div>
          </div>
          <div class="field" style="margin-top:8px;"><label>Command</label><input id="sbatch-cmd" value="qrl-study validate" /></div>
          <button class="btn" style="margin-top:8px;" onclick="generateSlurmScript()">Generate sbatch Script</button>
          <pre id="sbatch-out" class="log-box" style="margin-top:8px;max-height:160px;">Script preview will appear here (never auto-submitted).</pre>
        </div>
      </div>
    </section>

    <section id="tab-data" class="workspace">
      <div class="card">
        <h3><span>Model Indicator &amp; Causal Feature Research Lab</span><span id="fl-db-badge" class="badge b-info">DuckDB</span></h3>
        <div class="muted" style="margin-bottom:8px;">Single causal source of truth: create a model indicator formula, prove zero future leakage, inspect IC / Rank-IC / Quintile spread, plot directly on the TradingView chart, and promote to Strategy Builder &amp; RL training.</div>
        <div class="form-grid" style="grid-template-columns:160px 1fr 110px 180px;">
          <div class="field"><label>Feature Name</label><input id="fl-name" value="mom_z20" placeholder="my_feature" /></div>
          <div class="field"><label>Causal Expression (AST-Safe)</label><input id="fl-expr" value="zscore(close, 20)" placeholder="ema(close, 10) - ema(close, 30)" /></div>
          <div class="field"><label>Chart Pane</label><select id="fl-pane"><option value="sub" selected>Sub Pane</option><option value="main">Main Chart</option></select></div>
          <div class="field"><label>Description</label><input id="fl-desc" value="20-bar causal price z-score" /></div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px;margin-bottom:10px;">
          <button class="btn" onclick="registerLabFeature()">Save to Research DB</button>
          <button class="btn btn-ok" onclick="evaluateLabFeature(false)">Run Causal &amp; IC Audit</button>
          <button class="btn btn-sec" onclick="evaluateLabFeature(true)">Audit &amp; Plot on Chart</button>
          <button class="btn btn-sec btn-sm" onclick="refreshResearchFeatures()">Refresh Lab</button>
          <span class="muted" style="align-self:center;">Functions: <code>ema, sma, rsi, atr, vwap, zscore, roc, rolling_std, lag(&gt;=0), diff, clip, supertrend, wick_ratio, macd, causal_fvg</code></span>
        </div>
        <div id="fl-audit-out" class="muted" style="margin-bottom:10px;">Click <b>Run Causal &amp; IC Audit</b> to test leakage and predictive IC on active chart candles.</div>
        <div class="split-2">
          <div>
            <div class="muted" style="font-weight:600;margin-bottom:4px;">Registered Causal Features (Repo + Custom DuckDB)</div>
            <div class="scroll-box" style="max-height:230px;">
              <table class="grid"><thead><tr><th>Name</th><th>Expression</th><th>Source</th><th>RL</th><th>Actions</th></tr></thead><tbody id="fl-features-body"><tr><td colspan="5" class="muted">Loading features...</td></tr></tbody></table>
            </div>
          </div>
          <div>
            <div class="muted" style="font-weight:600;margin-bottom:4px;">Recent Research Audit Runs (DuckDB)</div>
            <div class="scroll-box" style="max-height:230px;">
              <table class="grid"><thead><tr><th>Feature</th><th>Causal</th><th>IC-1</th><th>IC-5</th><th>Rank-IC</th><th>Q5-Q1 bps</th></tr></thead><tbody id="fl-runs-body"><tr><td colspan="6" class="muted">No audit runs recorded yet.</td></tr></tbody></table>
            </div>
          </div>
        </div>
      </div>
      <div class="split-2">
        <div class="card">
          <h3><span>MT5 Read-Only Historical Sync (Windows Host)</span><span class="badge b-info">Incremental</span></h3>
          <div class="form-grid">
            <div class="field"><label>Symbol</label><input id="mt5-sym" value="US100.cash" /></div>
            <div class="field"><label>Kind</label><select id="mt5-kind"><option value="all">Bars + Ticks</option><option value="bars">Bars Only</option><option value="ticks">Ticks Only</option></select></div>
            <div class="field"><label>Start Date</label><input id="mt5-start" value="2025-01-01" /></div>
            <div class="field"><label>End Date</label><input id="mt5-end" value="2026-01-01" /></div>
          </div>
          <button class="btn" style="margin-top:10px;" onclick="runMt5Sync()">Launch MT5 Export Job</button>
          <div id="mt5-msg" class="muted" style="margin-top:8px;">Credentials are read strictly from environment variables (never browser).</div>
        </div>
        <div class="card">
          <h3><span>Multi-Vendor Bar Reconciliation</span><span id="rec-badge" class="badge b-info">Ready</span></h3>
          <div class="muted" style="margin-bottom:8px;">Verify timestamp alignment, missing bars, bad prints, and price bps divergence between two feeds:</div>
          <button class="btn" onclick="runQuickReconcile()">Run Self-Test Reconciliation (MT5 vs Databento)</button>
          <div class="form-grid" style="margin-top:8px;">
            <div class="field"><label>Primary File (repo-relative)</label><input id="rec-primary-path" placeholder="data/primary.csv" /></div>
            <div class="field"><label>Reference File (repo-relative)</label><input id="rec-ref-path" placeholder="data/reference.csv" /></div>
          </div>
          <button class="btn btn-sec btn-sm" style="margin-top:6px;" onclick="runFileReconcile()">Reconcile Local Files</button>
          <div id="rec-result" class="muted" style="margin-top:10px;"></div>
        </div>
      </div>
      <div class="split-2">
        <div class="card">
          <h3><span>Data Catalog Inspector</span><span id="catalog-badge" class="badge b-info">-</span></h3>
          <div style="display:flex;gap:6px;margin-bottom:8px;">
            <input id="catalog-dir" value="data" style="flex:1;" />
            <button class="btn btn-sec btn-sm" onclick="refreshCatalog()">Scan Catalog</button>
          </div>
          <div class="scroll-box" style="max-height:210px;">
            <table class="grid"><thead><tr><th>Path</th><th>Format</th><th>Size</th><th>Symbol / TF</th></tr></thead><tbody id="catalog-body"><tr><td colspan="4" class="muted">Click Scan Catalog to inspect data files.</td></tr></tbody></table>
          </div>
        </div>
        <div class="card">
          <h3><span>Causal Feature Health &amp; Correlations</span><span id="feat-health-badge" class="badge b-info">-</span></h3>
          <button class="btn btn-sm" style="margin-bottom:8px;" onclick="inspectFeatures()">Inspect Active Chart Features</button>
          <div id="feat-health-out" class="muted">Loads active chart candles from the Terminal tab and checks finiteness &amp; correlations.</div>
        </div>
      </div>
      <div class="card">
        <h3><span>Repository Files &amp; Artifacts</span>
          <div>
            <button class="btn btn-sec btn-sm" onclick="browseFiles('data')">data/</button>
            <button class="btn btn-sec btn-sm" onclick="browseFiles('outputs')">outputs/</button>
            <button class="btn btn-sec btn-sm" onclick="browseFiles('logs')">logs/</button>
          </div>
        </h3>
        <div class="scroll-box"><table class="grid"><thead><tr><th>Path</th></tr></thead><tbody id="files-body"></tbody></table></div>
      </div>
    </section>

    <section id="tab-ops" class="workspace">
      <div class="split-2">
        <div class="card">
          <h3><span>Risk-Parity Portfolio &amp; Cross-Margin</span></h3>
          <div class="form-grid">
            <div class="field"><label>Account Equity ($)</label><input id="pf-eq" type="number" value="100000" /></div>
            <div class="field"><label>Max Gross Leverage</label><input id="pf-lev" type="number" step="0.1" value="1.0" /></div>
            <div class="field"><label>US100 Ann. Vol</label><input id="pf-v1" type="number" step="0.01" value="0.18" /></div>
            <div class="field"><label>US500 Ann. Vol</label><input id="pf-v2" type="number" step="0.01" value="0.12" /></div>
            <div class="field"><label>NQ Notional ($)</label><input id="pf-n1" type="number" value="150000" /></div>
            <div class="field"><label>Overnight Days</label><input id="pf-days" type="number" value="1" /></div>
          </div>
          <button class="btn" style="margin-top:10px;" onclick="evalPortfolio()">Evaluate Allocation &amp; Margin</button>
          <div id="pf-out" style="margin-top:10px;"></div>
        </div>
        <div class="card">
          <h3><span>Execution Slicer (TWAP / VWAP / Iceberg)</span></h3>
          <div class="form-grid">
            <div class="field"><label>Algorithm</label><select id="ex-algo"><option value="twap">TWAP</option><option value="vwap" selected>VWAP</option><option value="iceberg">Iceberg</option></select></div>
            <div class="field"><label>Total Qty</label><input id="ex-qty" type="number" value="100" /></div>
            <div class="field"><label>Slices</label><input id="ex-slices" type="number" value="4" /></div>
            <div class="field"><label>Display Qty</label><input id="ex-disp" type="number" value="25" /></div>
          </div>
          <button class="btn" style="margin-top:10px;" onclick="evalExec()">Build Slice Schedule</button>
          <div id="ex-out" style="margin-top:10px;"></div>
        </div>
      </div>

      <div class="split-2">
        <div class="card">
          <h3><span>Live Control Plane &amp; Safety</span><span id="cp-badge" class="badge b-ok">ACTIVE</span></h3>
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
            <button class="btn btn-sec" onclick="cpAction('/api/control/pause')">Pause</button>
            <button class="btn btn-ok" onclick="cpAction('/api/control/resume')">Resume</button>
            <button class="btn btn-bad" onclick="cpAction('/api/control/flatten')">Emergency Flatten</button>
            <button class="btn btn-sec" onclick="refreshCp()">Refresh</button>
          </div>
          <div class="scroll-box" style="max-height:170px;">
            <table class="grid"><thead><tr><th>Time (UTC)</th><th>Action</th><th>Paused</th><th>Flattened</th></tr></thead><tbody id="cp-audit-body"></tbody></table>
          </div>
        </div>
        <div class="card">
          <h3><span>Drift Monitor &amp; Dry-Run Alerts</span></h3>
          <div style="display:flex;gap:8px;margin-bottom:10px;">
            <button class="btn" onclick="runDriftCheck()">Check Adaptive Drift</button>
            <button class="btn btn-sec" onclick="sendDryAlert()">Send Dry-Run Alert (Slack)</button>
          </div>
          <div id="ops-out" class="muted">Click a button to test live drift kill-switch or alert formatting.</div>
        </div>
      </div>
      <div class="split-2">
        <div class="card">
          <h3><span>Broker Environment Readiness (Names Only)</span><button class="btn btn-sec btn-sm" onclick="refreshBrokers()">Check Brokers</button></h3>
          <div class="scroll-box" style="max-height:200px;">
            <table class="grid"><thead><tr><th>Broker</th><th>Platform</th><th>Status</th><th>Missing Env Vars</th></tr></thead><tbody id="brokers-body"><tr><td colspan="4" class="muted">Click Check Brokers to inspect env readiness.</td></tr></tbody></table>
          </div>
        </div>
        <div class="card">
          <h3><span>Live Status Stream (SSE Snapshot)</span><button class="btn btn-sec btn-sm" onclick="checkStreamStatus()">Fetch Snapshot</button></h3>
          <pre id="stream-status-out" class="log-box" style="max-height:200px;">Click Fetch Snapshot to read /api/stream/status.</pre>
        </div>
      </div>
    </section>
  </main>

  <script>
    function authHeaders(extra) {
      const h = Object.assign({}, extra || {});
      const el = document.getElementById('auth-token');
      if (el && el.value.trim()) h['Authorization'] = 'Bearer ' + el.value.trim();
      return h;
    }
    let _reportingClientEvent = false;
    function _reportClientEvent(kind, message, extra) {
      if (_reportingClientEvent) return;
      _reportingClientEvent = true;
      const body = Object.assign({
        kind: String(kind || 'error'),
        message: String(message || '').slice(0, 500),
        url: window.location ? window.location.href : ''
      }, extra || {});
      fetch('/api/debug/client-events', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(body)
      }).catch(() => {}).finally(() => { _reportingClientEvent = false; });
    }
    window.addEventListener('error', ev => {
      _reportClientEvent('window_error', ev.message || 'script error', {
        source: ev.filename || '',
        stack: (ev.error && ev.error.stack) ? String(ev.error.stack).slice(0, 500) : ''
      });
    });
    window.addEventListener('unhandledrejection', ev => {
      const reason = ev.reason;
      _reportClientEvent('unhandled_rejection', (reason && reason.message) ? reason.message : String(reason), {
        stack: (reason && reason.stack) ? String(reason.stack).slice(0, 500) : ''
      });
    });
    const _origConsoleError = console.error.bind(console);
    console.error = function() {
      const msg = Array.from(arguments).map(a => (a && a.message) ? a.message : String(a)).join(' ');
      _reportClientEvent('console_error', msg);
      _origConsoleError.apply(console, arguments);
    };
    function copyText(txt) {
      if (navigator.clipboard) navigator.clipboard.writeText(txt);
    }
    function showTab(name, btn) {
      document.querySelectorAll('section.workspace').forEach(s => s.classList.remove('active'));
      document.querySelectorAll('nav.tabs button').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + name).classList.add('active');
      if (btn) btn.classList.add('active');
      if (name === 'terminal') drawCharts();
      if (name === 'compute') refreshCompute();
      if (name === 'train') { refreshRuns(); refreshJobs(); refreshResearchFeatures(); }
      if (name === 'data') { refreshCatalog(); refreshResearchFeatures(); }
      if (name === 'ops') { refreshCp(); refreshBrokers(); }
    }

    async function refreshSlurmInventory() {
      const r = await fetch('/api/compute/slurm/inventory', { headers: authHeaders() });
      const d = await r.json();
      const badge = document.getElementById('slurm-inv-badge');
      const body = document.getElementById('slurm-inv-body');
      if (!r.ok || !d.available) {
        if (badge) badge.textContent = 'Unavailable';
        if (body) body.innerHTML = '<tr><td colspan="6" class="muted">sinfo not available on this host.</td></tr>';
        return;
      }
      const parts = d.partitions || [];
      if (badge) badge.textContent = parts.length + ' partitions';
      if (body) {
        body.innerHTML = parts.length
          ? parts.map(p => '<tr><td>' + p.partition + '</td><td>' + p.avail + '</td><td>' + p.timelimit + '</td><td>' + p.nodes + '</td><td>' + p.state + '</td><td>' + p.gres + '</td></tr>').join('')
          : '<tr><td colspan="6" class="muted">No partitions reported.</td></tr>';
      }
    }

    async function generateSlurmScript() {
      const payload = {
        job_name: document.getElementById('sbatch-name').value.trim(),
        partition: document.getElementById('sbatch-part').value.trim(),
        gpus: Number(document.getElementById('sbatch-gpus').value || 0),
        cpus: Number(document.getElementById('sbatch-cpus').value || 1),
        mem_gb: Number(document.getElementById('sbatch-mem').value || 8),
        time_limit: document.getElementById('sbatch-time').value.trim(),
        command: document.getElementById('sbatch-cmd').value.trim()
      };
      const r = await fetch('/api/compute/slurm/script', {
        method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify(payload)
      });
      const d = await r.json();
      document.getElementById('sbatch-out').textContent = r.ok ? d.script : ('Error: ' + (d.error || 'failed'));
    }

    async function refreshCompute() {
      const r = await fetch('/api/compute/resources', { headers: authHeaders() });
      const d = await r.json();
      const gpuTxt = d.gpu && d.gpu.cuda_available ? (d.gpu.device_name + ' (' + d.gpu.vram_gb + ' GB)') : 'CPU Only';
      const rustTxt = d.qrl_native_available ? 'Rust OK' : 'Python';
      document.getElementById('hw-pill').innerHTML =
        '<span class="' + (d.gpu && d.gpu.cuda_available ? 'dot-ok' : 'dot-warn') + '"></span>' +
        '<span>' + d.cpu_count + ' CPU &middot; ' + d.ram_available_gb + '/' + d.ram_total_gb + ' GB &middot; ' + gpuTxt + ' &middot; ' + rustTxt + '</span>';

      document.getElementById('hw-kpis').innerHTML = [
        ['Host', d.hostname, 'neu'],
        ['CPU Cores', d.cpu_count, 'neu'],
        ['RAM Available', d.ram_available_gb + ' GB', 'pos'],
        ['Disk Free', d.disk_free_gb + ' GB', 'pos'],
        ['GPU / CUDA', gpuTxt, d.gpu && d.gpu.cuda_available ? 'pos' : 'neu'],
        ['Native Engine', rustTxt, d.qrl_native_available ? 'pos' : 'neu'],
        ['Rec. Envs', d.recommendations.recommended_n_envs, 'neu'],
        ['Rec. Batch', d.recommendations.recommended_batch_size, 'neu'],
      ].map(([l, v, c]) => '<div class="kpi-box"><div class="lbl">' + l + '</div><div class="val ' + c + '" style="font-size:13.5px;">' + v + '</div></div>').join('');

      const ramPct = d.ram_total_gb > 0 ? Math.round((d.ram_used_gb / d.ram_total_gb) * 100) : 0;
      const diskPct = d.disk_total_gb > 0 ? Math.round((d.disk_used_gb / d.disk_total_gb) * 100) : 0;
      document.getElementById('hw-bars').innerHTML =
        '<div style="margin-bottom:12px;"><div class="muted">RAM Usage: ' + d.ram_used_gb + ' / ' + d.ram_total_gb + ' GB (' + ramPct + '%)</div><div class="bar-track"><div class="bar-fill ' + (ramPct > 85 ? 'bar-fill-warn' : '') + '" style="width:' + ramPct + '%"></div></div></div>' +
        '<div style="margin-bottom:12px;"><div class="muted">Disk Usage: ' + d.disk_used_gb + ' / ' + d.disk_total_gb + ' GB (' + diskPct + '%)</div><div class="bar-track"><div class="bar-fill ' + (diskPct > 90 ? 'bar-fill-warn' : '') + '" style="width:' + diskPct + '%"></div></div></div>' +
        '<div class="banner banner-ok">Recommended local config: <b>device=' + d.recommendations.recommended_device + '</b>, <b>n_envs=' + d.recommendations.recommended_n_envs + '</b>, <b>batch_size=' + d.recommendations.recommended_batch_size + '</b></div>';

      document.getElementById('slurm-badge').textContent = d.slurm_available ? (d.slurm_jobs.length + ' Slurm jobs') : 'Local Mode';
      const sb = document.getElementById('slurm-body');
      if (!d.slurm_jobs || !d.slurm_jobs.length) {
        sb.innerHTML = '<tr><td colspan="6" class="muted">No active Slurm allocations on this host.</td></tr>';
      } else {
        sb.innerHTML = d.slurm_jobs.map(j => '<tr><td>' + j.job_id + '</td><td>' + j.name + '</td><td>' + j.partition + '</td><td><span class="badge b-ok">' + j.state + '</span></td><td>' + j.elapsed + '</td><td>' + j.node_or_reason + '</td></tr>').join('');
      }
      refreshSlurmInventory();
    }

    async function loadConfigSchema() {
      const r = await fetch('/api/config/schema');
      const s = await r.json();
      const vs = document.getElementById('tr-variant');
      vs.innerHTML = (s.variants || []).map(v => '<option value="' + v.id + '">' + v.id + '</option>').join('');
      document.getElementById('tr-symbol').value = s.primary_symbol || 'US100.cash';
      document.getElementById('tr-steps').value = s.defaults.total_timesteps;
      document.getElementById('tr-lr').value = s.defaults.learning_rate;
      document.getElementById('tr-seed').value = s.defaults.seed;
      const cs = document.getElementById('tr-ckpt');
      cs.innerHTML = '<option value="">Start fresh (no checkpoint)</option>' +
        (s.checkpoints || []).map(p => '<option value="' + p + '">' + p + '</option>').join('');
    }

    async function launchTrain(dryRun) {
      const payload = {
        variant: document.getElementById('tr-variant').value,
        algorithm: document.getElementById('tr-algo').value,
        symbol: document.getElementById('tr-symbol').value.trim(),
        timesteps: Number(document.getElementById('tr-steps').value),
        learning_rate: Number(document.getElementById('tr-lr').value),
        batch_size: Number(document.getElementById('tr-batch').value),
        seed: Number(document.getElementById('tr-seed').value),
        period_role: document.getElementById('tr-role').value,
        checkpoint_path: document.getElementById('tr-ckpt').value,
        dry_run: dryRun
      };
      const r = await fetch('/api/train/launch', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      const d = await r.json();
      if (!r.ok) { document.getElementById('train-msg').innerHTML = '<span class="neg">' + d.error + '</span>'; return; }
      document.getElementById('train-msg').innerHTML = '<span class="badge b-ok">' + (dryRun ? 'VALIDATED' : 'LAUNCHED') + '</span> Job <b>' + d.job.job_id + '</b>';
      refreshJobs();
    }

    async function runVisualHpo() {
      const payload = {
        n_trials: Number(document.getElementById('hpo-trials').value || 8),
        seed: Number(document.getElementById('hpo-seed').value || 42),
        period_role: 'development_validation',
        param_space: [{ name: 'learning_rate', kind: 'float', low: Number(document.getElementById('hpo-lr-min').value), high: Number(document.getElementById('hpo-lr-max').value), log: true }]
      };
      const r = await fetch('/api/hpo/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      const d = await r.json();
      if (!r.ok) { document.getElementById('hpo-summary').textContent = d.error; return; }
      document.getElementById('hpo-summary').innerHTML = '<div class="banner banner-ok">Best trial #' + d.best_trial.trial_index + ' &middot; lr=' + Number(d.best_trial.params.learning_rate).toExponential(2) + ' &middot; score=' + d.best_trial.score.toFixed(4) + '</div>';
    }

    async function refreshRuns() {
      const r = await fetch('/api/runs'); const d = await r.json();
      const body = document.getElementById('runs-body');
      if (!d.runs || !d.runs.length) { body.innerHTML = '<tr><td colspan="5" class="muted">No runs found in outputs/.</td></tr>'; return; }
      body.innerHTML = d.runs.map(x => '<tr><td>' + x.name + '</td><td>' + (x.has_progress_csv ? 'Yes' : '-') + '</td><td>' + (x.has_manifest_json ? 'Yes' : '-') + '</td><td>' + (x.has_metrics_json ? 'Yes' : '-') + '</td><td><button class="btn btn-sec btn-sm" onclick="viewRun(\\'' + x.path + '\\')">Plot</button></td></tr>').join('');
    }
    async function viewRun(path) {
      const r = await fetch('/api/runs/detail?path=' + encodeURIComponent(path)); const d = await r.json();
      document.getElementById('curve-run-lbl').textContent = path.split('/').pop();
      const c = document.getElementById('train-curve-canvas'); c.width = c.clientWidth || 700;
      const ctx = c.getContext('2d'); ctx.clearRect(0, 0, c.width, c.height);
      const pts = (d.series && d.series.rewards && d.series.rewards.length) ? d.series.rewards : [];
      if (!pts.length) { ctx.fillStyle = '#94a3b8'; ctx.fillText('No reward curve in progress.csv for this run.', 16, 30); return; }
      let mn = Math.min(...pts), mx = Math.max(...pts); if (mx === mn) { mn -= 1; mx += 1; }
      ctx.strokeStyle = '#22c55e'; ctx.lineWidth = 2; ctx.beginPath();
      pts.forEach((v, i) => {
        const x = 16 + (i / Math.max(1, pts.length - 1)) * (c.width - 32);
        const y = (c.height - 20) - ((v - mn) / (mx - mn)) * (c.height - 40);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    async function refreshJobs() {
      const r = await fetch('/api/jobs'); const d = await r.json();
      const body = document.getElementById('jobs-body');
      if (!d.jobs || !d.jobs.length) { body.innerHTML = '<tr><td colspan="5" class="muted">No background jobs yet.</td></tr>'; return; }
      body.innerHTML = d.jobs.map(j => '<tr><td>' + j.job_id + '</td><td>' + j.kind + '</td><td><span class="badge ' + (j.status === 'succeeded' ? 'b-ok' : (j.status === 'failed' ? 'b-bad' : 'b-info')) + '">' + j.status + '</span></td><td>' + (j.exit_code == null ? '-' : j.exit_code) + '</td><td><button class="btn btn-sec btn-sm" onclick="viewJobLog(\\'' + j.job_id + '\\')">Logs</button></td></tr>').join('');
    }
    async function viewJobLog(id) {
      const r = await fetch('/api/jobs/' + id); const j = await r.json();
      document.getElementById('job-log-box').textContent = (j.log_lines || []).join('\\n') || '(no output yet)';
    }

    async function runMt5Sync() {
      const args = ['--symbol', document.getElementById('mt5-sym').value.trim(), '--kind', document.getElementById('mt5-kind').value, '--start', document.getElementById('mt5-start').value, '--end', document.getElementById('mt5-end').value, '--incremental', '--out-dir', 'data'];
      const r = await fetch('/api/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ kind: 'mt5_history', args: args }) });
      const j = await r.json();
      document.getElementById('mt5-msg').innerHTML = '<span class="badge b-info">QUEUED</span> Job <b>' + j.job_id + '</b> (check Train &amp; Fine-Tune &rarr; Jobs for logs)';
    }
    async function runQuickReconcile() {
      const payload = {
        primary_source: 'mt5', reference_source: 'databento',
        primary_bars: [{ ts: '2025-01-02T14:30:00Z', open: 21000, high: 21005, low: 20998, close: 21003 }, { ts: '2025-01-02T14:31:00Z', open: 21003, high: 21009, low: 21001, close: 21007 }],
        reference_bars: [{ ts: '2025-01-02T14:30:00Z', open: 21000, high: 21005, low: 20998, close: 21003 }, { ts: '2025-01-02T14:31:00Z', open: 21003, high: 21009, low: 21001, close: 21007 }]
      };
      const r = await fetch('/api/reconcile/bars', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      const d = await r.json();
      document.getElementById('rec-badge').className = d.passed ? 'badge b-ok' : 'badge b-bad';
      document.getElementById('rec-badge').textContent = d.passed ? 'PASSED' : 'FAILED';
      document.getElementById('rec-result').innerHTML = '<div class="banner ' + (d.passed ? 'banner-ok' : 'banner-bad') + '">Overlap: <b>' + d.overlap_bars + '</b> &middot; Max Diff: <b>' + d.max_diff_bps + ' bps</b> &middot; Clock Offset: <b>' + d.estimated_clock_offset_seconds + 's</b> &middot; Bad Prints: <b>' + d.bad_print_count + '</b></div>';
    }
    async function runFileReconcile() {
      const p = document.getElementById('rec-primary-path').value.trim();
      const ref = document.getElementById('rec-ref-path').value.trim();
      const r = await fetch('/api/reconcile/files', {
        method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ primary_path: p, reference_path: ref })
      });
      const d = await r.json();
      if (!r.ok) {
        document.getElementById('rec-badge').className = 'badge b-bad';
        document.getElementById('rec-badge').textContent = 'ERROR';
        document.getElementById('rec-result').innerHTML = '<span class="neg">' + (d.error || 'failed') + '</span>';
        return;
      }
      document.getElementById('rec-badge').className = d.passed ? 'badge b-ok' : 'badge b-bad';
      document.getElementById('rec-badge').textContent = d.passed ? 'PASSED' : 'FAILED';
      document.getElementById('rec-result').innerHTML = '<div class="banner ' + (d.passed ? 'banner-ok' : 'banner-bad') + '">Overlap: <b>' + d.overlap_bars + '</b> &middot; Max Diff: <b>' + d.max_diff_bps + ' bps</b> &middot; Clock Offset: <b>' + d.estimated_clock_offset_seconds + 's</b> &middot; Bad Prints: <b>' + d.bad_print_count + '</b></div>';
    }
    async function refreshCatalog() {
      const dir = document.getElementById('catalog-dir').value.trim() || 'data';
      const r = await fetch('/api/catalog?dir=' + encodeURIComponent(dir), { headers: authHeaders() });
      const d = await r.json();
      const badge = document.getElementById('catalog-badge');
      const body = document.getElementById('catalog-body');
      const entries = d.entries || [];
      if (badge) badge.textContent = entries.length + ' files';
      if (!body) return;
      body.innerHTML = entries.length
        ? entries.map(e => '<tr><td style="font-family:monospace;">' + (e.path || '-') + '</td><td>' + (e.file_format || '-') + '</td><td>' + (e.size_bytes != null ? (Math.round(e.size_bytes / 1024) + ' KB') : '-') + '</td><td>' + (e.symbol || '-') + (e.timeframe ? (' / ' + e.timeframe) : '') + '</td></tr>').join('')
        : '<tr><td colspan="4" class="muted">No catalog entries found.</td></tr>';
    }
    async function inspectFeatures() {
      const r = await fetch('/api/features/inspect', {
        method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify({})
      });
      const d = await r.json();
      const badge = document.getElementById('feat-health-badge');
      const out = document.getElementById('feat-health-out');
      if (!r.ok) {
        if (badge) { badge.className = 'badge b-bad'; badge.textContent = 'ERROR'; }
        if (out) out.innerHTML = '<span class="neg">' + (d.error || 'load a chart first') + '</span>';
        return;
      }
      if (badge) {
        badge.className = d.all_finite ? 'badge b-ok' : 'badge b-warn';
        badge.textContent = d.all_finite ? 'ALL FINITE' : 'NaNs FOUND';
      }
      const rows = (d.features || []).map(f => '<tr><td>' + f.name + '</td><td>' + f.nan_count + '</td><td>' + f.mean + '</td><td>' + f.std + '</td><td>' + f.latest + '</td></tr>').join('');
      const corrs = (d.top_correlations || []).slice(0, 5).map(c => '<span class="badge b-info" style="margin-right:4px;">' + c.left + ' / ' + c.right + ': ' + c.corr + '</span>').join('');
      if (out) {
        out.innerHTML =
          '<table class="grid"><thead><tr><th>Feature</th><th>NaNs</th><th>Mean</th><th>Std</th><th>Latest</th></tr></thead><tbody>' + rows + '</tbody></table>' +
          '<div style="margin-top:8px;">' + (corrs || '<span class="muted">No correlation pairs.</span>') + '</div>';
      }
    }
    async function browseFiles(root) {
      const r = await fetch('/api/files?root=' + encodeURIComponent(root), { headers: authHeaders() }); const d = await r.json();
      const body = document.getElementById('files-body');
      body.innerHTML = (!d.entries || !d.entries.length) ? '<tr><td class="muted">Directory empty or not present.</td></tr>' : d.entries.map(p => '<tr><td style="font-family:monospace;">' + p + '</td></tr>').join('');
    }

    async function evalPortfolio() {
      const payload = {
        equity_usd: Number(document.getElementById('pf-eq').value),
        max_gross_leverage: Number(document.getElementById('pf-lev').value),
        overnight_days: Number(document.getElementById('pf-days').value),
        profiles: [
          { strategy_id: 'us100_ppo', symbol: 'US100', annualized_vol: Number(document.getElementById('pf-v1').value) },
          { strategy_id: 'us500_ppo', symbol: 'US500', annualized_vol: Number(document.getElementById('pf-v2').value) }
        ],
        positions: [{ symbol: 'NQ', notional_usd: Number(document.getElementById('pf-n1').value), initial_margin_rate: 0.05, maintenance_margin_rate: 0.04, daily_financing_rate: 0.0001 }]
      };
      const r = await fetch('/api/portfolio/evaluate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      const d = await r.json();
      const m = d.cross_margin;
      const wHtml = Object.entries(d.weights).map(([k, v]) => '<div style="margin-bottom:6px;"><div class="muted">' + k + ': <b>' + (v * 100).toFixed(1) + '%</b></div><div class="bar-track"><div class="bar-fill" style="width:' + Math.min(100, v * 100) + '%"></div></div></div>').join('');
      document.getElementById('pf-out').innerHTML = wHtml + '<div class="banner ' + (m.liquidation_triggered ? 'banner-bad' : 'banner-ok') + '">Free Margin: <b>$' + m.free_margin_usd.toLocaleString() + '</b> &middot; Initial: $' + m.initial_margin_usd.toLocaleString() + ' &middot; Financing: $' + m.financing_cost_usd.toFixed(2) + '</div>';
    }
    async function evalExec() {
      const payload = { algo: document.getElementById('ex-algo').value, total_qty: Number(document.getElementById('ex-qty').value), slices: Number(document.getElementById('ex-slices').value), display_qty: Number(document.getElementById('ex-disp').value), volume_profile: [1, 3, 2, 1] };
      const r = await fetch('/api/execution/schedule', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      const d = await r.json();
      document.getElementById('ex-out').innerHTML = d.slices.map(s => '<div style="margin-bottom:5px;"><span class="muted">Slice ' + s.index + ': <b>' + s.quantity.toFixed(2) + '</b></span><div class="bar-track"><div class="bar-fill" style="width:' + Math.min(100, s.quantity / d.total_qty * 100) + '%"></div></div></div>').join('');
    }
    async function refreshCp() {
      const r = await fetch('/api/control/status'); const d = await r.json();
      const b = document.getElementById('cp-badge');
      b.className = d.flattened ? 'badge b-bad' : (d.paused ? 'badge b-warn' : 'badge b-ok');
      b.textContent = d.flattened ? 'FLATTENED' : (d.paused ? 'PAUSED' : 'ACTIVE');
      document.getElementById('cp-audit-body').innerHTML = (d.recent_audit_events || []).slice().reverse().map(e => '<tr><td>' + e.timestamp_utc + '</td><td>' + e.action + '</td><td>' + e.paused + '</td><td>' + e.flattened + '</td></tr>').join('') || '<tr><td colspan="4" class="muted">No control events yet.</td></tr>';
    }
    async function cpAction(url) { await fetch(url, { method: 'POST' }); refreshCp(); }
    async function runDriftCheck() {
      const r = await fetch('/api/drift/assess', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ baseline_returns: [0.001, 0.002, 0.0015, 0.0005, 0.0025], live_returns: [-0.02, -0.03, -0.015, -0.025, -0.018], live_slippage: [0.8, 1.1] }) });
      const d = await r.json();
      document.getElementById('ops-out').innerHTML = '<div class="banner ' + (d.kill_switch_triggered ? 'banner-bad' : 'banner-ok') + '">Kill-Switch: <b>' + d.kill_switch_triggered + '</b> &middot; PSI: <b>' + d.psi.toFixed(3) + '</b> &middot; Sharpe: <b>' + d.rolling_sharpe.toFixed(2) + '</b> &middot; Size Mult: <b>' + d.size_multiplier + 'x</b></div>';
    }
    async function sendDryAlert() {
      const r = await fetch('/api/alerts/dry-run', { method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify({ title: 'QRL Studio Alert', message: 'Dry-run incident verification', severity: 'warning', provider: 'slack' }) });
      const d = await r.json();
      document.getElementById('ops-out').innerHTML = '<div class="banner banner-ok">Dry-Run Delivered: <b>' + d.delivered + '</b> &middot; Payload: ' + d.payload.text + '</div>';
    }
    async function refreshBrokers() {
      const r = await fetch('/api/live/brokers', { headers: authHeaders() });
      const d = await r.json();
      const body = document.getElementById('brokers-body');
      if (!body) return;
      const list = d.brokers || [];
      body.innerHTML = list.length
        ? list.map(b => '<tr><td>' + b.label + '</td><td>' + b.platform + '</td><td><span class="badge ' + (b.configured ? 'b-ok' : 'b-warn') + '">' + (b.configured ? 'READY' : 'MISSING') + '</span></td><td style="font-family:monospace;font-size:11px;">' + (b.missing_env_vars.join(', ') || '-') + '</td></tr>').join('')
        : '<tr><td colspan="4" class="muted">No brokers registered.</td></tr>';
    }
    async function checkStreamStatus() {
      const r = await fetch('/api/stream/status', { headers: authHeaders() });
      const txt = await r.text();
      const el = document.getElementById('stream-status-out');
      if (el) el.textContent = txt || '(empty stream frame)';
    }

    const _OPERANDS = ['close', 'ema_fast', 'ema_slow', 'sma20', 'vwap', 'rsi14', 'macd', 'macd_signal', 'bb_upper', 'bb_lower', '30', '70', '0'];
    const _OPS = ['>', '<', '>=', '<=', 'crosses_above', 'crosses_below'];
    function addRuleRow(side, left, op, right) {
      const wrap = document.getElementById(side === 'long' ? 'sb-long-rules' : 'sb-short-rules');
      const row = document.createElement('div'); row.className = 'rule-row';
      const lOpts = _OPERANDS.map(o => '<option' + (o === left ? ' selected' : '') + '>' + o + '</option>').join('');
      const oOpts = _OPS.map(o => '<option' + (o === op ? ' selected' : '') + '>' + o + '</option>').join('');
      row.innerHTML = '<select class="r-left">' + lOpts + '</select><select class="r-op">' + oOpts + '</select>' +
        '<input class="r-right" value="' + right + '" list="sb-operands" />' +
        '<button class="btn btn-bad btn-sm" onclick="this.parentElement.remove()">&times;</button>';
      wrap.appendChild(row);
    }
    function readRules(side) {
      const wrap = document.getElementById(side === 'long' ? 'sb-long-rules' : 'sb-short-rules');
      return Array.from(wrap.querySelectorAll('.rule-row')).map(r => ({
        left: r.querySelector('.r-left').value,
        op: r.querySelector('.r-op').value,
        right: r.querySelector('.r-right').value
      }));
    }
    function applyPreset(kind) {
      document.getElementById('sb-long-rules').innerHTML = '';
      document.getElementById('sb-short-rules').innerHTML = '';
      if (kind === 'ema_cross') {
        document.getElementById('sb-name').value = 'EMA Cross';
        addRuleRow('long', 'ema_fast', 'crosses_above', 'ema_slow');
        addRuleRow('short', 'ema_fast', 'crosses_below', 'ema_slow');
      } else if (kind === 'rsi_rev') {
        document.getElementById('sb-name').value = 'RSI Reversal';
        addRuleRow('long', 'rsi14', '<', '32');
        addRuleRow('short', 'rsi14', '>', '68');
      } else if (kind === 'vwap_pull') {
        document.getElementById('sb-name').value = 'VWAP Pullback';
        addRuleRow('long', 'close', 'crosses_above', 'vwap');
        addRuleRow('short', 'close', 'crosses_below', 'vwap');
      } else {
        document.getElementById('sb-name').value = 'Bollinger Breakout';
        addRuleRow('long', 'close', '>', 'bb_upper');
        addRuleRow('short', 'close', '<', 'bb_lower');
      }
    }
    let _savedPresets = [];
    async function refreshSavedPresets() {
      const sel = document.getElementById('sb-saved-presets');
      if (!sel) return;
      const r = await fetch('/api/strategy/presets', { headers: authHeaders() });
      if (!r.ok) return;
      const d = await r.json();
      _savedPresets = d.presets || [];
      sel.innerHTML = '<option value="">Saved presets (' + _savedPresets.length + ')...</option>' +
        _savedPresets.map((p, idx) => '<option value="' + idx + '">' + p.name + '</option>').join('');
    }
    function buildStrategyPayload() {
      return {
        name: document.getElementById('sb-name').value.trim() || 'Custom',
        combine: document.getElementById('sb-combine').value,
        long_rules: readRules('long'),
        short_rules: readRules('short'),
        initial_equity: Number(document.getElementById('sb-eq').value || 100000),
        risk_per_trade_pct: Number(document.getElementById('sb-risk-pct').value || 1) / 100.0,
        stop_atr_mult: Number(document.getElementById('sb-atr-mult').value || 1.5),
        rr_ratio: Number(document.getElementById('sb-rr').value || 2.0),
        daily_loss_limit_usd: Number(document.getElementById('sb-dll').value || 2000),
        trailing_max_dd_usd: Number(document.getElementById('sb-tdd').value || 3000)
      };
    }
    async function saveCurrentPreset() {
      const spec = buildStrategyPayload();
      const r = await fetch('/api/strategy/presets', {
        method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ name: spec.name, spec: spec })
      });
      const d = await r.json();
      document.getElementById('sb-result').innerHTML = r.ok
        ? ('<div class="banner banner-ok">Saved preset <b>' + d.name + '</b> (' + d.path + ')</div>')
        : ('<span class="neg">' + (d.error || 'save failed') + '</span>');
      if (r.ok) refreshSavedPresets();
    }
    function loadSavedPreset() {
      const sel = document.getElementById('sb-saved-presets');
      if (!sel || sel.value === '') return;
      const item = _savedPresets[Number(sel.value)];
      if (!item || !item.payload) return;
      const p = item.payload;
      document.getElementById('sb-name').value = p.name || item.name;
      if (p.combine) document.getElementById('sb-combine').value = p.combine;
      if (p.initial_equity != null) document.getElementById('sb-eq').value = p.initial_equity;
      if (p.risk_per_trade_pct != null) document.getElementById('sb-risk-pct').value = Number(p.risk_per_trade_pct) * 100;
      if (p.stop_atr_mult != null) document.getElementById('sb-atr-mult').value = p.stop_atr_mult;
      if (p.rr_ratio != null) document.getElementById('sb-rr').value = p.rr_ratio;
      if (p.daily_loss_limit_usd != null) document.getElementById('sb-dll').value = p.daily_loss_limit_usd;
      if (p.trailing_max_dd_usd != null) document.getElementById('sb-tdd').value = p.trailing_max_dd_usd;
      document.getElementById('sb-long-rules').innerHTML = '';
      document.getElementById('sb-short-rules').innerHTML = '';
      (p.long_rules || []).forEach(r => addRuleRow('long', r.left, r.op, r.right));
      (p.short_rules || []).forEach(r => addRuleRow('short', r.left, r.op, r.right));
      document.getElementById('sb-result').innerHTML = '<div class="banner banner-ok">Loaded preset <b>' + item.name + '</b></div>';
    }
    async function runCustomStrategy() {
      if (!tvState.candles.length) await fetchChart();
      const payload = buildStrategyPayload();
      const r = await fetch('/api/strategy/backtest', { method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify(payload) });
      const d = await r.json();
      if (!r.ok) { document.getElementById('sb-result').innerHTML = '<span class="neg">' + d.error + '</span>'; return; }
      const rs = d.risk_status || {};
      const locked = rs.daily_locked || rs.trailing_locked;
      const badge = document.getElementById('sb-risk-badge');
      badge.className = locked ? 'badge b-bad' : 'badge b-ok';
      badge.textContent = locked ? 'LOCKOUT' : 'SAFE';
      document.getElementById('sb-result').innerHTML =
        '<div class="banner ' + (locked ? 'banner-warn' : 'banner-ok') + '">Trades: <b>' + d.valuation.trade_count + '</b> &middot; Net PnL: <b>$' + d.valuation.net_pnl_usd + '</b> &middot; Win Rate: <b>' + d.valuation.win_rate_pct + '%</b> &middot; Max DD: <b>' + d.valuation.max_drawdown_pct + '%</b> &middot; SHA: ' + d.strategy_sha256.slice(0, 10) + '</div>';
      tvState.markers = d.markers || []; tvState.trades = d.trades || [];
      tvState.equity = d.equity_curve || [100000]; tvState.drawdown = d.drawdown_curve || [0];
      renderValuationKpis(d.valuation); renderTearsheet(d.tearsheet); renderTradeLedger(tvState.trades);
      showTab('terminal', document.querySelector('nav.tabs button'));
      drawCharts();
    }

    let _labFeatures = [];
    async function refreshResearchFeatures() {
      const r = await fetch('/api/research/features', { headers: authHeaders() });
      if (!r.ok) return;
      const d = await r.json();
      _labFeatures = d.features || [];
      const dbBadge = document.getElementById('fl-db-badge');
      if (dbBadge) dbBadge.textContent = (d.features || []).length + ' features · DuckDB';
      const dl = document.getElementById('sb-operands');
      if (dl) {
        const extras = _labFeatures.map(f => f.name);
        const base = ['close', 'ema_fast', 'ema_slow', 'sma20', 'vwap', 'rsi14', 'macd', 'macd_signal', 'bb_upper', 'bb_lower', '30', '70', '0'];
        const all = Array.from(new Set(base.concat(extras)));
        dl.innerHTML = all.map(o => '<option value="' + o + '"></option>').join('');
      }
      const trProm = document.getElementById('tr-promoted-features');
      if (trProm) {
        const promoted = d.promoted_features || [];
        trProm.innerHTML = promoted.length
          ? promoted.map(n => '<span class="badge b-ok" style="margin-right:4px;margin-bottom:4px;">' + n + '</span>').join('')
          : '<span class="muted">No features promoted yet.</span>';
      }
      const qSel = document.getElementById('model-ind-select');
      if (qSel) {
        const prev = qSel.value;
        qSel.innerHTML = '<option value="">Model Indicator...</option>' +
          _labFeatures.map(f => '<option value="' + f.name + '">' + f.name + ' (' + f.pane + ')</option>').join('');
        if (prev) qSel.value = prev;
      }
      const fBody = document.getElementById('fl-features-body');
      if (fBody) {
        fBody.innerHTML = _labFeatures.map((f, idx) =>
          '<tr><td><b>' + f.name + '</b></td><td style="font-family:monospace;font-size:11px;">' + f.expression +
          '</td><td><span class="badge ' + (f.source === 'custom_duckdb' ? 'b-info' : 'b-ok') + '">' +
          (f.source === 'custom_duckdb' ? 'CUSTOM' : 'REPO') + '</span></td><td>' +
          (f.promoted_to_rl ? '<span class="badge b-ok">RL</span>' : '-') + '</td><td style="white-space:nowrap;">' +
          '<button class="btn btn-sec btn-sm" onclick="plotFeatureByIndex(' + idx + ')">Plot</button> ' +
          '<button class="btn btn-ok btn-sm" onclick="togglePromoteFeature(' + idx + ')">' +
          (f.promoted_to_rl ? 'Unpromote' : 'Promote') + '</button></td></tr>'
        ).join('') || '<tr><td colspan="5" class="muted">No features registered.</td></tr>';
      }
      const rBody = document.getElementById('fl-runs-body');
      if (rBody) {
        const runs = d.runs || [];
        rBody.innerHTML = runs.map(x =>
          '<tr><td><b>' + x.feature_name + '</b></td><td><span class="badge ' +
          (x.causal_passed ? 'b-ok' : 'b-bad') + '">' + (x.causal_passed ? 'PASS' : 'LEAK') +
          '</span></td><td>' + (x.ic_1 == null ? '-' : x.ic_1) +
          '</td><td>' + (x.ic_5 == null ? '-' : x.ic_5) +
          '</td><td>' + (x.rank_ic_5 == null ? '-' : x.rank_ic_5) +
          '</td><td>' + (x.quintile_spread_bps == null ? '-' : x.quintile_spread_bps) + '</td></tr>'
        ).join('') || '<tr><td colspan="6" class="muted">No audit runs recorded yet.</td></tr>';
      }
    }
    async function registerLabFeature() {
      const payload = {
        name: document.getElementById('fl-name').value.trim(),
        expression: document.getElementById('fl-expr').value.trim(),
        pane: document.getElementById('fl-pane').value,
        description: document.getElementById('fl-desc').value.trim()
      };
      const r = await fetch('/api/research/features/register', {
        method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify(payload)
      });
      const d = await r.json();
      const out = document.getElementById('fl-audit-out');
      if (!r.ok) {
        if (out) out.innerHTML = '<span class="neg">Error: ' + (d.error || 'register failed') + '</span>';
        return;
      }
      if (out) out.innerHTML = '<div class="banner banner-ok">Saved <b>' + d.name + '</b> to DuckDB (SHA: ' + d.sha256.slice(0, 10) + ')</div>';
      refreshResearchFeatures();
    }
    async function evaluateLabFeature(plotAfter, override) {
      if (!tvState.candles.length) await fetchChart();
      const payload = override || {
        name: document.getElementById('fl-name').value.trim() || 'custom_feature',
        expression: document.getElementById('fl-expr').value.trim(),
        pane: document.getElementById('fl-pane').value,
        symbol: document.getElementById('chart-symbol').value.trim(),
        timeframe: document.getElementById('chart-tf').value
      };
      const r = await fetch('/api/research/features/evaluate', {
        method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify(payload)
      });
      const d = await r.json();
      const out = document.getElementById('fl-audit-out');
      if (!r.ok) {
        if (out) out.innerHTML = '<span class="neg">Error: ' + (d.error || 'audit failed') + '</span>';
        return null;
      }
      if (out) {
        out.innerHTML = '<div class="banner ' + (d.causal_passed ? 'banner-ok' : 'banner-bad') + '"><b>' + d.name +
          '</b> &middot; Causal: <b>' + (d.causal_passed ? 'PASS' : 'LEAK DETECTED') +
          '</b> &middot; IC-1: <b>' + (d.ic_1 == null ? '-' : d.ic_1) +
          '</b> &middot; IC-5: <b>' + (d.ic_5 == null ? '-' : d.ic_5) +
          '</b> &middot; Rank-IC: <b>' + (d.rank_ic_5 == null ? '-' : d.rank_ic_5) +
          '</b> &middot; Q5-Q1: <b>' + (d.quintile_spread_bps == null ? '-' : (d.quintile_spread_bps + ' bps')) +
          '</b> &middot; Max Corr vs ' + (d.max_baseline_name || '-') + ': <b>' + d.max_baseline_corr + '</b></div>';
      }
      refreshResearchFeatures();
      if (plotAfter && typeof plotModelIndicatorOnChart === 'function') {
        plotModelIndicatorOnChart(d);
        showTab('terminal', document.querySelector('nav.tabs button'));
      }
      return d;
    }
    async function plotFeatureByIndex(idx) {
      const f = _labFeatures[idx];
      if (!f) return;
      document.getElementById('fl-name').value = f.name;
      document.getElementById('fl-expr').value = f.expression;
      document.getElementById('fl-pane').value = f.pane || 'sub';
      await evaluateLabFeature(true, {
        name: f.name,
        expression: f.expression,
        pane: f.pane || 'sub',
        symbol: document.getElementById('chart-symbol').value.trim(),
        timeframe: document.getElementById('chart-tf').value
      });
    }
    async function togglePromoteFeature(idx) {
      const f = _labFeatures[idx];
      if (!f) return;
      const r = await fetch('/api/research/features/promote', {
        method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ name: f.name, promoted: !f.promoted_to_rl })
      });
      const d = await r.json();
      const out = document.getElementById('fl-audit-out');
      if (r.ok && out) {
        out.innerHTML = '<div class="banner banner-ok"><b>' + d.name + '</b> promoted_to_rl=<b>' + d.promoted_to_rl + '</b> &rarr; exported <code>' + d.export_path + '</code></div>';
      }
      refreshResearchFeatures();
    }

    __CHART_JS__
    applyPreset('ema_cross');
    refreshSavedPresets();
    refreshResearchFeatures();
    refreshCompute();
    loadConfigSchema();
    fetchChart();
  </script>
</body>
</html>
"""


def render_studio_html() -> str:
    """Return the self-contained single-page HTML for QRL Studio v2.

    Returns:
        UTF-8 HTML document with zero external CDN dependencies.
    """
    return (
        _TEMPLATE.replace("__CSS__", STUDIO_CSS)
        .replace("__CHART_PANEL__", CHART_PANEL_HTML)
        .replace("__CHART_JS__", CHART_JS)
    )
