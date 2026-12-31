import { studioNumberLocale } from "../i18n";
import { studioText, type StudioMessage } from "../i18n";
import React, { useEffect, useRef, useState } from "react";
import { apiGet, apiPost } from "../api";

export const LiveOpsTab: React.FC = () => {
  // Risk-parity interactive state
  const [pfEquity, setPfEquity] = useState(100000);
  const [pfLeverage, setPfLeverage] = useState(1.0);
  const [pfStrategies, setPfStrategies] = useState([
    { strategy_id: "us100_ppo", symbol: "US100", annualized_vol: 0.18 },
    { strategy_id: "us500_ppo", symbol: "US500", annualized_vol: 0.12 },
  ]);
  const [pfPosSymbol, setPfPosSymbol] = useState("NQ");
  const [pfPosNotional, setPfPosNotional] = useState(150000);
  const [pfOut, setPfOut] = useState<any>(null);

  // Execution slicer interactive state
  const [exAlgo, setExAlgo] = useState<"twap" | "vwap" | "iceberg">("vwap");
  const [exQty, setExQty] = useState(100);
  const [exSlices, setExSlices] = useState(4);
  const [exDisplay, setExDisplay] = useState(25);
  const [exProfile, setExProfile] = useState("1, 3, 2, 1");
  const [exOut, setExOut] = useState<any>(null);

  // Control plane & drift state
  const [cp, setCp] = useState<any>(null);
  const [driftSource, setDriftSource] = useState<"paper" | "backtest" | "custom">("paper");
  const [customLiveReturns, setCustomLiveReturns] = useState("-0.02, -0.03, -0.015, -0.025, -0.018");
  const [alertTitle, setAlertTitle] = useState("QRL Studio Alert");
  const [alertProvider, setAlertProvider] = useState("slack");
  const [opsOut, setOpsOut] = useState<StudioMessage | null>(null);
  const [brokers, setBrokers] = useState<any[]>([]);

  // Live SSE stream state
  const [streamTxt, setStreamTxt] = useState("Connecting or click Snapshot...");
  const [sseActive, setSseActive] = useState(false);
  const esRef = useRef<EventSource | null>(null);

  const refreshCp = () => apiGet("/api/control/status").then(setCp).catch(() => {});
  const refreshBrokers = () =>
    apiGet("/api/live/brokers")
      .then((d) => setBrokers(d.brokers || []))
      .catch(() => {});

  useEffect(() => {
    refreshCp();
    refreshBrokers();
    return () => {
      esRef.current?.close();
    };
  }, []);

  const cpAction = async (url: string) => {
    await apiPost(url);
    refreshCp();
  };

  const evaluatePortfolio = async () => {
    const out = await apiPost("/api/portfolio/evaluate", {
      equity_usd: pfEquity,
      max_gross_leverage: pfLeverage,
      overnight_days: 1,
      profiles: pfStrategies,
      positions: [
        {
          symbol: pfPosSymbol,
          notional_usd: pfPosNotional,
          initial_margin_rate: 0.05,
          maintenance_margin_rate: 0.04,
          daily_financing_rate: 0.0001,
        },
      ],
    });
    setPfOut(out);
  };

  const buildSchedule = async () => {
    const volProf = exProfile
      .split(",")
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n) && n > 0);
    const out = await apiPost("/api/execution/schedule", {
      algo: exAlgo,
      total_qty: exQty,
      slices: exSlices,
      display_qty: exDisplay,
      volume_profile: volProf.length ? volProf : [1, 1, 1, 1],
    });
    setExOut(out);
  };

  const runDriftCheck = async () => {
    let liveReturns: number[] = [];
    if (driftSource === "custom") {
      liveReturns = customLiveReturns
        .split(",")
        .map((s) => Number(s.trim()))
        .filter((n) => Number.isFinite(n));
    } else {
      try {
        const stats = await apiGet(`/api/stats/performance?source=${driftSource}`);
        const trades: any[] = stats?.trades || [];
        liveReturns = trades
          .map((t) => Number(t.pnl_usd || 0) / Math.max(1, pfEquity))
          .filter((n) => Number.isFinite(n));
      } catch {
        liveReturns = [];
      }
    }
    if (liveReturns.length < 2) {
      setOpsOut({ key: "Need at least 2 {0} returns to evaluate drift (currently {1}).", values: [driftSource, liveReturns.length] });
      return;
    }
    const d = await apiPost("/api/drift/assess", {
      baseline_returns: [0.001, 0.002, 0.0015, 0.0005, 0.0025],
      live_returns: liveReturns,
      live_slippage: [0.25, 0.5],
    });
    setOpsOut({ key: "Source {0} ({1} points) · Kill switch: {2} · PSI: {3} · Sharpe: {4}",
      values: [driftSource, liveReturns.length, d.kill_switch_triggered, d.psi.toFixed(3), d.rolling_sharpe.toFixed(2)] });
  };

  const toggleSse = () => {
    if (sseActive) {
      esRef.current?.close();
      esRef.current = null;
      setSseActive(false);
      return;
    }
    const es = new EventSource("/api/stream/status");
    es.onmessage = (ev) => setStreamTxt(`[${new Date().toISOString().slice(11, 19)}] ${ev.data}`);
    es.addEventListener("status", (ev: any) =>
      setStreamTxt(`[${new Date().toISOString().slice(11, 19)}] ${ev.data}`)
    );
    es.onerror = () => {
      setSseActive(false);
      es.close();
    };
    esRef.current = es;
    setSseActive(true);
  };

  return (
    <div id="live-ops-tab">
      <div className="split-2">
        <div className="card">
          <h3><span>{studioText("Risk-Parity Portfolio & Cross-Margin")}</span></h3>
          <div className="form-grid" style={{ marginBottom: 6 }}>
            <div className="field"><label>{studioText("Equity ($)")}</label><input type="number" value={pfEquity} onChange={(e) => setPfEquity(Number(e.target.value))} /></div>
            <div className="field"><label>{studioText("Max Gross Lev")}</label><input type="number" step="0.1" value={pfLeverage} onChange={(e) => setPfLeverage(Number(e.target.value))} /></div>
            <div className="field"><label>{studioText("Margin Symbol")}</label><input value={pfPosSymbol} onChange={(e) => setPfPosSymbol(e.target.value)} /></div>
            <div className="field"><label>{studioText("Notional ($)")}</label><input type="number" value={pfPosNotional} onChange={(e) => setPfPosNotional(Number(e.target.value))} /></div>
          </div>
          {pfStrategies.map((s, idx) => (
            <div key={idx} style={{ display: "flex", gap: 4, marginBottom: 4 }}>
              <input
                value={s.strategy_id}
                onChange={(e) => {
                  const next = [...pfStrategies];
                  next[idx] = { ...s, strategy_id: e.target.value };
                  setPfStrategies(next);
                }}
                style={{ flex: 1, padding: "2px 5px" }}
              />
              <input
                type="number"
                step="0.02"
                value={s.annualized_vol}
                onChange={(e) => {
                  const next = [...pfStrategies];
                  next[idx] = { ...s, annualized_vol: Number(e.target.value) };
                  setPfStrategies(next);
                }}
                style={{ width: 68, padding: "2px 5px" }}
                title={studioText("Annualized vol")}
              />
            </div>
          ))}
          <div style={{ display: "flex", gap: 6, marginTop: 6 }}>
            <button className="btn btn-sm" onClick={evaluatePortfolio}>{studioText("Evaluate Allocation & Margin")}</button>
            <button
              className="btn btn-sec btn-sm"
              onClick={() =>
                setPfStrategies([...pfStrategies, { strategy_id: `strat_${pfStrategies.length + 1}`, symbol: "ES", annualized_vol: 0.15 }])
              }
            >{studioText("+ Strategy")}</button>
          </div>
          {pfOut && (
            <div style={{ marginTop: 8 }}>
              {Object.entries(pfOut.weights).map(([k, v]: any) => (
                <div key={k} style={{ marginBottom: 5 }}>
                  <div className="muted">{k}: <b>{(v * 100).toFixed(1)}%</b></div>
                  <div className="bar-track"><div className="bar-fill" style={{ width: `${Math.min(100, v * 100)}%` }} /></div>
                </div>
              ))}
              <div className="banner banner-ok">{studioText("Free Margin: ")}<b>${pfOut.cross_margin.free_margin_usd.toLocaleString(studioNumberLocale())}</b>{studioText(" · Initial: $")}{pfOut.cross_margin.initial_margin_usd.toLocaleString(studioNumberLocale())}
              </div>
            </div>
          )}
        </div>

        <div className="card">
          <h3><span>{studioText("Execution Slicer (TWAP / VWAP / Iceberg)")}</span></h3>
          <div className="form-grid" style={{ marginBottom: 6 }}>
            <div className="field">
              <label>{studioText("Algo")}</label>
              <select value={exAlgo} onChange={(e) => setExAlgo(e.target.value as any)}>
                <option value="vwap">{studioText("VWAP")}</option>
                <option value="twap">{studioText("TWAP")}</option>
                <option value="iceberg">{studioText("Iceberg")}</option>
              </select>
            </div>
            <div className="field"><label>{studioText("Total Qty")}</label><input type="number" value={exQty} onChange={(e) => setExQty(Number(e.target.value))} /></div>
            <div className="field"><label>{studioText("Slices")}</label><input type="number" min={1} max={20} value={exSlices} onChange={(e) => setExSlices(Number(e.target.value))} /></div>
            <div className="field"><label>{studioText("Display Qty")}</label><input type="number" value={exDisplay} onChange={(e) => setExDisplay(Number(e.target.value))} /></div>
            <div className="field" style={{ gridColumn: "1 / -1" }}>
              <label>{studioText("Volume Profile (comma-sep)")}</label>
              <input value={exProfile} onChange={(e) => setExProfile(e.target.value)} />
            </div>
          </div>
          <button className="btn btn-sm" onClick={buildSchedule}>{studioText("Build ")}{exAlgo.toUpperCase()}{studioText(" Schedule")}</button>
          {exOut && (
            <div style={{ marginTop: 8 }}>
              {exOut.slices.map((s: any) => (
                <div key={s.index} style={{ marginBottom: 5 }}>
                  <div className="muted">{studioText("Slice ")}{s.index}: <b>{s.quantity.toFixed(2)}</b></div>
                  <div className="bar-track">
                    <div className="bar-fill" style={{ width: `${Math.min(100, (s.quantity / exOut.total_qty) * 100)}%` }} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="split-2">
        <div className="card">
          <h3>
            <span>{studioText("Live Control Plane & Kill-Switch")}</span>
            <span className={`badge ${cp?.flattened ? "b-bad" : cp?.paused ? "b-warn" : "b-ok"}`}>
              {cp?.flattened ? studioText("FLATTENED") : cp?.paused ? studioText("PAUSED") : studioText("ACTIVE")}
            </span>
          </h3>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 8 }}>
            <button className="btn btn-sec" onClick={() => cpAction("/api/control/pause")}>{studioText("Pause")}</button>
            <button className="btn btn-ok" onClick={() => cpAction("/api/control/resume")}>{studioText("Resume")}</button>
            <button className="btn btn-bad" onClick={() => cpAction("/api/control/flatten")}>{studioText("Emergency Flatten")}</button>
          </div>
          <div className="scroll-box" style={{ maxHeight: 160 }}>
            <table className="grid">
              <thead><tr><th>{studioText("Time (UTC)")}</th><th>{studioText("Action")}</th><th>{studioText("Paused")}</th><th>{studioText("Flattened")}</th></tr></thead>
              <tbody>
                {(cp?.recent_audit_events || []).slice().reverse().map((e: any, i: number) => (
                  <tr key={i}>
                    <td>{e.timestamp_utc}</td>
                    <td>{e.action}</td>
                    <td>{String(e.paused)}</td>
                    <td>{String(e.flattened)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3><span>{studioText("Real Drift Monitor & Dry-Run Alerts")}</span></h3>
          <div className="form-grid" style={{ marginBottom: 6 }}>
            <div className="field">
              <label>{studioText("Return Source")}</label>
              <select value={driftSource} onChange={(e) => setDriftSource(e.target.value as any)}>
                <option value="paper">{studioText("Active Paper Session")}</option>
                <option value="backtest">{studioText("Last Backtest")}</option>
                <option value="custom">{studioText("Custom Returns")}</option>
              </select>
            </div>
            <div className="field">
              <label>{studioText("Alert Provider")}</label>
              <select value={alertProvider} onChange={(e) => setAlertProvider(e.target.value)}>
                <option value="slack">{studioText("Slack")}</option>
                <option value="discord">{studioText("Discord")}</option>
                <option value="webhook">{studioText("Webhook")}</option>
              </select>
            </div>
            {driftSource === "custom" && (
              <div className="field" style={{ gridColumn: "1 / -1" }}>
                <label>{studioText("Live Returns (comma-sep)")}</label>
                <input value={customLiveReturns} onChange={(e) => setCustomLiveReturns(e.target.value)} />
              </div>
            )}
            <div className="field" style={{ gridColumn: "1 / -1" }}>
              <label>{studioText("Alert Title")}</label>
              <input value={alertTitle} onChange={(e) => setAlertTitle(e.target.value)} />
            </div>
          </div>
          <div style={{ display: "flex", gap: 6, marginBottom: 8 }}>
            <button className="btn btn-sm" onClick={runDriftCheck}>{studioText("Check Adaptive Drift")}</button>
            <button
              className="btn btn-sec btn-sm"
              onClick={() =>
                apiPost("/api/alerts/dry-run", {
                  title: alertTitle,
                  message: `Dry-run incident verification (${driftSource})`,
                  severity: "warning",
                  provider: alertProvider,
                }).then((d) => setOpsOut({ key: "Dry-run delivered ({0}): {1}", values: [alertProvider, d.delivered] }))
              }
            >{studioText("Dry-Run Alert")}</button>
          </div>
          {opsOut && <div className="banner banner-ok">{studioText(opsOut.key, opsOut.values)}</div>}
        </div>
      </div>

      <div className="split-2">
        <div className="card">
          <h3>
            <span>{studioText("Broker Environment Readiness (Names Only)")}</span>
            <div style={{ display: "flex", gap: 5 }}>
              <button
                className="btn btn-sec btn-sm"
                onClick={() => {
                  const lines = Array.from(
                    new Set(brokers.flatMap((b: any) => b.missing_env_vars || []))
                  ).map((k) => `${k}=`);
                  navigator.clipboard?.writeText(lines.join("\n"));
                }}
              >{studioText("Copy .env Template")}</button>
              <button className="btn btn-sec btn-sm" onClick={refreshBrokers}>{studioText("Refresh")}</button>
            </div>
          </h3>
          <table className="grid">
            <thead><tr><th>{studioText("Broker")}</th><th>{studioText("Platform")}</th><th>{studioText("Status")}</th><th>{studioText("Missing Env Vars")}</th></tr></thead>
            <tbody>
              {brokers.map((b) => (
                <tr key={b.broker_id}>
                  <td>{b.label}</td>
                  <td>{b.platform}</td>
                  <td>
                    <span className={`badge ${b.configured ? "b-ok" : "b-warn"}`}>
                      {b.configured ? studioText("READY") : studioText("MISSING")}
                    </span>
                  </td>
                  <td style={{ fontFamily: "monospace", fontSize: 10.5 }}>
                    {(b.missing_env_vars || []).join(", ") || "-"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="card">
          <h3>
            <span>{studioText("Live Status Stream (SSE)")}</span>
            <div style={{ display: "flex", gap: 5 }}>
              <button className={`btn btn-sm ${sseActive ? "btn-bad" : "btn-ok"}`} onClick={toggleSse}>
                {sseActive ? studioText("Pause Stream") : studioText("Connect Live")}
              </button>
              <button
                className="btn btn-sec btn-sm"
                onClick={() => apiGet<string>("/api/stream/status").then((t) => setStreamTxt(String(t)))}
              >{studioText("Snapshot")}</button>
            </div>
          </h3>
          <pre className="log-box">{streamTxt}</pre>
        </div>
      </div>
    </div>
  );
};
