import { studioText } from "../i18n";
import React, { useEffect, useState } from "react";
import { apiGet, apiPost } from "../api";

interface Props {
  features: any[];
  candles: any[];
  onSpecChange?: (spec: Record<string, any>) => void;
  onPlotStrategy: (data: any) => void;
  onToast: (msg: string, level?: string) => void;
}

const OPERANDS = [
  "close",
  "ema_fast",
  "ema_slow",
  "sma20",
  "vwap",
  "rsi14",
  "macd",
  "macd_signal",
  "bb_upper",
  "bb_lower",
  "30",
  "70",
  "0",
];
const OPS = [">", "<", ">=", "<=", "crosses_above", "crosses_below"];

const SWEEP_AXES: Record<string, { label: string; values: number[] }> = {
  risk_per_trade_pct: { label: "Risk %", values: [0.005, 0.01, 0.02] },
  rr_ratio: { label: "R:R Ratio", values: [1.5, 2.0, 3.0] },
  stop_atr_mult: { label: "Stop ATR", values: [1.0, 1.5, 2.5] },
  trailing_stop_atr: { label: "Trail ATR", values: [0.0, 1.5, 2.5] },
  breakeven_r: { label: "BE (R)", values: [0.0, 1.0, 1.5] },
};

interface RuleItem {
  left: string;
  op: string;
  right: string;
}

const EquitySvg: React.FC<{ curve: number[]; color?: string; height?: number }> = ({
  curve,
  color = "#22c55e",
  height = 95,
}) => {
  if (!curve || curve.length < 2) return null;
  const minV = Math.min(...curve);
  const maxV = Math.max(...curve);
  const span = maxV - minV || 1;
  const w = 420;
  const pad = 8;
  const pts = curve
    .map((v, i) => {
      const x = pad + (i / (curve.length - 1)) * (w - pad * 2);
      const y = height - pad - ((v - minV) / span) * (height - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <svg viewBox={`0 0 ${w} ${height}`} style={{ width: "100%", height, display: "block" }}>
      <polyline fill="none" stroke={color} strokeWidth={1.8} points={pts} />
      <text x={pad} y={13} fill="var(--muted)" fontSize="9">${maxV.toFixed(0)}</text>
      <text x={pad} y={height - 4} fill="var(--muted)" fontSize="9">${minV.toFixed(0)}</text>
    </svg>
  );
};

export const StrategyBuilderTab: React.FC<Props> = ({ features, candles, onSpecChange, onPlotStrategy, onToast }) => {
  const [name, setName] = useState("EMA Cross");
  const [combine, setCombine] = useState("and");
  const [longRules, setLongRules] = useState<RuleItem[]>([
    { left: "ema_fast", op: "crosses_above", right: "ema_slow" },
  ]);
  const [shortRules, setShortRules] = useState<RuleItem[]>([
    { left: "ema_fast", op: "crosses_below", right: "ema_slow" },
  ]);
  const [exitLongRules, setExitLongRules] = useState<RuleItem[]>([]);
  const [exitShortRules, setExitShortRules] = useState<RuleItem[]>([]);
  const [eq, setEq] = useState(100000);
  const [riskPct, setRiskPct] = useState(1.0);
  const [atrMult, setAtrMult] = useState(1.5);
  const [rr, setRr] = useState(2.0);
  const [dll, setDll] = useState(2000);
  const [tdd, setTdd] = useState(3000);
  const [sessionFilter, setSessionFilter] = useState<"all" | "london" | "ny" | "rth">("all");
  const [trailAtr, setTrailAtr] = useState(0);
  const [beR, setBeR] = useState(0);
  const [savedPresets, setSavedPresets] = useState<any[]>([]);
  const [selectedPreset, setSelectedPreset] = useState("");
  const [result, setResult] = useState<any>(null);
  const [wfResult, setWfResult] = useState<any>(null);
  const [sweep, setSweep] = useState<any>(null);
  const [xAxis, setXAxis] = useState("risk_per_trade_pct");
  const [yAxis, setYAxis] = useState("rr_ratio");

  const allOperands = Array.from(new Set([...OPERANDS, ...features.map((f) => f.name)]));

  const loadPresets = () => {
    apiGet("/api/strategy/presets")
      .then((d) => setSavedPresets(d.presets || []))
      .catch(() => {});
  };

  useEffect(() => {
    loadPresets();
  }, []);

  const buildSpec = () => ({
    name,
    combine,
    long_rules: longRules,
    short_rules: shortRules,
    exit_long_rules: exitLongRules,
    exit_short_rules: exitShortRules,
    initial_equity: eq,
    risk_per_trade_pct: riskPct / 100.0,
    stop_atr_mult: atrMult,
    rr_ratio: rr,
    daily_loss_limit_usd: dll,
    trailing_max_dd_usd: tdd,
    session_filter: sessionFilter,
    trailing_stop_atr: trailAtr,
    breakeven_r: beR,
  });

  useEffect(() => {
    onSpecChange?.(buildSpec());
  }, [name, combine, longRules, shortRules, exitLongRules, exitShortRules, eq, riskPct,
    atrMult, rr, dll, tdd, sessionFilter, trailAtr, beR]);

  const applyPreset = (kind: string) => {
    if (kind === "ema_cross") {
      setName("EMA Cross");
      setLongRules([{ left: "ema_fast", op: "crosses_above", right: "ema_slow" }]);
      setShortRules([{ left: "ema_fast", op: "crosses_below", right: "ema_slow" }]);
    } else if (kind === "rsi_rev") {
      setName("RSI Reversal");
      setLongRules([{ left: "rsi14", op: "<", right: "32" }]);
      setShortRules([{ left: "rsi14", op: ">", right: "68" }]);
    } else if (kind === "vwap_pull") {
      setName("VWAP Pullback");
      setLongRules([{ left: "close", op: "crosses_above", right: "vwap" }]);
      setShortRules([{ left: "close", op: "crosses_below", right: "vwap" }]);
    } else {
      setName("Bollinger Breakout");
      setLongRules([{ left: "close", op: ">", right: "bb_upper" }]);
      setShortRules([{ left: "close", op: "<", right: "bb_lower" }]);
    }
    setExitLongRules([]);
    setExitShortRules([]);
  };

  const loadSavedPreset = (presetName: string) => {
    setSelectedPreset(presetName);
    const found = savedPresets.find((p) => p.name === presetName);
    if (!found?.payload) return;
    const pl = found.payload;
    if (pl.name) setName(pl.name);
    if (pl.combine) setCombine(pl.combine);
    if (Array.isArray(pl.long_rules)) setLongRules(pl.long_rules);
    if (Array.isArray(pl.short_rules)) setShortRules(pl.short_rules);
    if (Array.isArray(pl.exit_long_rules)) setExitLongRules(pl.exit_long_rules);
    if (Array.isArray(pl.exit_short_rules)) setExitShortRules(pl.exit_short_rules);
    if (pl.session_filter) setSessionFilter(pl.session_filter);
    if (typeof pl.trailing_stop_atr === "number") setTrailAtr(pl.trailing_stop_atr);
    if (typeof pl.breakeven_r === "number") setBeR(pl.breakeven_r);
    onToast(studioText("Loaded preset \"{0}\"", [presetName]), "ok");
  };

  const savePreset = async () => {
    try {
      const res = await apiPost("/api/strategy/presets", { name, spec: buildSpec() });
      loadPresets();
      setSelectedPreset(res.name);
      onToast(studioText("Saved preset {0}", [res.name]), "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const deletePreset = async () => {
    if (!selectedPreset) return;
    try {
      await apiPost("/api/strategy/presets/delete", { name: selectedPreset });
      setSelectedPreset("");
      loadPresets();
      onToast(studioText("Deleted preset \"{0}\"", [selectedPreset]), "info");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const runStrategy = async () => {
    try {
      const data = await apiPost("/api/strategy/backtest", { ...buildSpec(), candles });
      setResult(data);
      onPlotStrategy({ ...data, name });
      onToast(studioText("Strategy backtest done: {0} trades", [data.valuation?.trade_count || 0]), "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const compareBaselines = async () => {
    try {
      const data = await apiPost("/api/strategy/baseline", { spec: buildSpec(), seed: 42, candles });
      onToast(studioText("Rule PnL {0} · random sanity (seed 42) {1}", [data.rule.valuation.net_pnl_usd, data.random.valuation.net_pnl_usd]), "info");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const runWalkForward = async () => {
    try {
      const data = await apiPost("/api/strategy/walk-forward", {
        spec: buildSpec(),
        candles,
        is_fraction: 0.7,
      });
      setWfResult(data);
      onToast(studioText("Chronological IS/OOS walk-forward complete"), "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const runGridSweep = async () => {
    try {
      const data = await apiPost("/api/strategy/sweep", {
        spec: buildSpec(),
        candles,
        x_param: xAxis,
        x_values: SWEEP_AXES[xAxis].values,
        y_param: yAxis,
        y_values: SWEEP_AXES[yAxis].values,
      });
      setSweep(data);
      onToast(studioText("Custom 3×3 Sweep complete on \"{0}\"", [name]), "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const applySweepCell = (c: any) => {
    const applyOne = (param: string, val: number) => {
      if (param === "risk_per_trade_pct") setRiskPct(Number((val * 100).toFixed(2)));
      else if (param === "rr_ratio") setRr(val);
      else if (param === "stop_atr_mult") setAtrMult(val);
      else if (param === "trailing_stop_atr") setTrailAtr(val);
      else if (param === "breakeven_r") setBeR(val);
    };
    applyOne(c.x_param, c.x_value);
    applyOne(c.y_param, c.y_value);
    onToast(studioText("Applied {0}={1}, {2}={3}", [c.x_param, c.x_value, c.y_param, c.y_value]), "ok");
  };

  const renderRules = (rules: RuleItem[], setter: React.Dispatch<React.SetStateAction<RuleItem[]>>) =>
    rules.map((r, i) => (
      <div className="rule-row" key={i}>
        <select
          value={r.left}
          onChange={(e) => {
            const copy = [...rules];
            copy[i] = { ...r, left: e.target.value };
            setter(copy);
          }}
        >
          {allOperands.map((o) => <option key={o} value={o}>{o}</option>)}
        </select>
        <select
          value={r.op}
          onChange={(e) => {
            const copy = [...rules];
            copy[i] = { ...r, op: e.target.value };
            setter(copy);
          }}
        >
          {OPS.map((o) => <option key={o} value={o}>{o}</option>)}
        </select>
        <input
          list="sb-operands-list"
          value={r.right}
          onChange={(e) => {
            const copy = [...rules];
            copy[i] = { ...r, right: e.target.value };
            setter(copy);
          }}
        />
        <button className="btn btn-bad btn-sm" onClick={() => setter(rules.filter((_, idx) => idx !== i))}>
          &times;
        </button>
      </div>
    ));

  return (
    <div id="strategy-builder-tab">
      <datalist id="sb-operands-list">
        {allOperands.map((o) => <option key={o} value={o} />)}
      </datalist>

      <div className="split-2">
        <div className="card">
          <h3>
            <span>{studioText("Composer No-Code Strategy Builder")}</span>
            <span className="badge b-ok">{studioText("Custom Rules + Exits")}</span>
          </h3>
          <div style={{ display: "flex", gap: 5, flexWrap: "wrap", marginBottom: 8, alignItems: "center" }}>
            <button className="btn btn-sec btn-sm" onClick={() => applyPreset("ema_cross")}>{studioText("EMA Cross")}</button>
            <button className="btn btn-sec btn-sm" onClick={() => applyPreset("rsi_rev")}>{studioText("RSI Rev")}</button>
            <button className="btn btn-sec btn-sm" onClick={() => applyPreset("vwap_pull")}>{studioText("VWAP")}</button>
            <button className="btn btn-sec btn-sm" onClick={() => applyPreset("bb_break")}>{studioText("BB Break")}</button>
            <select
              value={selectedPreset}
              onChange={(e) => loadSavedPreset(e.target.value)}
              style={{ padding: "3px 6px", maxWidth: 140 }}
            >
              <option value="">{studioText("Saved presets...")}</option>
              {savedPresets.map((p) => (
                <option key={p.name} value={p.name}>★ {p.name}</option>
              ))}
            </select>
            <button className="btn btn-sec btn-sm" onClick={savePreset}>{studioText("Save")}</button>
            {selectedPreset && (
              <button className="btn btn-bad btn-sm" onClick={deletePreset}>{studioText("Del")}</button>
            )}
          </div>

          <div className="form-grid" style={{ marginBottom: 8 }}>
            <div className="field">
              <label>{studioText("Strategy Name")}</label>
              <input value={name} onChange={(e) => setName(e.target.value)} />
            </div>
            <div className="field">
              <label>{studioText("Combine Entry Rules")}</label>
              <select value={combine} onChange={(e) => setCombine(e.target.value)}>
                <option value="and">{studioText("ALL rules (AND)")}</option>
                <option value="or">{studioText("ANY rule (OR)")}</option>
              </select>
            </div>
          </div>

          <div className="muted" style={{ fontWeight: 600, marginBottom: 3 }}>{studioText("LONG Entry Rules")}</div>
          {renderRules(longRules, setLongRules)}
          <button
            className="btn btn-sec btn-sm"
            style={{ marginBottom: 7 }}
            onClick={() => setLongRules([...longRules, { left: "ema_fast", op: "crosses_above", right: "ema_slow" }])}
          >{studioText("+ Long Rule")}</button>

          <div className="muted" style={{ fontWeight: 600, marginBottom: 3 }}>{studioText("SHORT Entry Rules")}</div>
          {renderRules(shortRules, setShortRules)}
          <button
            className="btn btn-sec btn-sm"
            style={{ marginBottom: 7 }}
            onClick={() => setShortRules([...shortRules, { left: "ema_fast", op: "crosses_below", right: "ema_slow" }])}
          >{studioText("+ Short Rule")}</button>

          <div style={{ borderTop: "1px solid var(--border)", paddingTop: 6, marginTop: 4 }}>
            <div className="muted" style={{ fontWeight: 600, marginBottom: 3 }}>{studioText("Optional Custom Exit Rules (OR)")}</div>
            {renderRules(exitLongRules, setExitLongRules)}
            {renderRules(exitShortRules, setExitShortRules)}
            <div style={{ display: "flex", gap: 5 }}>
              <button
                className="btn btn-sec btn-sm"
                onClick={() => setExitLongRules([...exitLongRules, { left: "rsi14", op: ">", right: "70" }])}
              >{studioText("+ Exit Long")}</button>
              <button
                className="btn btn-sec btn-sm"
                onClick={() => setExitShortRules([...exitShortRules, { left: "rsi14", op: "<", right: "30" }])}
              >{studioText("+ Exit Short")}</button>
            </div>
          </div>
        </div>

        <div className="card">
          <h3>
            <span>{studioText("Risk, Session, Trailing & Execution")}</span>
            <span className={`badge ${result?.risk_status?.daily_locked ? "b-bad" : "b-ok"}`}>
              {result?.risk_status?.daily_locked ? studioText("LOCKOUT") : studioText("SAFE")}
            </span>
          </h3>
          <div className="form-grid">
            <div className="field">
              <label>{studioText("Initial Equity ($)")}</label>
              <input type="number" value={eq} onChange={(e) => setEq(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>{studioText("Risk / Trade (%)")}</label>
              <input type="number" step="0.1" value={riskPct} onChange={(e) => setRiskPct(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>{studioText("Stop ATR Mult")}</label>
              <input type="number" step="0.1" value={atrMult} onChange={(e) => setAtrMult(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>{studioText("R:R Ratio")}</label>
              <input type="number" step="0.1" value={rr} onChange={(e) => setRr(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>{studioText("Session Filter (UTC)")}</label>
              <select value={sessionFilter} onChange={(e) => setSessionFilter(e.target.value as any)}>
                <option value="all">{studioText("All Hours")}</option>
                <option value="london">{studioText("London (07–16)")}</option>
                <option value="ny">{studioText("New York (13–21)")}</option>
                <option value="rth">{studioText("US RTH (14–21)")}</option>
              </select>
            </div>
            <div className="field">
              <label>{studioText("Trailing Stop (ATR, 0=off)")}</label>
              <input type="number" step="0.2" min={0} value={trailAtr} onChange={(e) => setTrailAtr(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>{studioText("Auto-Breakeven (R, 0=off)")}</label>
              <input type="number" step="0.2" min={0} value={beR} onChange={(e) => setBeR(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>{studioText("Daily Loss Limit ($)")}</label>
              <input type="number" value={dll} onChange={(e) => setDll(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>{studioText("Trailing Max DD ($)")}</label>
              <input type="number" value={tdd} onChange={(e) => setTdd(Number(e.target.value))} />
            </div>
          </div>

          <div style={{ display: "flex", gap: 6, marginTop: 10 }}>
            <button className="btn btn-ok" style={{ flex: 1 }} disabled={candles.length < 5} onClick={runStrategy}>{studioText("Run in Strategy Tester")}</button>
            <button className="btn btn-sec" id="btn-strategy-wf" onClick={runWalkForward}>{studioText("Walk-Forward IS/OOS")}</button>
            <button className="btn btn-sec" onClick={compareBaselines}>{studioText("Compare random sanity")}</button>
          </div>

          {result && (
            <div style={{ marginTop: 8 }}>
              <div className="banner banner-ok">{studioText("Trades: ")}<b>{result.valuation.trade_count}</b>{studioText(" · Net PnL:")}{" "}
                <b>${result.valuation.net_pnl_usd}</b>{studioText(" · Win:")}{" "}
                <b>{result.valuation.win_rate_pct}%</b>{studioText(" · DD:")}{" "}
                <b>{result.valuation.max_drawdown_pct}%</b>
              </div>
              <EquitySvg curve={result.equity_curve} />
            </div>
          )}

          {wfResult && (
            <div style={{ marginTop: 8, paddingTop: 8, borderTop: "1px solid var(--border)" }}>
              <div className="muted" style={{ fontWeight: 600, marginBottom: 4 }}>{studioText("Chronological Split (IS ")}{wfResult.is_bars}{studioText(" / OOS ")}{wfResult.oos_bars}{studioText(" bars) · Overfit Ratio:")}{" "}
                <b>{wfResult.overfit_ratio ?? "N/A"}</b>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, fontSize: 11 }}>
                <div className="banner">
                  <b>{studioText("IS:")}</b>{studioText(" PnL $")}{wfResult.in_sample.valuation.net_pnl_usd}{studioText(" · Sharpe ")}{wfResult.in_sample.valuation.sharpe_ratio}
                </div>
                <div className="banner">
                  <b>{studioText("OOS:")}</b>{studioText(" PnL $")}{wfResult.out_of_sample.valuation.net_pnl_usd}{studioText(" · Sharpe ")}{wfResult.out_of_sample.valuation.sharpe_ratio}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <h3>
          <span>{studioText("Custom Strategy 2D Parameter Sweep (Click cell to apply)")}</span>
          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <select value={xAxis} onChange={(e) => setXAxis(e.target.value)} style={{ padding: "3px 5px" }}>
              {Object.entries(SWEEP_AXES).map(([k, v]) => <option key={k} value={k}>X: {v.label}</option>)}
            </select>
            <select value={yAxis} onChange={(e) => setYAxis(e.target.value)} style={{ padding: "3px 5px" }}>
              {Object.entries(SWEEP_AXES).map(([k, v]) => <option key={k} value={k}>Y: {v.label}</option>)}
            </select>
            <button className="btn btn-sm" id="btn-custom-sweep" onClick={runGridSweep}>{studioText("Run 3×3 Sweep")}</button>
          </div>
        </h3>
        {sweep ? (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8 }}>
            {sweep.cells.map((c: any, idx: number) => {
              const pos = c.net_pnl_usd >= 0;
              return (
                <button
                  key={idx}
                  className="heatmap-cell"
                  onClick={() => applySweepCell(c)}
                  style={{
                    cursor: "pointer",
                    border: "1px solid var(--border)",
                    textAlign: "left",
                    background: pos ? "rgba(38,166,154,0.16)" : "rgba(239,83,80,0.16)",
                  }}
                >
                  <div className="muted">
                    {SWEEP_AXES[c.x_param]?.label || c.x_param} {c.x_param === "risk_per_trade_pct" ? `${(c.x_value * 100).toFixed(1)}%` : c.x_value} ·{" "}
                    {SWEEP_AXES[c.y_param]?.label || c.y_param} {c.y_value}
                  </div>
                  <div className={pos ? "pos" : "neg"} style={{ fontWeight: 700, fontSize: 13.5 }}>
                    {pos ? "+" : ""}${c.net_pnl_usd}
                  </div>
                  <div className="muted">{studioText("Sharpe ")}{c.sharpe_ratio}{studioText(" · DD -")}{c.max_drawdown_pct}% ({c.trade_count}t)
                  </div>
                </button>
              );
            })}
          </div>
        ) : (
          <div className="muted">{studioText("Runs directly against your custom entry/exit rules above (no hardcoded strategy).")}</div>
        )}
      </div>

      {result?.trades?.length > 0 && (
        <div className="card">
          <h3><span>{studioText("Inline Strategy Trade Ledger (")}{result.trades.length}{studioText(" trades)")}</span></h3>
          <div className="scroll-box" style={{ maxHeight: 180 }}>
            <table className="grid">
              <thead>
                <tr><th>#</th><th>{studioText("Side")}</th><th>{studioText("Entry")}</th><th>{studioText("Exit")}</th><th>{studioText("Reason")}</th><th>{studioText("PnL ($)")}</th></tr>
              </thead>
              <tbody>
                {result.trades.slice(0, 60).map((t: any) => (
                  <tr key={t.trade_id}>
                    <td>{t.trade_id}</td>
                    <td><span className={`badge ${t.side === "long" ? "b-ok" : "b-bad"}`}>{t.side}</span></td>
                    <td>{Number(t.entry_price).toFixed(2)}</td>
                    <td>{Number(t.exit_price).toFixed(2)}</td>
                    <td className="muted">{t.reason}</td>
                    <td className={t.pnl_usd >= 0 ? "pos" : "neg"}>{t.pnl_usd >= 0 ? "+" : ""}${Number(t.pnl_usd).toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
