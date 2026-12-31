import { studioText } from "../i18n";
import React, { useEffect, useState } from "react";
import { apiGet, apiPost } from "../api";

interface ScriptTemplate {
  id?: string;
  name: string;
  code: string;
}

interface Props {
  onScriptResult: (result: any) => void;
  onToast: (msg: string, level?: string) => void;
}

const DEFAULT_SCRIPT = `# Write readable rules without Pine Script syntax
fast = ema(close, 9)
slow = ema(close, 21)
r = rsi(close, 14)
plot('EMA 9', fast, pane='main', color='#f59e0b')
plot('EMA 21', slow, pane='main', color='#2962ff')
risk(pct=1.0, stop_atr=1.5, rr=2.0)
buy when fast crosses above slow
sell when fast crosses below slow
`;

const REF_TOKENS = [
  "ema(close, 9)",
  "sma(close, 20)",
  "rsi(close, 14)",
  "atr(14)",
  "vwap()",
  "supertrend(10, 3.0)",
  "causal_fvg()",
  "zscore(close, 20)",
  "cross_above(a, b)",
  "cross_below(a, b)",
  "buy when a crosses above b",
  "sell when a crosses below b",
  "plot('Line', series, pane='main', color='#2962ff')",
  "risk(pct=1.0, stop_atr=1.5, rr=2.0)",
];

export const ScriptEditorPanel: React.FC<Props> = ({ onScriptResult, onToast }) => {
  const [templates, setTemplates] = useState<ScriptTemplate[]>([]);
  const [savedScripts, setSavedScripts] = useState<ScriptTemplate[]>([]);
  const [name, setName] = useState("EMA Cross Rule");
  const [code, setCode] = useState(DEFAULT_SCRIPT);
  const [running, setRunning] = useState(false);
  const [showRef, setShowRef] = useState(false);
  const [lastResult, setLastResult] = useState<any>(null);
  const [errorMsg, setErrorMsg] = useState("");

  const loadScripts = () => {
    apiGet("/api/scripts")
      .then((d) => {
        setTemplates(d.templates || []);
        setSavedScripts(d.saved || []);
      })
      .catch(() => {});
  };

  useEffect(() => {
    loadScripts();
  }, []);

  const handleSelect = (val: string) => {
    if (!val) return;
    const found = [...templates, ...savedScripts].find((item) => item.name === val);
    if (found) {
      setName(found.name);
      setCode(found.code);
      setErrorMsg("");
    }
  };

  const handleSave = async () => {
    setErrorMsg("");
    try {
      await apiPost("/api/scripts/save", { name, code });
      loadScripts();
      onToast(studioText("Saved script \"{0}\"", [name]), "ok");
    } catch (err: any) {
      setErrorMsg(err.message);
    }
  };

  const handleDelete = async () => {
    setErrorMsg("");
    try {
      await apiPost("/api/scripts/delete", { name });
      loadScripts();
      onToast(studioText("Deleted script \"{0}\"", [name]), "info");
    } catch (err: any) {
      setErrorMsg(err.message);
    }
  };

  const lineCount = code.split("\n").length;

  const handleRun = async () => {
    setRunning(true);
    setErrorMsg("");
    try {
      const res = await apiPost("/api/scripts/run", { code, initial_equity: 100000 });
      setLastResult(res);
      onScriptResult(res);
      onToast(
        studioText("Script: {0} signals · {1} trades · {2}", [(res.signals || []).length, (res.trades || []).length, (res.causal_passed ? studioText("CAUSAL PASS") : studioText("LEAK"))]),
        res.causal_passed ? "ok" : "warn"
      );
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setRunning(false);
    }
  };

  const onKeyDown = (ev: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (ev.key === "Tab") {
      ev.preventDefault();
      const target = ev.currentTarget;
      const start = target.selectionStart;
      const end = target.selectionEnd;
      const next = code.slice(0, start) + "  " + code.slice(end);
      setCode(next);
      requestAnimationFrame(() => {
        target.selectionStart = start + 2;
        target.selectionEnd = start + 2;
      });
    } else if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
      ev.preventDefault();
      handleRun();
    }
  };

  return (
    <div className="script-ed-root" id="script-editor-panel">
      <div className="script-ed-bar">
        <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
          <select defaultValue="" onChange={(e) => handleSelect(e.target.value)} style={{ padding: "3px 6px" }}>
            <option value="">{studioText("Templates...")}</option>
            {templates.map((t) => (
              <option key={t.id || t.name} value={t.name}>{t.name}</option>
            ))}
            {savedScripts.map((s) => (
              <option key={`saved-${s.name}`} value={s.name}>★ {s.name}</option>
            ))}
          </select>
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder={studioText("Script name")} style={{ width: 135, padding: "3px 6px" }} />
          <button className="btn btn-sec btn-sm" onClick={handleSave}>{studioText("Save")}</button>
          {savedScripts.some((s) => s.name === name) && (
            <button className="btn btn-bad btn-sm" onClick={handleDelete}>{studioText("Del")}</button>
          )}
          <button className="btn btn-sec btn-sm" onClick={() => setShowRef((v) => !v)}>
            {showRef ? studioText("Hide Syntax") : studioText("Syntax")}
          </button>
        </div>

        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          {lastResult && (
            <span className={`badge ${lastResult.causal_passed ? "b-ok" : "b-bad"}`} id="script-causal-badge">
              {lastResult.causal_passed ? studioText("CAUSAL PASS") : studioText("LEAK DETECTED")}
            </span>
          )}
          <button className="btn btn-ok btn-sm" id="btn-run-script" onClick={handleRun} disabled={running}>
            {running ? studioText("Running...") : studioText("Run & Plot")}
          </button>
        </div>
      </div>

      {showRef && (
        <div className="script-ed-ref">
          {REF_TOKENS.map((tok) => (
            <code
              key={tok}
              className="script-ed-chip"
              onClick={() => setCode((prev) => `${prev.trimEnd()}\n${tok}\n`)}
              title={studioText("Click to insert")}
            >
              {tok}
            </code>
          ))}
        </div>
      )}

      <div style={{ display: "flex", width: "100%", flex: 1, minHeight: 0 }}>
        <div
          aria-hidden="true"
          style={{
            padding: "8px 6px",
            textAlign: "right",
            fontFamily: "monospace",
            fontSize: 11,
            lineHeight: "18px",
            color: "var(--muted)",
            borderRight: "1px solid var(--border)",
            userSelect: "none",
            minWidth: 28,
            overflow: "hidden",
          }}
        >
          {Array.from({ length: lineCount }, (_, i) => (
            <div key={i}>{i + 1}</div>
          ))}
        </div>
        <textarea
          className="script-ed-area"
          value={code}
          onChange={(e) => setCode(e.target.value)}
          onKeyDown={onKeyDown}
          spellCheck={false}
          aria-label={studioText("QRL Script Editor")}
          style={{ flex: 1, lineHeight: "18px" }}
        />
      </div>

      <div className="script-ed-foot">
        {errorMsg ? (
          <span className="neg">{studioText(errorMsg)}</span>
        ) : lastResult ? (
          <span>{studioText("Signals: ")}<b>{(lastResult.signals || []).length}</b>{studioText(" · Trades:")}{" "}
            <b>{(lastResult.trades || []).length}</b>{studioText(" · Net PnL:")}{" "}
            <b className={lastResult.valuation?.net_pnl_usd >= 0 ? "pos" : "neg"}>
              {lastResult.valuation?.net_pnl_usd >= 0 ? "+$" : "-$"}
              {Math.abs(lastResult.valuation?.net_pnl_usd || 0).toFixed(2)}
            </b>{" "}{studioText("· Sharpe: ")}<b>{lastResult.valuation?.sharpe_ratio ?? 0}</b>{studioText(" · Plots:")}{" "}
            <b>{(lastResult.plots || []).length}</b>
          </span>
        ) : (
          <span className="muted">{studioText("Tip: Supports plain rules (`buy when fast crosses above slow`) & Ctrl+Enter to run.")}</span>
        )}
      </div>
    </div>
  );
};
