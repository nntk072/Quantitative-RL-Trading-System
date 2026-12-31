import { studioText, type StudioMessage } from "../i18n";
import React, { useEffect, useState } from "react";
import { apiGet, apiPost } from "../api";

interface Props {
  symbol: string;
  timeframe: string;
  source: string;
  onFeaturesChanged: (features: any[], promoted: string[]) => void;
  onPlotFeature: (audit: any) => void;
  onSendPromotedToTrain?: (promoted: string[]) => void;
  onToast: (msg: string, level?: string) => void;
}

export const DataLabTab: React.FC<Props> = ({
  symbol,
  timeframe,
  source,
  onFeaturesChanged,
  onPlotFeature,
  onSendPromotedToTrain,
  onToast,
}) => {
  const [name, setName] = useState("mom_z20");
  const [expr, setExpr] = useState("zscore(close, 20)");
  const [pane, setPane] = useState("sub");
  const [desc, setDesc] = useState("20-bar causal price z-score");
  const [features, setFeatures] = useState<any[]>([]);
  const [runs, setRuns] = useState<any[]>([]);
  const [audit, setAudit] = useState<any>(null);
  const [featureStudy, setFeatureStudy] = useState("");
  const [leaderboard, setLeaderboard] = useState<any[]>([]);
  const [diagnostics, setDiagnostics] = useState<any>(null);
  const [sql, setSql] = useState("SELECT name, expression, pane, promoted_to_rl FROM feature_definitions ORDER BY name");
  const [sqlResult, setSqlResult] = useState<any>(null);
  const [catalog, setCatalog] = useState<any[]>([]);
  const [dataFiles, setDataFiles] = useState<string[]>([]);
  const [fileA, setFileA] = useState("");
  const [fileB, setFileB] = useState("");
  const [qualityOut, setQualityOut] = useState<any>(null);
  const [resampleTf, setResampleTf] = useState("M15");
  const [resampleOut, setResampleOut] = useState<any>(null);
  const [archiveMsg, setArchiveMsg] = useState<StudioMessage | null>(null);
  const [recResult, setRecResult] = useState<any>(null);

  const refreshLab = async () => {
    try {
      const d = await apiGet("/api/research/features");
      setFeatures(d.features || []);
      setRuns(d.runs || []);
      onFeaturesChanged(d.features || [], d.promoted_features || []);
    } catch {
      // ignore initial error
    }
  };

  const refreshCatalog = async () => {
    try {
      const [d, f] = await Promise.all([
        apiGet("/api/catalog?dir=data"),
        apiGet("/api/data/files").catch(() => ({ files: [] })),
      ]);
      setCatalog(d.entries || []);
      const files: string[] = f.files || [];
      setDataFiles(files);
      if (files.length && !fileA) setFileA(files[0]);
      if (files.length > 1 && !fileB) setFileB(files[1]);
      else if (files.length === 1 && !fileB) setFileB(files[0]);
    } catch {
      // ignore
    }
  };

  const runDiagnostics = async () => {
    try {
      const d = await apiGet("/api/features/diagnostics");
      setDiagnostics(d);
      onToast(studioText("Computed diagnostics for {0} features", [(d.features || []).length]), "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const deleteFeature = async (featName: string) => {
    try {
      await apiPost("/api/research/features/delete", { name: featName });
      onToast(studioText("Deleted feature \"{0}\"", [featName]), "info");
      refreshLab();
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const runQualityAudit = async () => {
    if (!fileA) {
      onToast(studioText("Select a dataset file first."), "warn");
      return;
    }
    try {
      const q = await apiPost("/api/data/quality", { path: fileA });
      setQualityOut(q);
      onToast(studioText("Quality audit: {0}", [(q.passed ? studioText("PASS") : studioText("ISSUES FOUND"))]), q.passed ? "ok" : "warn");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const runCausalResample = async () => {
    if (!fileA) return;
    try {
      const r = await apiPost("/api/data/resample", { path: fileA, timeframe: resampleTf });
      setResampleOut(r);
      refreshCatalog();
      onToast(studioText("Resampled → {0}", [r.output_path]), "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  useEffect(() => {
    refreshLab();
    refreshCatalog();
  }, []);

  const registerFeature = async () => {
    try {
      const d = await apiPost("/api/research/features/register", {
        name,
        expression: expr,
        pane,
        description: desc,
      });
      onToast(studioText("Saved {0} to DuckDB", [d.name]), "ok");
      refreshLab();
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const evalFeature = async (plot: boolean, override?: any) => {
    try {
      const payload = override || { name, expression: expr, pane, symbol, timeframe, study_id: featureStudy || undefined };
      const d = await apiPost("/api/research/features/evaluate", payload);
      setAudit(d);
      refreshLab();
      if (plot) {
        onPlotFeature(d);
      }
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const promoteFeature = async (featName: string, promoted: boolean) => {
    try {
      const d = await apiPost("/api/research/features/promote", { name: featName, promoted, study_id: featureStudy || undefined });
      onToast(studioText("{0} promoted={1}", [d.name, d.promoted_to_rl]), "ok");
      refreshLab();
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const runBatchScreen = async () => {
    try {
      const d = await apiPost("/api/research/features/screen", { symbol, timeframe });
      setLeaderboard(d.results || []);
      refreshLab();
      onToast(studioText("Auto-screened {0} causal features", [(d.results || []).length]), "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const runSql = async () => {
    try {
      const d = await apiPost("/api/research/sql", { sql, limit: 100 });
      setSqlResult(d);
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const downloadArchive = async () => {
    try {
      const d = await apiPost("/api/data/download-local", { source, symbol, timeframe, limit: 500 });
      setArchiveMsg({ key: "Archived {0} bars → {1} (SHA {2})", values: [d.bar_count, d.path, String(d.sha256).slice(0, 10)] });
      refreshCatalog();
      onToast(studioText("Saved {0}", [d.path]), "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const quickReconcile = async () => {
    if (fileA && fileB) {
      try {
        const d = await apiPost("/api/reconcile/files", {
          primary_path: fileA,
          reference_path: fileB,
        });
        setRecResult(d);
        onToast(studioText("Reconciled {0} vs {1}", [fileA, fileB]), "ok");
        return;
      } catch (err: any) {
        onToast(err.message, "warn");
        return;
      }
    }
    onToast(studioText("Select two local CSV/Parquet files under data/ to reconcile."), "warn");
  };

  return (
    <div>
      <div className="card">
        <h3>
          <span>{studioText("Model Indicator & Causal Feature Research Lab (DuckDB)")}</span>
          <span className="badge b-info">{features.length}{studioText(" features")}</span>
        </h3>
        <label>{studioText("Registered study ID ")}<input value={featureStudy} onChange={e => setFeatureStudy(e.target.value)}
          placeholder={studioText("Empty for exploratory evaluation")} /></label>
        <div
          className="form-grid"
          style={{ gridTemplateColumns: "150px 1fr 105px 180px", marginBottom: 8 }}
        >
          <div className="field">
            <label>{studioText("Feature Name")}</label>
            <input id="fl-name" value={name} onChange={(e) => setName(e.target.value)} />
          </div>
          <div className="field">
            <label>{studioText("Causal Expression (AST-Safe)")}</label>
            <input id="fl-expr" value={expr} onChange={(e) => setExpr(e.target.value)} />
          </div>
          <div className="field">
            <label>{studioText("Pane")}</label>
            <select value={pane} onChange={(e) => setPane(e.target.value)}>
              <option value="sub">{studioText("Sub Pane")}</option>
              <option value="main">{studioText("Main Chart")}</option>
            </select>
          </div>
          <div className="field">
            <label>{studioText("Description")}</label>
            <input value={desc} onChange={(e) => setDesc(e.target.value)} />
          </div>
        </div>
        <div style={{ display: "flex", gap: 7, flexWrap: "wrap", marginBottom: 8 }}>
          <button className="btn" onClick={registerFeature}>{studioText("Save to Research DB")}</button>
          <button className="btn btn-ok" onClick={() => evalFeature(false)}>{studioText("Run Causal & IC Audit")}</button>
          <button className="btn btn-sec" onClick={() => evalFeature(true)}>{studioText("Audit & Plot on Chart")}</button>
          <button className="btn" onClick={runBatchScreen}>{studioText("Auto-Research Screen All")}</button>
          <button className="btn btn-sec" id="btn-feature-diag" onClick={runDiagnostics}>{studioText("Correlation & IC Decay")}</button>
          {onSendPromotedToTrain && (
            <button
              className="btn btn-ok btn-sm"
              onClick={() =>
                onSendPromotedToTrain(
                  features.filter((f) => f.promoted_to_rl).map((f) => f.name)
                )
              }
            >{studioText("Use Promoted → Train Tab")}</button>
          )}
        </div>
        {diagnostics && diagnostics.features?.length > 0 && (
          <div className="split-2" style={{ marginBottom: 8 }}>
            <div className="scroll-box" style={{ maxHeight: 170 }}>
              <div className="muted" style={{ fontWeight: 600, marginBottom: 4 }}>{studioText("Pairwise Correlation Matrix")}</div>
              <table className="grid" style={{ fontSize: 10 }}>
                <thead>
                  <tr>
                    <th />
                    {diagnostics.features.map((fn: string) => <th key={fn}>{fn}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {diagnostics.features.map((fn: string, i: number) => (
                    <tr key={fn}>
                      <td><b>{fn}</b></td>
                      {(diagnostics.correlation_matrix[i] || []).map((val: number, j: number) => {
                        const alpha = Math.min(0.65, Math.abs(val) * 0.65);
                        const bg = val >= 0 ? `rgba(38,166,154,${alpha})` : `rgba(239,83,80,${alpha})`;
                        return (
                          <td key={j} style={{ background: bg, textAlign: "center" }}>
                            {val.toFixed(2)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="scroll-box" style={{ maxHeight: 170 }}>
              <div className="muted" style={{ fontWeight: 600, marginBottom: 4 }}>{studioText("IC Decay by Forward Horizon (bars)")}</div>
              <table className="grid" style={{ fontSize: 10.5 }}>
                <thead>
                  <tr>
                    <th>{studioText("Feature")}</th>
                    {(diagnostics.horizons || []).map((h: number) => <th key={h}>+{h}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {(diagnostics.ic_decay || []).map((row: any) => (
                    <tr key={row.feature}>
                      <td><b>{row.feature}</b></td>
                      {(row.values || []).map((v: number | null, j: number) => (
                        <td key={j} className={v === null ? "muted" : v >= 0 ? "pos" : "neg"}>
                          {v === null ? "—" : v.toFixed(3)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
        {audit && (
          <div className={`banner ${audit.causal_passed ? "banner-ok" : "banner-bad"}`} id="fl-audit-out">
            <b>{audit.name}</b>{studioText(" · Causal: ")}<b>{audit.causal_passed ? studioText("PASS") : studioText("LEAK")}</b>{" "}{studioText("· IC-1: ")}<b>{audit.ic_1 ?? "-"}</b>{studioText(" · IC-5: ")}<b>{audit.ic_5 ?? "-"}</b>{" "}{studioText("· Train IC-5: ")}<b>{audit.ic_train_5 ?? "-"}</b>{studioText(" · Val IC-5:")}{" "}
            <b>{audit.ic_val_5 ?? "-"}</b>{studioText(" · Rank-IC: ")}<b>{audit.rank_ic_5 ?? "-"}</b>{" "}
            {studioText(" · Q5-Q1 spread: ")}<b>{audit.quintile_spread_bps ?? "-"}{studioText(" bps")}</b>
          </div>
        )}
        {leaderboard.length > 0 && (
          <div className="scroll-box" style={{ maxHeight: 200, marginBottom: 8 }} id="fl-leaderboard">
            <table className="grid">
              <thead>
                <tr>
                  <th>{studioText("Rank")}</th>
                  <th>{studioText("Feature")}</th>
                  <th>{studioText("Causal")}</th>
                  <th>{studioText("IC-5")}</th>
                  <th>{studioText("Train IC")}</th>
                  <th>{studioText("Val IC")}</th>
                  <th>{studioText("Rank-IC")}</th>
                  <th>{studioText("Q5-Q1 bps")}</th>
                </tr>
              </thead>
              <tbody>
                {leaderboard.map((r, i) => (
                  <tr key={r.name}>
                    <td>#{i + 1}</td>
                    <td><b>{r.name}</b></td>
                    <td><span className={`badge ${r.causal_passed ? "b-ok" : "b-bad"}`}>{r.causal_passed ? studioText("PASS") : studioText("LEAK")}</span></td>
                    <td>{r.ic_5 ?? "-"}</td>
                    <td>{r.ic_train_5 ?? "-"}</td>
                    <td>{r.ic_val_5 ?? "-"}</td>
                    <td>{r.rank_ic_5 ?? "-"}</td>
                    <td>{r.quintile_spread_bps ?? "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <div className="split-2">
          <div className="scroll-box" style={{ maxHeight: 220 }}>
            <table className="grid">
              <thead>
                <tr>
                  <th>{studioText("Name")}</th>
                  <th>{studioText("Expression")}</th>
                  <th>{studioText("RL")}</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {features.map((f) => (
                  <tr key={f.name}>
                    <td><b>{f.name}</b></td>
                    <td style={{ fontFamily: "monospace", fontSize: 11 }}>{f.expression}</td>
                    <td>{f.promoted_to_rl ? <span className="badge b-ok">{studioText("RL")}</span> : "-"}</td>
                    <td style={{ whiteSpace: "nowrap" }}>
                      <button
                        className="btn btn-sec btn-sm"
                        onClick={() => evalFeature(true, { name: f.name, expression: f.expression, pane: f.pane, symbol, timeframe })}
                      >{studioText("Plot")}</button>{" "}
                      <button
                        className="btn btn-ok btn-sm"
                        onClick={() => promoteFeature(f.name, !f.promoted_to_rl)}
                      >
                        {f.promoted_to_rl ? studioText("Unpromote") : studioText("Promote")}
                      </button>{" "}
                      <button
                        className="btn btn-bad btn-sm"
                        onClick={() => deleteFeature(f.name)}
                        title={studioText("Delete custom feature")}
                      >
                        &times;
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="scroll-box" style={{ maxHeight: 220 }}>
            <table className="grid">
              <thead>
                <tr>
                  <th>{studioText("Feature")}</th>
                  <th>{studioText("Causal")}</th>
                  <th>{studioText("IC-5")}</th>
                  <th>{studioText("Rank-IC")}</th>
                  <th>Q5-Q1</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((x) => (
                  <tr key={x.run_id}>
                    <td><b>{x.feature_name}</b></td>
                    <td><span className={`badge ${x.causal_passed ? "b-ok" : "b-bad"}`}>{x.causal_passed ? studioText("PASS") : studioText("LEAK")}</span></td>
                    <td>{x.ic_5 ?? "-"}</td>
                    <td>{x.rank_ic_5 ?? "-"}</td>
                    <td>{x.quintile_spread_bps ?? "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="split-2">
        <div className="card">
          <h3>
            <span>{studioText("Read-Only DuckDB SQL Explorer")}</span>
            <button className="btn btn-sm" onClick={runSql}>{studioText("Run SELECT")}</button>
          </h3>
          <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginBottom: 6 }}>
            <button className="btn btn-sec btn-sm" onClick={() => setSql("SELECT name, expression, pane, promoted_to_rl FROM feature_definitions ORDER BY name")}>{studioText("Features")}</button>
            <button className="btn btn-sec btn-sm" onClick={() => setSql("SELECT * FROM trade_journal ORDER BY created_utc DESC LIMIT 25")}>{studioText("Journal")}</button>
            <button className="btn btn-sec btn-sm" onClick={() => setSql("SELECT name, updated_utc FROM user_scripts ORDER BY updated_utc DESC LIMIT 25")}>{studioText("Scripts")}</button>
            <button className="btn btn-sec btn-sm" onClick={() => setSql("SELECT account_id, name, role, account_size_usd, max_daily_loss_usd FROM copy_accounts ORDER BY role")}>{studioText("Copy Accounts")}</button>
          </div>
          <textarea
            rows={3}
            style={{ width: "100%", fontFamily: "ui-monospace, monospace", marginBottom: 7 }}
            value={sql}
            onChange={(e) => setSql(e.target.value)}
          />
          {sqlResult && (
            <div className="scroll-box" style={{ maxHeight: 180 }}>
              <table className="grid">
                <thead>
                  <tr>
                    {(sqlResult.columns || []).map((c: string) => (
                      <th key={c}>{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {(sqlResult.rows || []).map((row: any[], i: number) => (
                    <tr key={i}>
                      {row.map((cell, j) => (
                        <td key={j}>{cell == null ? studioText("null") : String(cell)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="card">
          <h3>
            <span>{studioText("Local Data Archive & Reconciliation")}</span>
            <button className="btn btn-sec btn-sm" onClick={refreshCatalog}>{studioText("Scan Catalog")}</button>
          </h3>
          <div className="form-grid" style={{ marginBottom: 6 }}>
            <div className="field">
              <label>{studioText("File A (Audit / Resample / Primary)")}</label>
              <select value={fileA} onChange={(e) => setFileA(e.target.value)}>
                <option value="">{studioText("Select file...")}</option>
                {dataFiles.map((f) => <option key={f} value={f}>{f}</option>)}
              </select>
            </div>
            <div className="field">
              <label>{studioText("File B (Reference for Reconcile)")}</label>
              <select value={fileB} onChange={(e) => setFileB(e.target.value)}>
                <option value="">{studioText("Select file...")}</option>
                {dataFiles.map((f) => <option key={f} value={f}>{f}</option>)}
              </select>
            </div>
          </div>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 8, alignItems: "center" }}>
            <button className="btn btn-sm" onClick={downloadArchive}>{studioText("Archive ")}{symbol} ({timeframe})
            </button>
            <button className="btn btn-sec btn-sm" onClick={runQualityAudit}>{studioText("Audit Quality")}</button>
            <button className="btn btn-sec btn-sm" onClick={quickReconcile}>{studioText("Reconcile A vs B")}</button>
            <select value={resampleTf} onChange={(e) => setResampleTf(e.target.value)} style={{ padding: "3px 5px" }}>
              {["M5", "M15", "M30", "H1", "H4", "D1"].map((tf) => <option key={tf} value={tf}>{tf}</option>)}
            </select>
            <button className="btn btn-sec btn-sm" onClick={runCausalResample}>{studioText("Causal Resample")}</button>
          </div>
          {qualityOut && (
            <div className={`banner ${qualityOut.passed ? "banner-ok" : "banner-warn"}`} style={{ fontSize: 11 }}>
              <b>{qualityOut.path}</b>: {qualityOut.bar_count}{studioText(" bars · Dupes: ")}{qualityOut.duplicate_timestamps} ·{" "}{studioText("Monotonic: ")}{String(qualityOut.is_monotonic)}{studioText(" · ZeroVol: ")}{qualityOut.zero_volume_bars} ·{" "}{studioText("5σ Outliers: ")}{qualityOut.outlier_bars_5sigma}{studioText(" · NaNs: ")}{qualityOut.nan_cells}
            </div>
          )}
          {resampleOut && (
            <div className="banner banner-ok" style={{ fontSize: 11 }}>{studioText("Resampled ")}{resampleOut.source_bars} → {resampleOut.output_bars}{studioText(" bars (")}{resampleOut.output_path})
            </div>
          )}
          {archiveMsg && <div className="banner banner-ok">{studioText(archiveMsg.key, archiveMsg.values)}</div>}
          {recResult && (
            <div className={`banner ${recResult.passed ? "banner-ok" : "banner-bad"}`}>{studioText("Overlap: ")}<b>{recResult.overlap_bars}</b>{studioText(" · Max Diff:")}{" "}
              <b>{recResult.max_diff_bps}{studioText(" bps")}</b>{studioText(" · Bad Prints: ")}<b>{recResult.bad_print_count}</b>
            </div>
          )}
          <div className="scroll-box" style={{ maxHeight: 160 }}>
            <table className="grid">
              <thead>
                <tr>
                  <th>{studioText("Path")}</th>
                  <th>{studioText("Format")}</th>
                  <th>{studioText("Size")}</th>
                  <th>{studioText("Symbol / TF")}</th>
                </tr>
              </thead>
              <tbody>
                {catalog.map((e) => (
                  <tr key={e.path}>
                    <td style={{ fontFamily: "monospace" }}>{e.path}</td>
                    <td>{e.file_format}</td>
                    <td>{Math.round((e.size_bytes || 0) / 1024)}{studioText(" KB")}</td>
                    <td>{e.symbol}{e.timeframe ? ` / ${e.timeframe}` : ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
