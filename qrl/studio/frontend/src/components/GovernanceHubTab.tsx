import { studioNumberLocale } from "../i18n";
import { studioText } from "../i18n";
import React, { useEffect, useRef, useState } from "react";
import { apiGet, apiPost } from "../api";
import type { HistoricalSelection } from "./HistoricalChart";

function HistoricalReview({ evidence }: { evidence: any }) {
  const [revision, setRevision] = useState<string | null>(evidence.review?.revision ?? null);
  const [note, setNote] = useState<string>(evidence.review?.note ?? "");
  const [tags, setTags] = useState<string>((evidence.review?.tags ?? []).join(", "));
  const [playbook, setPlaybook] = useState<string>(evidence.review?.playbook ?? "");
  const [message, setMessage] = useState("");
  return <section aria-label={studioText("Historical trade review")}>
    <h4>{studioText("Trade review")}</h4>
    <label>{studioText("Tags ")}<input value={tags} onChange={e => setTags(e.target.value)} placeholder={studioText("Comma-separated tags")} /></label>
    <label>{studioText("Playbook ")}<input value={playbook} onChange={e => setPlaybook(e.target.value)} /></label>
    <label>{studioText("Note ")}<textarea value={note} onChange={e => setNote(e.target.value)} /></label>
    <button onClick={async () => {
      try {
        const saved = await apiPost<any>("/api/results/review", {
          run: evidence.run, position_id: evidence.position_id, decision_id: evidence.decision_id,
          account: evidence.review_account, revision, note, playbook,
          tags: tags.split(",").map(t => t.trim()).filter(Boolean),
        });
        setRevision(saved.revision); setMessage("Review saved separately from the ledger.");
      } catch (e: any) { setMessage(e.message); }
    }}>{studioText("Save trade review")}</button>
    {message && <p role="status">{studioText(message)}</p>}
  </section>;
}

type SubSection =
  | "overview"
  | "preflight"
  | "datasets"
  | "config"
  | "studies"
  | "compare"
  | "risk"
  | "operations";

interface Props {
  onToast?: (msg: string, level?: string) => void;
  onOpenHistorical?: (selection: HistoricalSelection) => void;
}

function statusBadgeClass(status: string): string {
  const s = String(status || "").toLowerCase();
  if (["ready", "verified", "comparable", "available", "active", "valid"].includes(s)) return "b-ok";
  if (["warning", "diagnostic", "discovered", "idle"].includes(s)) return "b-warn";
  if (["blocked", "incompatible", "breached", "invalid", "missing"].includes(s)) return "b-bad";
  return "b-info";
}

function fmtMetric(m: { value: number | null; availability: string } | undefined, suffix = ""): string {
  if (!m || m.availability !== "available" || m.value === null) return "Unavailable";
  return `${m.value}${suffix}`;
}

export const GovernanceHubTab: React.FC<Props> = ({ onToast, onOpenHistorical }) => {
  const [section, setSection] = useState<SubSection>("overview");
  const [overview, setOverview] = useState<any>(null);
  const [datasets, setDatasets] = useState<any>(null);
  const [coverage, setCoverage] = useState<any>(null);
  const [workspaceId, setWorkspaceId] = useState("");
  const [workspaceDesign, setWorkspaceDesign] = useState('{"question":"","prerequisites":[],"scope":"","factors":[],"cost":"","seeds":[],"metric":"","stop_rule":"","data_permissions":""}');
  const [workspaceRevision, setWorkspaceRevision] = useState<any>(null);
  const saveWorkspace = async (stage: string) => {
    try {
      const result = await apiPost("/api/governance/study-workspace", {
        study_id: workspaceId, design: JSON.parse(workspaceDesign), stage,
        parent: workspaceRevision?.revision || null,
      });
      setWorkspaceRevision(result);
      onToast?.(studioText("Saved {0} revision {1}", [stage, result.revision.slice(0, 12)]), "ok");
    } catch (e: any) { setErrorMsg(e.message); }
  };
  const [risk, setRisk] = useState<any>(null);
  const [ops, setOps] = useState<any>(null);

  const [runQuery, setRunQuery] = useState("");
  const [selectedRun, setSelectedRun] = useState<any>(null);
  const [ckptVerdict, setCkptVerdict] = useState<any>(null);
  const [bookmarks, setBookmarks] = useState<string[]>(() => {
    try {
      const raw = localStorage.getItem("qrl_studio_run_bookmarks");
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  });

  const [studyQuery, setStudyQuery] = useState("");
  const [studyModule, setStudyModule] = useState("");
  const [studyPage, setStudyPage] = useState(1);
  const [studies, setStudies] = useState<any>(null);
  const [dryRunResult, setDryRunResult] = useState<any>(null);
  const [showRawDryRun, setShowRawDryRun] = useState(false);

  const [overridesText, setOverridesText] = useState("");
  const [configLevel, setConfigLevel] = useState<"basic" | "research" | "expert">("basic");
  const [resolvedCfg, setResolvedCfg] = useState<any>(null);
  const [previewPeriod, setPreviewPeriod] = useState("development");
  const [previewStudy, setPreviewStudy] = useState("artifacts.identity_and_atomic_storage");
  const [previewSeed, setPreviewSeed] = useState(42);
  const [actionPreview, setActionPreview] = useState<any>(null);

  const [comparePaths, setComparePaths] = useState<string[]>([]);
  const [compareResult, setCompareResult] = useState<any>(null);
  const [ledgerPath, setLedgerPath] = useState("");
  const [ledgerResult, setLedgerResult] = useState<any>(null);
  const [historyPosition, setHistoryPosition] = useState("");
  const [historyResult, setHistoryResult] = useState<any>(null);
  const [ledgerResultRun, setLedgerResultRun] = useState("");
  const [calendar, setCalendar] = useState<any>(null);
  const [calendarDay, setCalendarDay] = useState("");
  const calendarRequest = useRef(0);
  const loadCalendar = async (day = "", offset = 0) => {
    const request = ++calendarRequest.current;
    setCalendar(null); setHistoryResult(null); setHistoryPosition("");
    try {
      const result = await apiPost<any>("/api/results/calendar", { run: ledgerPath, day, offset });
      if (request !== calendarRequest.current) return;
      setCalendar(result); setCalendarDay(day);
    } catch (e: any) { if (request === calendarRequest.current) setErrorMsg(e.message); }
  };
  const [pairLeft, setPairLeft] = useState("");
  const [pairRight, setPairRight] = useState("");
  const [pairResult, setPairResult] = useState<any>(null);
  const downloadResult = async (format: "json" | "csv" | "html" | "zip") => {
    try {
      let content: BlobPart;
      if (format === "zip") {
        const d = await apiPost("/api/results/export", { run: ledgerPath });
        content = Uint8Array.from(atob(d.archive_base64), c => c.charCodeAt(0));
      } else {
        const data = await apiPost("/api/results/ledger", { run: ledgerPath });
        const rows = Object.entries(data.metrics || {}).map(([metric, value]) => ({ metric, value }));
        const escape = (v: unknown) => String(v ?? "unavailable").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
        content = format === "json" ? JSON.stringify(data, null, 2)
          : format === "csv" ? "ledger_sha256,metric,value\n" + rows.map(r => [data.ledger_sha256, r.metric, r.value ?? "unavailable"].join(",")).join("\n")
          : "<!doctype html><meta charset=utf-8><title>Ledger report</title><h1>Ledger report</h1><p>" + escape(data.ledger_sha256)
            + "</p><table>" + rows.map(r => "<tr><td>" + escape(r.metric) + "</td><td>" + escape(r.value) + "</td></tr>").join("") + "</table>";
      }
      const url = URL.createObjectURL(new Blob([content], { type: "application/octet-stream" }));
      const link = document.createElement("a"); link.href = url; link.download = `ledger-report.${format}`; link.click();
      URL.revokeObjectURL(url);
    } catch (e: any) { setErrorMsg(e.message); }
  };
  const [showAlerts, setShowAlerts] = useState(false);
  const [guidanceGoal, setGuidanceGoal] = useState("browse_studies");
  const [savedFilters, setSavedFilters] = useState<{ label: string; q: string; mod: string }[]>(() => {
    try {
      const raw = localStorage.getItem("qrl_studio_saved_filters_v1");
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  });
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    setErrorMsg("");
    apiGet("/api/governance/overview")
      .then((d) => {
        setOverview(d);
        setOps(d.operations);
      })
      .catch((e: any) => setErrorMsg(e.message));
  }, []);

  useEffect(() => {
    if (section === "datasets" && !datasets) {
      apiGet("/api/governance/datasets").then(setDatasets).catch((e: any) => setErrorMsg(e.message));
    } else if (section === "risk" && !risk) {
      apiGet("/api/governance/risk").then(setRisk).catch((e: any) => setErrorMsg(e.message));
    } else if (section === "operations") {
      apiGet("/api/governance/operations").then(setOps).catch((e: any) => setErrorMsg(e.message));
    } else if (section === "config" && !resolvedCfg) {
      apiPost("/api/governance/config", { overrides: [] }).then(setResolvedCfg).catch((e: any) => setErrorMsg(e.message));
    }
  }, [section]);

  useEffect(() => {
    if (section !== "operations") return;
    let active = true;
    let inFlight = false;
    let timer: number | undefined;
    const schedule = () => {
      if (active && !document.hidden) timer = window.setTimeout(refresh, 10000);
    };
    const refresh = async () => {
      window.clearTimeout(timer);
      if (!active || document.hidden || inFlight) return;
      inFlight = true;
      try {
        const measurements = await apiGet("/api/governance/measurements");
        if (active && !document.hidden) setOps((previous: any) => previous ? { ...previous, ...measurements } : previous);
      } catch {
        if (active) setOps((previous: any) => previous ? {
          ...previous,
          gpu_utilization: { status: "unknown", value_pct: null, source: "unmeasured" },
          training_progress: { status: "unknown", monitor_label: "train_prefix_monitor", eta_seconds: null },
        } : previous);
      } finally {
        inFlight = false;
        schedule();
      }
    };
    const onVisibility = () => {
      window.clearTimeout(timer);
      if (!document.hidden) void refresh();
    };
    schedule();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      active = false;
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [section]);

  useEffect(() => {
    if (section !== "studies") return;
    const qs = new URLSearchParams({
      q: studyQuery,
      module: studyModule,
      page: String(studyPage),
      page_size: "15",
    });
    apiGet(`/api/governance/studies?${qs.toString()}`)
      .then(setStudies)
      .catch((e: any) => setErrorMsg(e.message));
  }, [section, studyQuery, studyModule, studyPage]);

  const openRunDetail = (relPath: string) => {
    setCkptVerdict(null);
    apiGet(`/api/governance/run-detail?path=${encodeURIComponent(relPath)}`)
      .then(setSelectedRun)
      .catch((e: any) => onToast?.(e.message, "warn"));
  };

  const toggleBookmark = (relPath: string) => {
    const next = bookmarks.includes(relPath)
      ? bookmarks.filter((x) => x !== relPath)
      : [...bookmarks, relPath];
    setBookmarks(next);
    try {
      localStorage.setItem("qrl_studio_run_bookmarks", JSON.stringify(next));
    } catch {
      // ignore
    }
  };

  const runDryRun = async (studyId: string) => {
    setErrorMsg("");
    try {
      const res = await apiPost("/api/governance/studies/dry-run", { study_id: studyId });
      setDryRunResult(res);
      setShowRawDryRun(false);
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  const resolveConfig = async () => {
    setErrorMsg("");
    const overrides = overridesText
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
    try {
      const res = await apiPost("/api/governance/config", { overrides });
      setResolvedCfg(res);
      onToast?.(studioText("Resolved config SHA: {0}", [String(res.resolved_sha256).slice(0, 12)]), "ok");
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  const buildPreview = async () => {
    setErrorMsg("");
    const overrides = overridesText
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
    try {
      const res = await apiPost("/api/governance/preview-action", {
        action: "train",
        study_id: previewStudy,
        period_role: previewPeriod,
        seed: previewSeed,
        overrides,
      });
      setActionPreview(res);
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  const runComparison = async () => {
    setErrorMsg("");
    try {
      const res = await apiPost("/api/governance/compare", { run_paths: comparePaths });
      setCompareResult(res);
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  const runs: any[] = (overview?.runs || []).filter((r: any) =>
    !runQuery.trim()
      ? true
      : JSON.stringify(r).toLowerCase().includes(runQuery.trim().toLowerCase())
  );
  const saveCurrentFilter = () => {
    const label = `${studyModule || "All"} · ${studyQuery || "*"}`.trim();
    const next = [...savedFilters.filter((f) => f.label !== label), { label, q: studyQuery, mod: studyModule }];
    setSavedFilters(next);
    try {
      localStorage.setItem("qrl_studio_saved_filters_v1", JSON.stringify(next));
    } catch {
      // ignore
    }
    onToast?.(studioText("Saved filter \"{0}\"", [label]), "ok");
  };

  const removeSavedFilter = (label: string) => {
    const next = savedFilters.filter((f) => f.label !== label);
    setSavedFilters(next);
    try {
      localStorage.setItem("qrl_studio_saved_filters_v1", JSON.stringify(next));
    } catch {
      // ignore
    }
  };

  const preflight = overview?.preflight;
  const attentionItems: any[] = preflight
    ? Object.values(preflight.readiness_groups || {})
        .flat()
        .filter((c: any) => c && (c.status === "warning" || c.status === "blocked"))
    : [];

  const navItems: [SubSection, string][] = [
    ["overview", "Overview & Runs"],
    ["preflight", "Preflight"],
    ["datasets", "Datasets & Causality"],
    ["config", "Config & Preview"],
    ["studies", "Studies"],
    ["compare", "Compare & Evidence"],
    ["risk", "Risk & Paper"],
    ["operations", "Operations"],
  ];

  const onTabListKeyDown = (ev: React.KeyboardEvent<HTMLDivElement>) => {
    const idx = navItems.findIndex(([k]) => k === section);
    if (ev.key === "ArrowRight") {
      ev.preventDefault();
      setSection(navItems[(idx + 1) % navItems.length][0]);
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      setSection(navItems[(idx - 1 + navItems.length) % navItems.length][0]);
    }
  };

  return (
    <div id="governance-hub">
      <div className="card" style={{ padding: "8px 12px", marginBottom: 10 }}>
        <div style={{ display: "flex", gap: 5, flexWrap: "wrap", alignItems: "center", justifyContent: "space-between" }}>
          <div
            style={{ display: "flex", gap: 4, flexWrap: "wrap" }}
            role="tablist"
            aria-label={studioText("Studio Governance Navigation")}
            onKeyDown={onTabListKeyDown}
          >
            {navItems.map(([key, label]) => (
              <button
                key={key}
                role="tab"
                aria-selected={section === key}
                className={`btn btn-sm ${section === key ? "" : "btn-sec"}`}
                onClick={() => setSection(key)}
              >
                {studioText(label)}
              </button>
            ))}
          </div>
          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <button
              className={`btn btn-sm ${showAlerts ? "" : "btn-sec"}`}
              id="btn-gov-alerts"
              onClick={() => setShowAlerts((v) => !v)}
            >{studioText("Alerts (")}{attentionItems.length})
            </button>
            {preflight && (
              <span className={`badge ${statusBadgeClass(preflight.overall_status)}`}>
                {String(preflight.overall_status).toUpperCase()} · {String(preflight.observed_at_utc).slice(11, 19)}{studioText(" UTC")}</span>
            )}
          </div>
        </div>
      </div>

      {showAlerts && (
        <div className="card" id="gov-alerts-panel" style={{ marginBottom: 10 }}>
          <h3>
            <span>{studioText("Observed Notifications (Passive — No Auto-Launch)")}</span>
            <button className="btn btn-sec btn-sm" onClick={() => setShowAlerts(false)}>&times;</button>
          </h3>
          {attentionItems.length === 0 ? (
            <div className="muted">{studioText("No active warnings or blockers observed.")}</div>
          ) : (
            <table className="grid">
              <tbody>
                {attentionItems.map((item: any) => (
                  <tr key={item.code}>
                    <td style={{ width: 90 }}><span className={`badge ${statusBadgeClass(item.status)}`}>{String(item.status).toUpperCase()}</span></td>
                    <td><b>{item.name}</b> — {item.detail}</td>
                    <td style={{ width: 70, textAlign: "right" }}>
                      <button className="btn btn-sec btn-sm" onClick={() => { setSection("preflight"); setShowAlerts(false); }}>{studioText("Inspect")}</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {errorMsg && <div className="banner banner-bad">{studioText(errorMsg)}</div>}

      {section === "overview" && (
        <div className="split-2">
          <div className="card">
            <h3>
              <span>{studioText("Workspace Runs (")}{runs.length})</span>
              <input
                aria-label={studioText("Search runs")}
                placeholder={studioText("Search run / study...")}
                value={runQuery}
                onChange={(e) => setRunQuery(e.target.value)}
                style={{ width: 170, fontSize: 11.5 }}
              />
            </h3>
            {runs.length === 0 ? (
              <div className="banner" style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6 }}>
                <span>{studioText("No training runs discovered yet. Jump to:")}</span>
                <button className="btn btn-sec btn-sm" onClick={() => setSection("datasets")}>{studioText("Datasets & Causality")}</button>
                <button className="btn btn-sec btn-sm" onClick={() => setSection("studies")}>{studioText("Studies Catalog")}</button>
              </div>
            ) : (
              <div className="scroll-box" style={{ maxHeight: 380 }}>
                <table className="grid">
                  <thead>
                    <tr><th>{studioText("Run")}</th><th>{studioText("Status")}</th><th>{studioText("Actions")}</th></tr>
                  </thead>
                  <tbody>
                    {runs.map((r: any, idx: number) => {
                      const path = String(r.path || r.run_dir || r.name || idx);
                      const pinned = bookmarks.includes(path);
                      return (
                        <tr key={path}>
                          <td>
                            <b>{r.run_id || r.name || path}</b>
                            <div className="muted" style={{ fontSize: 10 }}>{path}</div>
                          </td>
                          <td><span className={`badge ${statusBadgeClass(r.status || "unknown")}`}>{String(r.status || "UNKNOWN").toUpperCase()}</span></td>
                          <td style={{ whiteSpace: "nowrap" }}>
                            <button className="btn btn-sec btn-sm" onClick={() => openRunDetail(path)} style={{ marginRight: 3 }}>{studioText("Details")}</button>
                            <button className={`btn btn-sm ${pinned ? "btn-ok" : "btn-sec"}`} onClick={() => toggleBookmark(path)} aria-label={studioText("Bookmark run")}>
                              {pinned ? "★" : "☆"}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="card">
            <h3>{studioText("Run Details")}</h3>
            {!selectedRun ? (
              <div className="muted">{studioText("Select a run from the left to inspect evidence role, validity, outcome, metric availability, and checkpoint resume eligibility.")}</div>
            ) : (
              <div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 8 }}>
                  <span className="badge b-info">{studioText("Role: ")}{selectedRun.evidence_role}</span>
                  <span className="badge b-info">{studioText("Policy: ")}{selectedRun.policy_label || selectedRun.policy_type}</span>
                  <span className={`badge ${statusBadgeClass(selectedRun.outcome)}`}>{studioText("Outcome: ")}{selectedRun.outcome}</span>
                  <span className={`badge ${statusBadgeClass(selectedRun.validity)}`}>{studioText("Validity: ")}{selectedRun.validity}</span>
                  {selectedRun.selection_blocked && <span className="badge b-bad">{studioText("LOCKED OOS · NO SELECTION")}</span>}
                </div>
                <table className="grid">
                  <tbody>
                    <tr><td>{studioText("Net PnL")}</td><td>{fmtMetric(selectedRun.metrics?.net_pnl_usd, " USD")}</td></tr>
                    <tr><td>{studioText("Sharpe Ratio")}</td><td>{fmtMetric(selectedRun.metrics?.sharpe_ratio)}</td></tr>
                    <tr><td>{studioText("Max Drawdown")}</td><td>{fmtMetric(selectedRun.metrics?.max_drawdown_pct, "%")}</td></tr>
                    <tr><td>{studioText("Win Rate")}</td><td>{fmtMetric(selectedRun.metrics?.win_rate_pct, "%")}</td></tr>
                    <tr><td>{studioText("Trades")}</td><td>{fmtMetric(selectedRun.metrics?.trade_count)}</td></tr>
                  </tbody>
                </table>
                {(selectedRun.checkpoints || []).length > 0 && (
                  <div style={{ marginTop: 8 }}>
                    <b>{studioText("Checkpoints (")}{selectedRun.checkpoints.length})</b>
                    {selectedRun.checkpoints.slice(0, 5).map((ck: string) => (
                      <div key={ck} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 4 }}>
                        <code style={{ fontSize: 10.5 }}>{ck}</code>
                        <button
                          className="btn btn-sec btn-sm"
                          onClick={() =>
                            apiPost("/api/governance/checkpoint-verify", {
                              run_path: selectedRun.rel_path,
                              checkpoint_rel: ck,
                            }).then(setCkptVerdict)
                          }
                        >{studioText("Verify Resume")}</button>
                      </div>
                    ))}
                  </div>
                )}
                {ckptVerdict && (
                  <div className={`banner ${ckptVerdict.resume_allowed ? "banner-ok" : "banner-bad"}`} style={{ marginTop: 8 }}>
                    <b>{String(ckptVerdict.classification).toUpperCase()}</b>{studioText(" · Resume Allowed: ")}<b>{String(ckptVerdict.resume_allowed)}</b>
                    <div style={{ fontSize: 11 }}>{(ckptVerdict.reasons || []).join(" · ")}</div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {section === "preflight" && preflight && (
        <div>
          <div className="card">
            <h3>{studioText("Goal setup guide")}</h3>
            <label htmlFor="preflight-goal">{studioText("Choose a goal")}</label>
            <select id="preflight-goal" value={guidanceGoal} onChange={e => setGuidanceGoal(e.target.value)}>
              {Object.keys(preflight.goals || {}).map(goal =>
                <option key={goal} value={goal}>{studioText(goal.replaceAll("_", " "))}</option>)}
            </select>
            <p className="muted">{preflight.goals?.[guidanceGoal]?.reason}</p>
            {(preflight.goal_guidance?.[guidanceGoal] || []).map((check: any) => (
              <div key={check.code} className="field">
                <b>{check.name} · {studioText(check.scope)}</b>
                <span className={`badge ${statusBadgeClass(check.status)}`}>{String(check.status).toUpperCase()}</span>
                <span>{check.detail}</span>
                <small className="muted">{check.source} · {check.observed_at_utc}</small>
                <span>{studioText("Fix: ")}{check.remediation}</span>
                {check.command && check.status !== "ready" && <button className="btn btn-sec btn-sm" onClick={() => {
                  if (!navigator.clipboard) { onToast?.(studioText("Clipboard unavailable"), "warn"); return; }
                  void navigator.clipboard.writeText(check.command).then(
                    () => onToast?.(studioText("Command copied"), "ok"),
                    () => onToast?.(studioText("Clipboard unavailable"), "warn"),
                  );
                }}>{studioText("Copy command")} · {check.command}</button>}
              </div>
            ))}
            <p className="muted">{studioText("Guidance does not grant execution admission.")}</p>
          </div>
          <div className="kpi-strip">
            {Object.entries(preflight.goals || {}).map(([goal, info]: [string, any]) => (
              <div key={goal} className="kpi-box">
                <div className="lbl">{goal.replace("_", " ").toUpperCase()}</div>
                <div className="val">
                  <span className={`badge ${statusBadgeClass(info.status)}`}>{String(info.status).toUpperCase()}</span>
                </div>
                <div className="muted" style={{ fontSize: 10.5, marginTop: 4 }}>{info.reason}</div>
              </div>
            ))}
          </div>
          <div className="card">
            <h3>{studioText("Run & Study Readiness")}</h3>
            {Object.entries(preflight.readiness_groups || {}).map(([group, items]: [string, any]) => (
              <div key={group} style={{ marginBottom: 10 }}>
                <b style={{ textTransform: "uppercase", fontSize: 11 }}>{group}</b>
                <table className="grid" style={{ marginTop: 3 }}>
                  <tbody>
                    {(items || []).map((c: any) => (
                      <tr key={c.code}>
                        <td style={{ width: 170 }}>{c.name}</td>
                        <td style={{ width: 90 }}><span className={`badge ${statusBadgeClass(c.status)}`}>{String(c.status).toUpperCase()}</span></td>
                        <td>{c.detail}<div className="muted" style={{ fontSize: 10.5 }}>{studioText("Fix: ")}{c.remediation}</div></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ))}
          </div>
          <div className="card" id="developer-checks-card">
            <h3>{studioText("Developer Validation (Separate from Run Readiness)")}</h3>
            <table className="grid">
              <tbody>
                {(preflight.developer_checks || []).map((c: any) => (
                  <tr key={c.code}>
                    <td style={{ width: 170 }}>{c.name}</td>
                    <td style={{ width: 90 }}><span className={`badge ${statusBadgeClass(c.status)}`}>{String(c.status).toUpperCase()}</span></td>
                    <td>{c.detail}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {section === "datasets" && datasets && (
        <div>
          <div className="card">
            <h3>{studioText("Declared Split Timeline")}</h3>
            <p className="muted">{studioText("Chronology: ")}{datasets.chronology_status}{studioText(". Dates describe configuration, and observed data coverage remains unmeasured.")}</p>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 10 }}>
              {(datasets.split_timeline || []).map((seg: any) => (
                <div key={seg.role} className="banner banner-warn" style={{ marginBottom: 0 }}>
                  <b>{seg.label}</b>
                  <div>{seg.start ?? studioText("Unknown")} → {seg.end ?? studioText("Unknown")}</div>
                  <div className="muted">{seg.selection_blocked || datasets.chronology_status !== "declared_valid" ? studioText("Selection blocked") : studioText("Development only")}</div>
                </div>
              ))}
            </div>
            <div className="muted">
              <b>{studioText("HTF alignment:")}</b> {datasets.causality_contract?.htf_alignment} · <b>{studioText("Fit scope:")}</b> {datasets.causality_contract?.fit_scope} · {datasets.causality_contract?.session_mask}
            </div>
          </div>
          <div className="split-2">
            <div className="card">
              <h3>{studioText("Declared Source and Cache")}</h3>
              <pre className="log-box">{JSON.stringify(datasets.declared, null, 2)}</pre>
              <p>{studioText("Cache mode ")}{datasets.cache_status?.mode ?? studioText("unknown")} · {datasets.cache_status?.status}{studioText(" · Identity ")}{datasets.cache_status?.identity_status}</p>
              <p className="muted">{studioText("Feature version ")}{datasets.cache_status?.feature_version} · {datasets.cache_status?.identity_rule}</p>
            </div>
            <div className="card">
              <h3>{studioText("Configured Files (")}{datasets.measured?.file_count ?? 0})</h3>
              <p className="muted">{studioText("Metadata only · Coverage ")}{datasets.measured?.coverage_status ?? studioText("unknown")}{studioText(" · Quality ")}{datasets.measured?.quality_status ?? studioText("unknown")}</p>
              {coverage && <pre className="log-box">{JSON.stringify(coverage, null, 2)}</pre>}
              {datasets.measured?.truncated && <p className="muted">{studioText("File list truncated.")}</p>}
              <div className="scroll-box">
                <table className="grid">
                  <thead><tr><th>{studioText("Path")}</th><th>{studioText("Status")}</th><th>{studioText("Manifest")}</th><th>{studioText("Coverage")}</th></tr></thead>
                  <tbody>
                    {(datasets.measured?.files || []).map((f: any) => (
                      <tr key={f.path}><td>{f.path}</td><td>{f.status}</td><td>{f.manifest_status}</td>
                        <td><button className="btn btn-sec btn-sm" disabled={f.status !== "present" || f.kind !== "bars"}
                          onClick={() => apiPost("/api/governance/datasets/coverage", { path: f.path })
                            .then(setCoverage).catch((e: any) => setErrorMsg(e.message))}>{studioText("Measure")}</button></td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}

      {section === "config" && (
        <div className="split-2">
          <div className="card">
            <h3>
              <span>{studioText("Resolved Config & Diff")}</span>
              <div style={{ display: "flex", gap: 4 }}>
                {(["basic", "research", "expert"] as const).map((lvl) => (
                  <button key={lvl} className={`btn btn-sm ${configLevel === lvl ? "" : "btn-sec"}`} onClick={() => setConfigLevel(lvl)}>
                    {studioText(lvl).toLocaleUpperCase()}
                  </button>
                ))}
              </div>
            </h3>
            <div className="banner banner-warn">{resolvedCfg?.reward_note || studioText("Legacy --reward shaping is distinct from env.reward_mode.")}</div>
            <textarea
              aria-label={studioText("Config overrides")}
              placeholder={studioText("Overrides (one per line), e.g. env.reward_mode=pnl")}
              value={overridesText}
              onChange={(e) => setOverridesText(e.target.value)}
              style={{ width: "100%", height: 70, marginBottom: 6 }}
            />
            <button className="btn btn-sm" onClick={resolveConfig}>{studioText("Resolve & Diff")}</button>
            {resolvedCfg && (
              <>
                <div className="muted" style={{ margin: "6px 0" }}>{studioText("SHA-256: ")}<code>{String(resolvedCfg.resolved_sha256).slice(0, 16)}</code>{studioText(" · Diffs: ")}<b>{(resolvedCfg.diff_from_default || []).length}</b>
                </div>
                <pre className="log-box" style={{ maxHeight: 280 }}>
                  {JSON.stringify(resolvedCfg.views?.[configLevel] || {}, null, 2)}
                </pre>
              </>
            )}
          </div>

          <div className="card">
            <h3>{studioText("Non-Executing Launch Preview")}</h3>
            <div className="form-grid" style={{ marginBottom: 8 }}>
              <div className="field"><label>{studioText("Study ID")}</label><input value={previewStudy} onChange={(e) => setPreviewStudy(e.target.value)} /></div>
              <div className="field"><label>{studioText("Seed")}</label><input type="number" value={previewSeed} onChange={(e) => setPreviewSeed(Number(e.target.value))} /></div>
              <div className="field">
                <label>{studioText("Period Role")}</label>
                <select value={previewPeriod} onChange={(e) => setPreviewPeriod(e.target.value)}>
                  <option value="development">{studioText("Development")}</option>
                  <option value="train">{studioText("Train")}</option>
                  <option value="report_only">{studioText("Locked / Report-Only OOS")}</option>
                </select>
              </div>
            </div>
            <button className="btn btn-ok btn-sm" id="btn-build-preview" onClick={buildPreview}>{studioText("Build Launch Preview")}</button>
            {actionPreview && (
              <div className={`banner ${actionPreview.can_submit ? "banner-ok" : "banner-bad"}`} style={{ marginTop: 8 }}>
                <div><b>{studioText("Preview ID:")}</b> <code>{actionPreview.preview_id}</code>{studioText(" · Executed: ")}<b>{String(actionPreview.executed)}</b></div>
                <div><b>{studioText("Output Scope:")}</b> <code>{actionPreview.output_scope}</code></div>
                <div><b>{studioText("Can Submit:")}</b> <b>{String(actionPreview.can_submit)}</b></div>
                {(actionPreview.blocking_reasons || []).length > 0 && (
                  <div style={{ marginTop: 4 }}>{actionPreview.blocking_reasons.join(" · ")}</div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {section === "studies" && (
        <div className="card">
          <h3>
            <span>{studioText("Registered Studies (")}{studies?.total ?? 0})</span>
            <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
              <input placeholder={studioText("Search studies...")} value={studyQuery} onChange={(e) => { setStudyQuery(e.target.value); setStudyPage(1); }} style={{ width: 160 }} />
              <select value={studyModule} onChange={(e) => { setStudyModule(e.target.value); setStudyPage(1); }}>
                <option value="">{studioText("All modules")}</option>
                {(studies?.modules || []).map((m: string) => <option key={m} value={m}>{m}</option>)}
              </select>
              <button className="btn btn-sec btn-sm" id="btn-save-study-filter" onClick={saveCurrentFilter}>{studioText("Save Filter")}</button>
            </div>
          </h3>
          <details><summary>{studioText("Study workspace revisions")}</summary>
            <p>{studioText("Workspace revisions do not grant run admission.")}</p>
            <input placeholder={studioText("Study ID")} value={workspaceId} onChange={e => setWorkspaceId(e.target.value)} />
            <textarea value={workspaceDesign} onChange={e => { setWorkspaceDesign(e.target.value); setWorkspaceRevision(null); }} />
            {(["draft", "registered", "frozen"] as const).map(stage => <button key={stage}
              disabled={stage === "registered" && workspaceRevision?.stage !== "draft" || stage === "frozen" && workspaceRevision?.stage !== "registered"}
              onClick={() => saveWorkspace(stage)}>{studioText(stage)}</button>)}
            {workspaceRevision && <code>{workspaceRevision.revision}</code>}
          </details>
          {savedFilters.length > 0 && (
            <div style={{ display: "flex", gap: 5, flexWrap: "wrap", marginBottom: 6 }} id="saved-filters-bar">
              {savedFilters.map((f) => (
                <span key={f.label} className="badge b-info" style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                  <span onClick={() => { setStudyQuery(f.q); setStudyModule(f.mod); setStudyPage(1); }}>{f.label}</span>
                  <button
                    style={{ border: "none", background: "transparent", color: "inherit", cursor: "pointer", padding: 0, fontWeight: 700 }}
                    onClick={() => removeSavedFilter(f.label)}
                    aria-label={studioText("Remove filter {0}", [f.label])}
                  >
                    ×
                  </button>
                </span>
              ))}
            </div>
          )}
          {dryRunResult && (
            <div className="banner banner-warn" id="study-dry-run-summary">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span>
                  <b>{dryRunResult.study_id}</b> — <b>{dryRunResult.summary_label}</b>{studioText(" · Steps: ")}{dryRunResult.step_count}{studioText(" · Blocked: ")}{dryRunResult.blocked_count}{studioText(" · Passed: ")}<b>{String(dryRunResult.passed)}</b>
                </span>
                <button className="btn btn-sec btn-sm" onClick={() => setShowRawDryRun((v) => !v)}>
                  {showRawDryRun ? studioText("Hide JSON") : studioText("Inspector JSON")}
                </button>
              </div>
              {showRawDryRun && <pre className="log-box" style={{ marginTop: 6 }}>{JSON.stringify(dryRunResult.raw_payload, null, 2)}</pre>}
            </div>
          )}
          <div className="scroll-box" style={{ maxHeight: 360 }}>
            <table className="grid">
              <thead><tr><th>{studioText("ID")}</th><th>{studioText("Module")}</th><th>{studioText("Type")}</th><th>{studioText("Checks")}</th><th>{studioText("Action")}</th></tr></thead>
              <tbody>
                {(studies?.items || []).map((s: any) => (
                  <tr key={s.id}>
                    <td><b>{s.id}</b><div className="muted" style={{ fontSize: 10.5 }}>{s.question}</div></td>
                    <td>{s.module_id}</td>
                    <td><span className="badge b-info">{s.type}</span></td>
                    <td>{s.checks_count}<details><summary>{studioText("Study details")}</summary>
                      <pre>{JSON.stringify({ scope: s.scope ?? "unknown", factors: s.factors ?? "unknown",
                        cost: s.cost ?? "unknown", seeds: s.seeds ?? "unknown", metric: s.metric ?? "unknown",
                        stop_rule: s.stop_rule ?? "unknown", data_permissions: s.data_permissions ?? "unknown",
                        prerequisites: s.prerequisites, revision: s.revision, checks: s.checks }, null, 2)}</pre>
                    </details></td>
                    <td><button className="btn btn-sec btn-sm" onClick={() => runDryRun(s.id)}>{studioText("Dry-Run")}</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div style={{ display: "flex", gap: 6, justifyContent: "flex-end", marginTop: 6 }}>
            <button className="btn btn-sec btn-sm" disabled={studyPage <= 1} onClick={() => setStudyPage((p) => p - 1)}>{studioText("Prev")}</button>
            <span className="muted">{studioText("Page ")}{studyPage}</span>
            <button className="btn btn-sec btn-sm" disabled={(studies?.items || []).length < 15} onClick={() => setStudyPage((p) => p + 1)}>{studioText("Next")}</button>
          </div>
        </div>
      )}

      {section === "compare" && (
        <div className="card">
          <h3>{studioText("Verified ledger results")}</h3>
          <input placeholder={studioText("outputs/run/ledger")} value={ledgerPath} onChange={e => {
            calendarRequest.current++;
            setLedgerPath(e.target.value); setLedgerResult(null); setHistoryResult(null); setHistoryPosition(""); setCalendar(null);
          }} />
          <button onClick={() => apiPost("/api/results/ledger", { run: ledgerPath })
            .then(r => { setLedgerResult(r); setLedgerResultRun(ledgerPath); })
            .catch(e => setErrorMsg(e.message))}>{studioText("Inspect ledger")}</button>
          {ledgerResult && ledgerResultRun === ledgerPath && <pre className="log-box">{JSON.stringify(ledgerResult, null, 2)}</pre>}
          {ledgerResultRun === ledgerPath && ledgerResult && Object.keys(ledgerResult.nonfinite_values ?? {}).length > 0 &&
            <p>{studioText("Non-finite metrics are shown as null. Their original values are listed in nonfinite_values.")}</p>}
          {ledgerResultRun === ledgerPath && ledgerResult?.trades && <label>{studioText("Recorded positions")}<select value={historyPosition} onChange={e => setHistoryPosition(e.target.value)}>
              <option value="">{studioText("Select a position")}</option>
              {[...new Set<string>((ledgerResult.trades as any[]).map(t => String(t.position_id ?? "")).filter(Boolean))]
                .map(id => <option key={id} value={id}>{id}</option>)}
            </select>
            {ledgerResult.trades_truncated && <small>{studioText("First 1,000 rows shown. Enter another position ID below.")}</small>}
          </label>}
          <button onClick={() => void loadCalendar()}>{studioText("Load decision calendar")}</button>
          {calendar?.run === ledgerPath && <section aria-label={studioText("Decision calendar")}>
            <p>{studioText("UTC decision dates")}</p>
            <button onClick={() => void loadCalendar()}>{studioText("All dates")}</button>
            {Object.entries(calendar.days).map(([day, count]) => <button key={day}
              aria-pressed={calendarDay === day} onClick={() => void loadCalendar(day)}>{day} ({String(count)})</button>)}
            <label>{studioText("Calendar positions")}<select value={historyPosition} onChange={e => { setHistoryPosition(e.target.value); setHistoryResult(null); }}>
                <option value="">{studioText("Select a position")}</option>
                {calendar.positions.map((p: any) => <option key={p.position_id} value={p.position_id}>{p.day} · {p.position_id}</option>)}
              </select>
            </label>
            <button disabled={calendar.offset === 0} onClick={() => void loadCalendar(calendarDay, Math.max(0, calendar.offset - 100))}>{studioText("Previous positions")}</button>
            <button disabled={calendar.offset + 100 >= calendar.total} onClick={() => void loadCalendar(calendarDay, calendar.offset + 100)}>{studioText("Next positions")}</button>
          </section>}
          <input placeholder={studioText("Recorded position ID")} value={historyPosition} onChange={e => {
            setHistoryPosition(e.target.value); setHistoryResult(null);
          }} />
          <button onClick={() => apiPost("/api/results/replay", { run: ledgerPath, position_id: historyPosition })
            .then(setHistoryResult).catch(e => { setHistoryResult(null); setErrorMsg(e.message); })}>{studioText("Open historical evidence")}</button>
          {historyResult && historyResult.run === ledgerPath && historyResult.position_id === historyPosition && <div>
            <p>{historyResult.symbol} · {historyResult.timeframe} · {historyResult.as_of} · {historyResult.resolution}</p>
            {onOpenHistorical && <button onClick={() => onOpenHistorical({
              run: historyResult.run, position_id: historyResult.position_id,
            })}>{studioText("Open in chart workspace")}</button>}
            <svg viewBox="0 0 400 120" style={{ width: "100%" }}>{(() => {
              const bars = historyResult.candles || [];
              const lo = Math.min(...bars.map((b: any) => Number(b.low)));
              const hi = Math.max(...bars.map((b: any) => Number(b.high)));
              const y = (v: number) => 110 - 100 * (v - lo) / (hi - lo || 1);
              const w = 390 / Math.max(1, bars.length);
              return bars.map((b: any, i: number) => <g key={b.time} stroke={b.close >= b.open ? "#26a69a" : "#ef5350"}>
                <line x1={5+i*w} x2={5+i*w} y1={y(b.high)} y2={y(b.low)} />
                <line x1={5+i*w} x2={5+i*w} y1={y(b.open)} y2={y(b.close)} strokeWidth={Math.max(1,w*0.65)} />
              </g>);
            })()}</svg>
            <pre className="log-box">{JSON.stringify({ decision: historyResult.decision_id,
              features: historyResult.features, mask: historyResult.mask, action: historyResult.action,
              reason: historyResult.reason, ticks: historyResult.ticks }, null, 2)}</pre>
            <HistoricalReview key={JSON.stringify([historyResult.run, historyResult.position_id,
              historyResult.decision_id, historyResult.review?.revision])} evidence={historyResult} />
          </div>}
          {(["json", "csv", "html", "zip"] as const).map(f => <button key={f} onClick={() => downloadResult(f)}>{studioText("Export ")}{f}</button>)}
        </div>
      )}
      {section === "compare" && (
        <div className="card">
          <h3>{studioText("Paired seed results")}</h3>
          <input placeholder={studioText("Left run paths, comma-separated")} value={pairLeft} onChange={e => setPairLeft(e.target.value)} />
          <input placeholder={studioText("Right run paths, comma-separated")} value={pairRight} onChange={e => setPairRight(e.target.value)} />
          <button onClick={() => apiPost("/api/results/pairs", {
            left: pairLeft.split(",").map(s => s.trim()).filter(Boolean),
            right: pairRight.split(",").map(s => s.trim()).filter(Boolean),
          }).then(setPairResult).catch(e => { setPairResult(null); setErrorMsg(e.message); })}>{studioText("Compare paired seeds")}</button>
          {pairResult && <pre className="log-box">{JSON.stringify(pairResult, null, 2)}</pre>}
        </div>
      )}
      {section === "compare" && (
        <div className="card">
          <h3>{studioText("Compare Runs & Evidence Guards")}</h3>
          <div className="muted" style={{ marginBottom: 6 }}>{studioText("Enter two or more repository-relative run directories (comma-separated) to verify protocol compatibility:")}</div>
          <div style={{ display: "flex", gap: 6, marginBottom: 8 }}>
            <input
              style={{ flex: 1 }}
              placeholder={studioText("e.g. outputs/run_a, outputs/run_b")}
              value={comparePaths.join(", ")}
              onChange={(e) => setComparePaths(e.target.value.split(",").map((x) => x.trim()).filter(Boolean))}
            />
            <button className="btn btn-sm" onClick={runComparison}>{studioText("Compare Protocol")}</button>
          </div>
          {compareResult && (
            <div className={`banner ${compareResult.status === "comparable" ? "banner-ok" : "banner-bad"}`}>
              <b>{String(compareResult.status).toUpperCase()}</b>{studioText(" · Selection Allowed: ")}<b>{String(compareResult.selection_allowed)}</b>
              {(compareResult.differences || []).length > 0 && <div>{studioText("Differences: ")}{compareResult.differences.join(" | ")}</div>}
            </div>
          )}
        </div>
      )}

      {section === "risk" && risk && (
        <div className="card">
          <h3>{studioText("Configured Risk Limits & Runtime State")}</h3>
          <div className="banner banner-warn">{studioText("Studio live dispatch locked · Policy ")}<b>{risk.policy_mode}</b>{studioText(" · Runtime state ")}<b>{risk.runtime?.status ?? studioText("unknown")}</b>
          </div>
          <p className="muted">{studioText("Initial balance $")}{Number(risk.initial_balance_usd).toLocaleString(studioNumberLocale())}{studioText(" · Per-trade ceiling $")}{Number(risk.risk_per_trade_ceiling_usd).toLocaleString(studioNumberLocale())}{studioText(" · Sizing mode ")}{risk.limit_value_mode}{studioText(" · Maximum drawdown mode ")}{risk.max_drawdown_mode}
          </p>
          <table className="grid" style={{ marginBottom: 10 }}>
            <thead><tr><th>{studioText("Limit")}</th><th>{studioText("Tier")}</th><th>{studioText("Initial allowance")}</th><th>%</th><th>{studioText("Latch support")}</th></tr></thead>
            <tbody>
              {(risk.limits || []).map((l: any) => (
                <tr key={l.name}>
                  <td><b>{l.name}</b></td>
                  <td>{l.tier}</td>
                  <td>${Number(l.usd).toLocaleString(studioNumberLocale())}</td>
                  <td>{l.pct}%</td>
                  <td>{l.breach_latch_supported ? studioText("Supported") : studioText("Unknown")}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted">{studioText("Session ")}{risk.runtime?.session_id ?? studioText("unavailable")}{studioText(" · Daily breach latch ")}{risk.runtime?.daily_breach_latched == null ? studioText("unknown") : String(risk.runtime.daily_breach_latched)}{studioText(" · Maximum breach latch ")}{risk.runtime?.maximum_breach_latched == null ? studioText("unknown") : String(risk.runtime.maximum_breach_latched)}
          </p>
          <b>{studioText("Configured CFD policy profiles")}</b>
          <ul>
            {(risk.cfd_policy_profiles || []).map((p: any) => (
              <li key={p.policy_id}>{p.firm_id} · {p.policy_id} · {p.state}</li>
            ))}
          </ul>
          <b>{studioText("Training and live parity gaps")}</b>
          <ul>
            {(risk.parity_gaps || []).map((g: string) => <li key={g} className="muted">{g}</li>)}
          </ul>
        </div>
      )}

      {section === "operations" && ops && (
        <div className="kpi-strip">
          {[
            ["Scheduler (Slurm)", ops.scheduler?.status, ops.scheduler?.source, ops.scheduler?.observed_at_utc],
            ["Workers (Studio Jobs)", `${ops.workers?.status} (${ops.workers?.active_count})`, ops.workers?.source, ops.workers?.observed_at_utc],
            ["GPU Utilization", ops.gpu_utilization?.value_pct == null ? "UNKNOWN" : `${ops.gpu_utilization.value_pct}%`,
              ops.gpu_utilization?.source, ops.gpu_utilization?.age_seconds == null
                ? studioText("No fresh measurement") : studioText("Measured {0}s ago", [Math.round(ops.gpu_utilization.age_seconds)])],
            ["Training Progress", ops.training_progress?.status, ops.training_progress?.monitor_label, ops.training_progress?.observed_at_utc],
          ].map(([title, val, src, note]) => (
            <div key={String(title)} className="kpi-box">
              <div className="lbl">{studioText(String(title))}</div>
              <div className="val"><span className={`badge ${statusBadgeClass(String(val))}`}>{String(val).toUpperCase()}</span></div>
              <div className="muted" style={{ fontSize: 10.5, marginTop: 4 }}>{src}</div>
              <div className="muted" style={{ fontSize: 10 }}>{note}</div>
              {title === "GPU Utilization" && (
                <div className="muted">{studioText("Host device average, including other workloads.")}</div>
              )}
              {title === "Workers (Studio Jobs)" && ops.workers?.unverified_count > 0 && (
                <div className="muted">{studioText("Unverified worker records: {0}", [ops.workers.unverified_count])}</div>
              )}
              {title === "Training Progress" && ops.training_progress?.eta_seconds != null && (
                <div className="muted">{studioText("Seed ")}{ops.training_progress.seed} · {ops.training_progress.completed_seeds}/{ops.training_progress.total_seeds}{studioText(" completed")}{" · "}{studioText("Active training ETA ")}{Math.ceil(ops.training_progress.eta_seconds)}s
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
