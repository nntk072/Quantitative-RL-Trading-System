import { studioNumberLocale } from "./i18n";
import { setStudioLocale, studioText } from "./i18n";
import { readWorkspaceTab, workspaceTab, type WorkspaceTab } from "./workspace";
import React, { useEffect, useState } from "react";
import { apiGet, apiPost, setAuthToken } from "./api";
import { ComputeTab } from "./components/ComputeTab";
import { AssistantPanel, confirmLeaveDrafts } from "./components/AssistantPanel";
import { DataLabTab } from "./components/DataLabTab";
import { DiskBrowserPanel } from "./components/DiskBrowserPanel";
import { GovernanceHubTab } from "./components/GovernanceHubTab";
import { HistoricalChart, type HistoricalSelection } from "./components/HistoricalChart";
import { LiveOpsTab } from "./components/LiveOpsTab";
import { SettingsTab } from "./components/SettingsTab";
import { TaskCenter, TaskIcon } from "./components/TaskCenter";
import { TerminalTab } from "./components/TerminalTab";
import { TradingStatsTab } from "./components/TradingStatsTab";
import { TrainDraftPatch, TrainTab } from "./components/TrainTab";
import {
  loadPlatformSettings,
  PLATFORM_SETTINGS_STORAGE_KEY,
  PlatformSettings,
  savePlatformSettings,
} from "./settings/platformSettings";

type TabKey = WorkspaceTab;

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabKey>(readWorkspaceTab);
  useEffect(() => {
    try {
      sessionStorage.setItem("qrl_studio_tab_v2", tab);
      const url = new URL(location.href);
      url.searchParams.set("tab", tab);
      history.replaceState(null, "", url);
    } catch { /* unavailable history */ }
  }, [tab]);
  useEffect(() => {
    const restore = () => setTab(workspaceTab(new URLSearchParams(location.search).get("tab")));
    window.addEventListener("popstate", restore);
    return () => window.removeEventListener("popstate", restore);
  }, []);
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    try { return localStorage.getItem("qrl_studio_theme_v2") === "light" ? "light" : "dark"; } catch { return "dark"; }
  });
  const [taskCenter, setTaskCenter] = useState(false);
  const [assistantOpen, setAssistantOpen] = useState(false);
  const [copyRecovery, setCopyRecovery] = useState(false);
  useEffect(() => {
    try { localStorage.setItem("qrl_studio_theme_v2", theme); } catch { /* storage unavailable */ }
  }, [theme]);
  const [token, setToken] = useState("");
  const [hwText, setHwText] = useState("Detecting...");
  const [hwOk, setHwOk] = useState(false);
  const [features, setFeatures] = useState<any[]>([]);
  const [promoted, setPromoted] = useState<string[]>([]);
  const [plotFeature, setPlotFeature] = useState<any | null>(null);
  const [copilotCkpt, setCopilotCkpt] = useState<string | null>(null);
  const [trainDraftPatch, setTrainDraftPatch] = useState<TrainDraftPatch | null>(null);
  const [pendingCsv, setPendingCsv] = useState<{ filePath: string; symbol: string } | null>(null);
  const [inspectTrade, setInspectTrade] = useState<any | null>(null);
  const [historicalSelection, setHistoricalSelection] = useState<HistoricalSelection | null>(null);
  const openActiveTerminal = () => { setHistoricalSelection(null); setTab("terminal"); };
  const [symInfo, setSymInfo] = useState({ symbol: "US100.cash", timeframe: "M15", source: "demo" });
  const [toasts, setToasts] = useState<{ id: number; msg: string; level: string }[]>([]);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [paletteQuery, setPaletteQuery] = useState("");
  const [paletteIdx, setPaletteIdx] = useState(0);
  const [railExpanded, setRailExpanded] = useState(false);
  const [authGateOpen, setAuthGateOpen] = useState(false);
  useEffect(() => {
    apiGet<{ copy_recovery_required: boolean }>("/api/studio/recovery")
      .then(data => setCopyRecovery(data.copy_recovery_required)).catch(() => {});
  }, [authGateOpen]);
  const [authTokenInput, setAuthTokenInput] = useState("");
  const [authError, setAuthError] = useState("");
  const [pendingStrategyResult, setPendingStrategyResult] = useState<any | null>(null);
  const [platformSettings, setPlatformSettings] = useState<PlatformSettings>(() => loadPlatformSettings());
  useEffect(() => {
    const syncSettings = (event: StorageEvent) => {
      if (event.storageArea === localStorage &&
          (event.key === PLATFORM_SETTINGS_STORAGE_KEY || event.key === null)) {
        setPlatformSettings(loadPlatformSettings());
      }
    };
    window.addEventListener("storage", syncSettings);
    return () => window.removeEventListener("storage", syncSettings);
  }, []);
  setStudioLocale(platformSettings.language);
  useEffect(() => { document.documentElement.lang = platformSettings.language; }, [platformSettings.language]);
  const [accountsState, setAccountsState] = useState<{ active_account_id: string; accounts: any[] }>({
    active_account_id: "acc_100k",
    accounts: [],
  });
  const [accountSwitchNonce, setAccountSwitchNonce] = useState(0);
  const [copyMirror, setCopyMirror] = useState(false);
  const [copyFollowers, setCopyFollowers] = useState(0);

  const refreshCopyStatus = async () => {
    try {
      const data = await apiGet<any>("/api/copy-trader/status");
      setCopyMirror(Boolean(data?.auto_mirror_enabled));
      const accts: any[] = data?.accounts || [];
      setCopyFollowers(accts.filter((a) => a.role === "follower" && a.enabled && !a.locked).length);
    } catch {
      // ignore initial fetch error
    }
  };

  const toggleCopyMirror = async () => {
    try {
      const next = !copyMirror;
      const data = await apiPost<any>("/api/copy-trader/settings", { auto_mirror_enabled: next });
      setCopyMirror(Boolean(data?.auto_mirror_enabled));
      const accts: any[] = data?.accounts || [];
      setCopyFollowers(accts.filter((a) => a.role === "follower" && a.enabled && !a.locked).length);
      toast(studioText("Copy Trade {0}", [(next ? studioText("ON — mirroring orders to followers") : studioText("OFF"))]), next ? "ok" : "info");
    } catch (err: any) {
      toast(err.message, "warn");
    }
  };

  const updatePlatformSettings = (next: PlatformSettings) => {
    setPlatformSettings(next);
    savePlatformSettings(next);
  };

  const refreshAccounts = async () => {
    try {
      const data = await apiGet<any>("/api/accounts");
      if (data?.accounts) {
        setAccountsState({
          active_account_id: String(data.active_account_id || "acc_100k"),
          accounts: data.accounts,
        });
      }
    } catch {
      // ignore initial fetch error
    }
  };

  const handleSwitchAccount = async (accountId: string) => {
    if (!confirmLeaveDrafts()) return;
    try {
      const res = await apiPost("/api/accounts/switch", { account_id: accountId });
      if (res?.accounts) setAccountsState(res.accounts);
      setAccountSwitchNonce((n) => n + 1);
      setHistoricalSelection(null);
      toast(studioText("Switched to {0}", [res?.snapshot?.account?.account_name || accountId]), "ok");
    } catch (err: any) {
      toast(err.message, "warn");
    }
  };

  const toast = (msg: string, level = "info") => {
    const id = Date.now() + Math.random();
    setToasts((prev) => [...prev.slice(-2), { id, msg, level }]);
    setTimeout(() => setToasts((prev) => prev.filter((t) => t.id !== id)), 3500);
  };

  useEffect(() => {
    document.body.classList.toggle("light-theme", theme === "light");
  }, [theme]);

  useEffect(() => {
    document.body.classList.toggle("compact-mode", Boolean(platformSettings.compactMode));
  }, [platformSettings.compactMode]);

  useEffect(() => {
    apiGet("/api/auth/status")
      .then((a) => {
        if (a?.auth_required && !a?.authenticated) {
          setAuthGateOpen(true);
        }
      })
      .catch(() => {});
    apiGet("/api/compute/resources")
      .then((d) => {
        const gpu = d.gpu?.cuda_available ? d.gpu.device_name : "CPU Only";
        setHwOk(Boolean(d.gpu?.cuda_available));
        setHwText(`${d.cpu_count} CPU · ${d.ram_available_gb}/${d.ram_total_gb} GB · ${gpu}`);
      })
      .catch(() => {
      setHwOk(false);
      setHwText("Resources unavailable");
    });
    apiGet("/api/research/features")
      .then((d) => {
        setFeatures(d.features || []);
        setPromoted(d.promoted_features || []);
      })
      .catch(() => {});
    refreshAccounts();
    refreshCopyStatus();
  }, []);

  const tabs: [TabKey, string][] = [
    ["terminal", "Trade"],
    ["stats", "Stats"],
    ["overview", "Audit"],
    ["train", "Train"],
    ["compute", "Compute"],
    ["data", "Data"],
    ["files", "Files"],
    ["ops", "Live Ops"],
    ["settings", "Settings"],
  ];

  const tabTitles: Record<TabKey, string> = {
    terminal: "Trading Terminal",
    stats: "Trading Statistics",
    overview: "Overview & Audit",
    builder: "Strategy Builder",
    train: "Train & Fine-Tune",
    compute: "Compute Resources",
    data: "Data & Feature Lab",
    files: "Files & Disk",
    ops: "Live Operations",
    settings: "Platform & Risk Settings",
  };

  const railIcon = (key: TabKey) => {
    const props = { width: 17, height: 17, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.8, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
    switch (key) {
      case "terminal":
        return <svg {...props}><path d="M5 17V9M9 17V5M15 17v-6M19 17V8" /><path d="M3 20h18" /></svg>;
      case "stats":
        return <svg {...props}><path d="M4 19h16M7 15v-4M12 15V7M17 15v-6" /></svg>;
      case "overview":
        return <svg {...props}><path d="M12 3l7 4v5c0 5-3.5 7.5-7 9-3.5-1.5-7-4-7-9V7l7-4z" /><path d="M9 12l2 2 4-4" /></svg>;
      case "builder":
        return <svg {...props}><rect x="4" y="4" width="6" height="6" rx="1" /><rect x="14" y="14" width="6" height="6" rx="1" /><path d="M10 7h4v7" /></svg>;
      case "train":
        return <svg {...props}><circle cx="12" cy="12" r="3" /><path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M18.4 5.6l-2.1 2.1M7.7 16.3l-2.1 2.1" /></svg>;
      case "compute":
        return <svg {...props}><rect x="5" y="5" width="14" height="14" rx="2" /><rect x="9" y="9" width="6" height="6" /></svg>;
      case "data":
        return <svg {...props}><ellipse cx="12" cy="6" rx="7" ry="3" /><path d="M5 6v6c0 1.7 3.1 3 7 3s7-1.3 7-3V6" /><path d="M5 12v6c0 1.7 3.1 3 7 3s7-1.3 7-3v-6" /></svg>;
      case "files":
        return <svg {...props}><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7z" /></svg>;
      case "ops":
        return <svg {...props}><path d="M3 12h4l2-5 4 10 2-5h6" /></svg>;
      case "settings":
        return (
          <svg {...props}>
            <circle cx="12" cy="12" r="3" />
            <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.604.852.997 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
          </svg>
        );
    }
  };

  const commands: { id: string; label: string; hint: string; action: () => void }[] = [
    ...tabs.map(([key]) => ({
      id: `tab:${key}`,
      label: studioText("Go to {0}", [studioText(tabTitles[key])]),
      hint: studioText("Page"),
      action: () => key === "terminal" ? openActiveTerminal() : setTab(key),
    })),
    {
      id: "action:theme",
      label: studioText("Switch to {0} Theme", [studioText(theme === "dark" ? "Light" : "Dark")]),
      hint: studioText("Theme"),
      action: () => setTheme((prev) => (prev === "dark" ? "light" : "dark")),
    },
  ];

  const filteredCommands = commands.filter((cmd) => {
    const q = paletteQuery.trim().toLowerCase();
    if (!q) return true;
    return cmd.label.toLowerCase().includes(q) || cmd.hint.toLowerCase().includes(q);
  });

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
        setPaletteQuery("");
        setPaletteIdx(0);
      } else if (e.key === "Escape") {
        setPaletteOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    setPaletteIdx(0);
  }, [paletteQuery]);

  return (
    <>
      {assistantOpen && <AssistantPanel key={accountsState.active_account_id}
        account={accountsState.active_account_id} workspace={studioText(tabTitles[tab])} onClose={() => setAssistantOpen(false)} />}
      {taskCenter && <TaskCenter onClose={() => setTaskCenter(false)}
        onOpenTraining={() => { setTaskCenter(false); setTab("train"); }} />}
      {copyRecovery && <div className="studio-recovery-notice" role="status">
        {studioText("Paper controls are locked until the copy ledger is recovered. Local charts remain available for inspection.")}
      </div>}
      <header className="topbar" style={{ position: "relative" }}>
        <div className="brand">
          <span className="brand-dot" />
          <span>{studioText("QRL Studio")}</span>
          <span className="muted" style={{ marginLeft: 6, fontSize: 11, fontWeight: 500 }}>
            {studioText(tabTitles[tab])}
          </span>
        </div>
        <div className="demo-pill-center" style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <select
            id="header-account-switcher"
            value={accountsState.active_account_id}
            onChange={(e) => handleSwitchAccount(e.target.value)}
            title={studioText("Switch active demo/combine account")}
            style={{
              background: "var(--surface)",
              color: "var(--text)",
              border: "none",
              borderRadius: 4,
              padding: "2px 6px",
              fontSize: 11,
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            {accountsState.accounts.length > 0 ? (
              accountsState.accounts.map((a) => (
                <option key={a.account_id} value={a.account_id}>
                  {a.account_name} · {platformSettings.privacyMode ? "••••" : `$${Number(a.balance).toLocaleString(studioNumberLocale())}`}
                </option>
              ))
            ) : (
              <option value="acc_100k">{studioText("DEMO $100K")}</option>
            )}
          </select>
        </div>
        <div className="topbar-actions" style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <button
            id="btn-copy-trade-toggle"
            className={`btn btn-sm ${copyMirror ? "btn-ok" : "btn-sec"}`}
            title={studioText("Toggle automatic Copy Trade mirroring from leader account to enabled followers")}
            onClick={toggleCopyMirror}
          >
            {copyMirror ? studioText("Copy: ON ({0})", [copyFollowers]) : studioText("Copy: OFF")}
          </button>
          <button
            id="btn-privacy-toggle"
            className={`btn btn-sm ${platformSettings.privacyMode ? "btn-ok" : "btn-sec"}`}
            title={studioText("Toggle Privacy Mode (mask balances & PnL as ••••)")}
            onClick={() =>
              updatePlatformSettings({
                ...platformSettings,
                privacyMode: !platformSettings.privacyMode,
              })
            }
          >
            {platformSettings.privacyMode ? studioText("Hidden ••••") : studioText("Privacy")}
          </button>
          <button className="btn btn-sec btn-sm" aria-expanded={assistantOpen} disabled={!accountsState.accounts.length}
            onClick={() => { if (!assistantOpen || confirmLeaveDrafts()) setAssistantOpen(v => !v); }}>{studioText("Workspace tools")}</button>
          <button className="btn btn-sec btn-sm task-center-trigger" aria-haspopup="dialog"
            aria-expanded={taskCenter} onClick={() => setTaskCenter(v => !v)}>
            <TaskIcon name="tasks" />{studioText("Task center")}</button>
          <button
            id="btn-quick-jump"
            className="btn btn-sec btn-sm"
            title={studioText("Quick Jump Command Palette (Ctrl+K)")}
            onClick={() => {
              setPaletteOpen(true);
              setPaletteQuery("");
              setPaletteIdx(0);
            }}
          >{studioText("Ctrl+K")}</button>
          <button
            className="btn btn-sec btn-sm"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
          >
            {theme === "dark" ? studioText("Light") : studioText("Dark")}
          </button>
          <button
            id="btn-hw-telemetry"
            className="btn btn-sec btn-sm"
            title={studioText("Live server hardware telemetry — click to open Compute Resources")}
            onClick={() => setTab("compute")}
            style={{ fontVariantNumeric: "tabular-nums", whiteSpace: "nowrap" }}
          >
            <span className={hwOk ? "dot-ok" : "dot-warn"} style={{ marginRight: 5 }} />
            {studioText(hwText)}
          </button>
        </div>
      </header>

      <div className="app-body-grid">
        <aside id="topstepx-left-rail" className={`left-rail ${railExpanded ? "expanded" : ""}`} aria-label={studioText("Workspace Navigation")}>
          <button
            id="btn-toggle-left-rail"
            className="rail-btn rail-toggle"
            title={railExpanded ? studioText("Collapse sidebar") : studioText("Expand sidebar")}
            onClick={() => setRailExpanded((v) => !v)}
          >
            <span className="rail-ico">{railExpanded ? "«" : "»"}</span>
            {railExpanded && <span className="rail-lbl">{studioText("Collapse")}</span>}
          </button>
          {tabs.map(([key, label]) => (
            <button
              key={key}
              id={`rail-tab-${key}`}
              className={`rail-btn ${tab === key ? "active" : ""}`}
              title={studioText(tabTitles[key])}
              aria-label={studioText(tabTitles[key])}
              aria-current={tab === key ? "page" : undefined}
              onClick={() => key === "terminal" ? openActiveTerminal() : setTab(key)}
            >
              <span className="rail-ico">{railIcon(key)}</span>
              <span className="rail-lbl">{studioText(label)}</span>
            </button>
          ))}
        </aside>

        <main className={`shell ${tab === "terminal" ? "shell-terminal" : ""}`}>
          {tab === "terminal" && historicalSelection && (
            <HistoricalChart selection={historicalSelection} theme={theme} language={platformSettings.language} onClose={() => setHistoricalSelection(null)} />
          )}
          <div style={{ display: tab === "terminal" && !historicalSelection ? "block" : "none" }}>
            <TerminalTab
              theme={theme}
              recoveryWorkspace={copyRecovery}
              visible={tab === "terminal" && !historicalSelection}
              features={features}
              pendingPlotFeature={plotFeature}
              onClearPlotFeature={() => setPlotFeature(null)}
              copilotCheckpoint={copilotCkpt}
              onClearCopilotCheckpoint={() => setCopilotCkpt(null)}
              pendingLocalCsv={pendingCsv}
              onClearPendingLocalCsv={() => setPendingCsv(null)}
              inspectTrade={inspectTrade}
              onClearInspectTrade={() => setInspectTrade(null)}
              onOpenStats={() => setTab("stats")}
              privacyMode={platformSettings.privacyMode}
              platformSettings={platformSettings}
              accountSwitchNonce={accountSwitchNonce}
              pendingStrategyResult={pendingStrategyResult}
              onClearPendingStrategyResult={() => setPendingStrategyResult(null)}
              onAccountMutated={refreshAccounts}
              onCopyStatusChanged={refreshCopyStatus}
              onOpenSettings={() => setTab("settings")}
              onSwitchAccount={handleSwitchAccount}
              onSymbolChange={(symbol, timeframe, source) => setSymInfo({ symbol, timeframe, source })}
              onToast={toast}
            />
          </div>
          {tab === "stats" && (
            <TradingStatsTab
              accountSwitchNonce={accountSwitchNonce}
              privacyMode={platformSettings.privacyMode}
              onInspectTrade={(trade) => {
                setInspectTrade(trade);
                openActiveTerminal();
              }}
              onToast={toast}
            />
          )}
          {tab === "overview" && <GovernanceHubTab onToast={toast} onOpenHistorical={selection => {
            setHistoricalSelection(selection);
            setTab("terminal");
          }} />}
        <div style={{ display: tab === "train" ? "block" : "none" }}>
          <TrainTab
            key={accountsState.active_account_id}
            workspaceAccount={accountsState.active_account_id}
            visible={tab === "train"}
            promotedFeatures={promoted}
            draftPatch={trainDraftPatch}
            onClearDraftPatch={() => setTrainDraftPatch(null)}
            onLoadCheckpointToCopilot={(path) => {
              setCopilotCkpt(path);
              openActiveTerminal();
            }}
            onToast={toast}
          />
        </div>
        {tab === "compute" && (
          <ComputeTab
            onApplyToTrain={(hwPatch) => {
              setTrainDraftPatch({ ...hwPatch, nonce: Date.now() });
              setTab("train");
            }}
            onToast={toast}
          />
        )}
        {tab === "data" && (
          <DataLabTab
            symbol={symInfo.symbol}
            timeframe={symInfo.timeframe}
            source={symInfo.source}
            onFeaturesChanged={(f, p) => {
              setFeatures(f);
              setPromoted(p);
            }}
            onPlotFeature={(audit) => {
              setPlotFeature(audit);
              openActiveTerminal();
            }}
            onSendPromotedToTrain={(names) => {
              setTrainDraftPatch({ promoted_features: names, nonce: Date.now() });
              setTab("train");
            }}
            onToast={toast}
          />
        )}
        {tab === "files" && (
          <div style={{ height: "calc(100vh - 64px)" }}>
            <DiskBrowserPanel
              onLoadCsvToChart={(filePath, symbol) => {
                setPendingCsv({ filePath, symbol });
                openActiveTerminal();
              }}
              onAttachCheckpoint={(path) => {
                setCopilotCkpt(path);
                openActiveTerminal();
              }}
              onToast={toast}
            />
          </div>
        )}
        {tab === "ops" && <LiveOpsTab />}
        {tab === "settings" && (
          <SettingsTab
            settings={platformSettings}
            onUpdateSettings={updatePlatformSettings}
            theme={theme}
            onToggleTheme={() => setTheme(theme === "dark" ? "light" : "dark")}
            accountsState={accountsState}
            onSwitchAccount={handleSwitchAccount}
            onRefreshAccounts={refreshAccounts}
            copyMirror={copyMirror}
            copyFollowers={copyFollowers}
            onToggleCopyMirror={toggleCopyMirror}
            token={token}
            onChangeToken={setToken}
            onToast={toast}
          />
        )}
      </main>
      </div>

      <div className="toast-box">
        {toasts.map((t) => (
          <div
            key={t.id}
            className="toast-item"
            style={{ borderColor: t.level === "warn" ? "#f59e0b" : t.level === "ok" ? "#26a69a" : "#2962ff" }}
          >
            {studioText(t.msg)}
          </div>
        ))}
      </div>

      {paletteOpen && (
        <div
          id="cmd-palette-backdrop"
          className="tv-modal-backdrop"
          onClick={() => setPaletteOpen(false)}
        >
          <div
            id="cmd-palette-modal"
            className="tv-modal cmd-palette-modal"
            role="dialog"
            aria-label={studioText("Quick Jump Command Palette")}
            onClick={(e) => e.stopPropagation()}
          >
            <input
              id="cmd-palette-input"
              autoFocus
              className="cmd-palette-input"
              placeholder={studioText("Jump to tab or action... (Esc to close)")}
              value={paletteQuery}
              onChange={(e) => setPaletteQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "ArrowDown") {
                  e.preventDefault();
                  setPaletteIdx((i) => (filteredCommands.length ? (i + 1) % filteredCommands.length : 0));
                } else if (e.key === "ArrowUp") {
                  e.preventDefault();
                  setPaletteIdx((i) =>
                    filteredCommands.length ? (i - 1 + filteredCommands.length) % filteredCommands.length : 0
                  );
                } else if (e.key === "Enter") {
                  e.preventDefault();
                  const chosen = filteredCommands[paletteIdx];
                  if (chosen) {
                    chosen.action();
                    setPaletteOpen(false);
                  }
                } else if (e.key === "Escape") {
                  e.preventDefault();
                  setPaletteOpen(false);
                }
              }}
            />
            <div className="cmd-palette-list">
              {filteredCommands.length === 0 ? (
                <div className="muted" style={{ padding: "10px 12px", fontSize: 12 }}>{studioText("No matching commands.")}</div>
              ) : (
                filteredCommands.map((cmd, idx) => (
                  <button
                    key={cmd.id}
                    type="button"
                    className={`cmd-palette-item ${idx === paletteIdx ? "active" : ""}`}
                    onMouseEnter={() => setPaletteIdx(idx)}
                    onClick={() => {
                      cmd.action();
                      setPaletteOpen(false);
                    }}
                  >
                    <span>{cmd.label}</span>
                    <span className="ctx-k">{cmd.hint}</span>
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      {authGateOpen && (
        <div id="auth-gate-backdrop" className="tv-modal-backdrop">
          <div className="tv-modal" role="dialog" aria-label={studioText("QRL Studio Authentication")} style={{ maxWidth: 380 }}>
            <h3 style={{ marginTop: 0 }}>{studioText("QRL Studio API Token Required")}</h3>
            <p className="muted" style={{ fontSize: 12 }}>{studioText("This Studio instance is protected by ")}<code>QRL_STUDIO_API_TOKEN</code>{studioText(". Enter your token to unlock access.")}</p>
            <input
              type="password"
              value={authTokenInput}
              onChange={(e) => setAuthTokenInput(e.target.value)}
              placeholder={studioText("Paste API token...")}
              style={{ width: "100%", padding: "7px 10px", marginBottom: 8 }}
            />
            {authError && <div className="neg" style={{ fontSize: 11.5, marginBottom: 8 }}>{studioText(authError)}</div>}
            <button
              className="btn btn-ok"
              style={{ width: "100%" }}
              onClick={async () => {
                setAuthError("");
                setAuthToken(authTokenInput.trim());
                setToken(authTokenInput.trim());
                try {
                  const res = await apiGet("/api/auth/status");
                  if (res?.authenticated) {
                    setAuthGateOpen(false);
                    toast(studioText("Authenticated successfully."), "ok");
                  } else {
                    setAuthError("Invalid API token.");
                  }
                } catch {
                  setAuthError("Unable to verify token.");
                }
              }}
            >{studioText("Unlock Studio")}</button>
          </div>
        </div>
      )}
    </>
  );
};
