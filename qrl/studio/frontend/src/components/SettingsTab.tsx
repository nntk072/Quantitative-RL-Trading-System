import { studioNumberLocale } from "../i18n";
import { studioText } from "../i18n";
import React, { useEffect, useState } from "react";
import { apiGet, apiPost, setAuthToken } from "../api";
import {
  DEFAULT_PLATFORM_SETTINGS,
  migratePlatformSettings,
  maskMoney,
  PlatformHotkeys,
  PlatformSettings,
  playStudioSound,
} from "../settings/platformSettings";

type Section = "risk" | "orders" | "hotkeys" | "sounds" | "privacy" | "accounts" | "admin";

interface Props {
  settings: PlatformSettings;
  onUpdateSettings: (next: PlatformSettings) => void;
  theme: "dark" | "light";
  onToggleTheme: () => void;
  accountsState: { active_account_id: string; accounts: any[] };
  onSwitchAccount: (accountId: string) => Promise<void>;
  onRefreshAccounts: () => Promise<void>;
  copyMirror?: boolean;
  copyFollowers?: number;
  onToggleCopyMirror?: () => Promise<void>;
  token: string;
  onChangeToken: (tok: string) => void;
  onToast: (msg: string, level?: string) => void;
}

const HOTKEY_LABELS: { key: keyof PlatformHotkeys; label: string }[] = [
  { key: "buyMarket", label: "Buy Market" },
  { key: "sellMarket", label: "Sell Market" },
  { key: "joinBid", label: "Join Bid (Limit)" },
  { key: "joinAsk", label: "Join Ask (Limit)" },
  { key: "flattenAll", label: "Flatten All" },
  { key: "cancelAll", label: "Cancel All Pending" },
  { key: "reverse", label: "Reverse Position" },
  { key: "moveToBe", label: "Move Stop to Breakeven" },
];

export const SettingsTab: React.FC<Props> = ({
  settings,
  onUpdateSettings,
  theme,
  onToggleTheme,
  accountsState,
  onSwitchAccount,
  onRefreshAccounts,
  copyMirror = false,
  copyFollowers = 0,
  onToggleCopyMirror,
  token,
  onChangeToken,
  onToast,
}) => {
  const [section, setSection] = useState<Section>("risk");
  const [riskSnap, setRiskSnap] = useState<any>(null);
  const [dll, setDll] = useState(2000);
  const [pdpt, setPdpt] = useState(6000);
  const [dllAction, setDllAction] = useState("liquidate_block");
  const [lockOnTarget, setLockOnTarget] = useState(false);
  const [maxPos, setMaxPos] = useState(0);
  const [blockedSyms, setBlockedSyms] = useState("");
  const [allowedHours, setAllowedHours] = useState("");

  // Hotkey recording
  const [recordingKey, setRecordingKey] = useState<keyof PlatformHotkeys | null>(null);

  // Create Account form
  const [newAccName, setNewAccName] = useState("My $50K Combine");
  const [newAccPreset, setNewAccPreset] = useState("50k_combine");
  const [newAccEq, setNewAccEq] = useState(50000);

  // Edit Account form
  const [editingAccId, setEditingAccId] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [editPreset, setEditPreset] = useState("50k_combine");
  const [editEq, setEditEq] = useState(50000);
  const [editDll, setEditDll] = useState(1000);
  const [editMll, setEditMll] = useState(2000);
  const [editTarget, setEditTarget] = useState(3000);
  const [editReset, setEditReset] = useState(false);

  const openEditAccount = (a: any) => {
    setEditingAccId(a.account_id);
    setEditName(a.account_name || "");
    setEditPreset(a.account_preset || "custom");
    setEditEq(Number(a.initial_equity ?? a.balance ?? 50000));
    setEditDll(Number(a.daily_loss_limit_usd ?? 1000));
    setEditMll(Number(a.trailing_max_dd_usd ?? 2000));
    setEditTarget(Number(a.profit_target_usd ?? 3000));
    setEditReset(false);
  };

  const saveEditAccount = async () => {
    if (!editingAccId) return;
    try {
      await apiPost("/api/accounts/update", {
        account_id: editingAccId,
        account_name: editName,
        account_preset: editPreset,
        initial_equity: editEq,
        daily_loss_limit_usd: editDll,
        trailing_max_dd_usd: editMll,
        profit_target_usd: editTarget,
        reset_session: editReset,
      });
      await onRefreshAccounts();
      if (editingAccId === accountsState.active_account_id) {
        await onSwitchAccount(editingAccId);
      }
      setEditingAccId(null);
      onToast(studioText("Updated account \"{0}\"", [editName]), "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const loadRisk = async () => {
    try {
      const snap = await apiGet("/api/trade/account");
      const acc = snap?.account || {};
      setRiskSnap(acc);
      setDll(acc.daily_loss_limit_usd ?? 2000);
      setPdpt(acc.profit_target_usd ?? 6000);
      setDllAction(acc.dll_action || "liquidate_block");
      setLockOnTarget(Boolean(acc.lock_on_profit_target));
      setMaxPos(acc.max_position_size ?? 0);
      setBlockedSyms((acc.blocked_symbols || []).join(", "));
      setAllowedHours(acc.allowed_hours_utc || "");
    } catch {
      // ignore initial error
    }
  };

  useEffect(() => {
    loadRisk();
  }, [accountsState.active_account_id]);

  const saveRiskRules = async (timedMinutes?: number) => {
    try {
      const blocked = blockedSyms
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const snap = await apiPost("/api/trade/account/risk-rules", {
        daily_loss_limit_usd: dll,
        profit_target_usd: pdpt,
        dll_action: dllAction,
        lock_on_profit_target: lockOnTarget,
        max_position_size: maxPos,
        blocked_symbols: blocked,
        allowed_hours_utc: allowedHours,
        timed_lockout_minutes: timedMinutes ?? 0,
      });
      setRiskSnap(snap.account);
      await onRefreshAccounts();
      onToast(
        timedMinutes
          ? studioText("Account hard-locked for {0} minutes.", [timedMinutes])
          : studioText("Risk rules saved to active account."),
        timedMinutes ? "warn" : "ok"
      );
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const unlockAccount = async () => {
    try {
      const snap = await apiPost("/api/trade/account/lockout", { locked: false });
      setRiskSnap(snap.account);
      await onRefreshAccounts();
      onToast(studioText("Account unlocked."), "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const createAccount = async () => {
    try {
      const res = await apiPost("/api/accounts", {
        account_name: newAccName,
        account_preset: newAccPreset,
        initial_equity: newAccEq,
      });
      await onRefreshAccounts();
      onToast(studioText("Created account \"{0}\"", [res.account.account_name]), "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const deleteAccount = async (accountId: string) => {
    try {
      await apiPost("/api/accounts/delete", { account_id: accountId });
      await onRefreshAccounts();
      onToast(studioText("Deleted demo account."), "info");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const resetActiveAccount = async (accountId: string) => {
    try {
      if (accountId !== accountsState.active_account_id) {
        await onSwitchAccount(accountId);
      }
      await apiPost("/api/trade/reset", {});
      await onRefreshAccounts();
      await loadRisk();
      onToast(studioText("Account balance & breach latch reset."), "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const exportSettings = () => {
    const blob = new Blob([JSON.stringify({ schema: "qrl-studio-settings-v1", settings }, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "qrl_studio_settings.json";
    a.click();
  };

  const importSettings = (ev: React.ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    file.text().then((txt) => {
      try {
        const parsed = migratePlatformSettings(JSON.parse(txt));
        if (!window.confirm(studioText("Replace browser preferences with these settings?"))) return;
        onUpdateSettings(parsed);
        onToast(studioText("Imported settings JSON."), "ok");
      } catch {
        onToast(studioText("Invalid settings JSON file."), "warn");
      }
    });
  };

  const onRecordKey = (ev: React.KeyboardEvent, key: keyof PlatformHotkeys) => {
    ev.preventDefault();
    ev.stopPropagation();
    const parts: string[] = [];
    if (ev.ctrlKey) parts.push("Ctrl");
    if (ev.altKey) parts.push("Alt");
    if (ev.shiftKey) parts.push("Shift");
    const main = ev.key.length === 1 ? ev.key.toUpperCase() : ev.key;
    if (!["Control", "Alt", "Shift", "Meta"].includes(main)) {
      parts.push(main);
      onUpdateSettings({
        ...settings,
        hotkeys: { ...settings.hotkeys, [key]: parts.join("+") },
      });
      setRecordingKey(null);
      onToast(studioText("Bound {0} → {1}", [key, parts.join("+")]), "ok");
    }
  };

  const sections: [Section, string][] = [
    ["risk", "Risk Settings"],
    ["orders", "Orders & ATM Defaults"],
    ["hotkeys", "Hotkeys"],
    ["sounds", "Sounds & Alerts"],
    ["privacy", "Privacy & Display"],
    ["accounts", "Accounts & Copy Trade"],
    ["admin", "Admin (Operators)"],
  ];

  return (
    <div id="settings-tab" style={{ display: "grid", gridTemplateColumns: "220px 1fr", gap: 12 }}>
      <div className="card" style={{ padding: 8, alignSelf: "start" }}>
        <div className="muted" style={{ fontSize: 10.5, fontWeight: 700, padding: "4px 8px 8px" }}>{studioText("QRL STUDIO SETTINGS")}</div>
        {sections.map(([key, label]) => (
          <button
            key={key}
            id={`settings-nav-${key}`}
            className={`btn btn-sm ${section === key ? "" : "btn-sec"}`}
            style={{ width: "100%", justifyContent: "flex-start", textAlign: "left", marginBottom: 4 }}
            onClick={() => setSection(key)}
          >
            {studioText(label)}
          </button>
        ))}
      </div>

      <div>
        {section === "risk" && (
          <div className="card">
            <h3>
              <span>{studioText("Personal Risk Settings — ")}{riskSnap?.account_name || studioText("Active Account")}</span>
              <span className={`badge ${riskSnap?.lockout_active ? "b-bad" : "b-ok"}`}>
                {riskSnap?.lockout_active ? studioText("LOCKED ({0})", [riskSnap.lockout_reason || "risk"]) : studioText("ACTIVE")}
              </span>
            </h3>
            <div className="form-grid">
              <div className="field">
                <label>{studioText("Personal Daily Loss Limit ($)")}</label>
                <input type="number" value={dll} onChange={(e) => setDll(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("Personal Profit Target ($)")}</label>
                <input type="number" value={pdpt} onChange={(e) => setPdpt(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("DLL Action")}</label>
                <select value={dllAction} onChange={(e) => setDllAction(e.target.value)}>
                  <option value="liquidate_block">{studioText("Liquidate & Block")}</option>
                  <option value="liquidate_only">{studioText("Liquidate Only")}</option>
                  <option value="warn">{studioText("Warn Only")}</option>
                </select>
              </div>
              <div className="field">
                <label>{studioText("Max Position Size (0 = unlimited)")}</label>
                <input type="number" min={0} value={maxPos} onChange={(e) => setMaxPos(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("Blocked Symbols (comma-sep)")}</label>
                <input value={blockedSyms} onChange={(e) => setBlockedSyms(e.target.value)} placeholder={studioText("e.g. NQ, ES")} />
              </div>
              <div className="field">
                <label>{studioText("Allowed Hours UTC")}</label>
                <input value={allowedHours} onChange={(e) => setAllowedHours(e.target.value)} placeholder={studioText("13:00-21:00")} />
              </div>
              <div className="field" style={{ gridColumn: "1 / -1" }}>
                <label style={{ display: "inline-flex", gap: 6, alignItems: "center", margin: 0 }}>
                  <input type="checkbox" checked={lockOnTarget} onChange={(e) => setLockOnTarget(e.target.checked)} />{studioText("Auto-lock account when Personal Profit Target is hit")}</label>
              </div>
            </div>
            <div style={{ display: "flex", gap: 8, marginTop: 12, flexWrap: "wrap" }}>
              <button className="btn btn-ok btn-sm" onClick={() => saveRiskRules()}>{studioText("Save Risk Rules")}</button>
              <button className="btn btn-bad btn-sm" onClick={() => saveRiskRules(15)}>{studioText("Lock 15 min")}</button>
              <button className="btn btn-bad btn-sm" onClick={() => saveRiskRules(60)}>{studioText("Lock 1 hour")}</button>
              <button className="btn btn-bad btn-sm" onClick={() => saveRiskRules(480)}>{studioText("Lock End of Day")}</button>
              {riskSnap?.lockout_active && (
                <button className="btn btn-sec btn-sm" onClick={unlockAccount}>{studioText("Attempt Unlock")}</button>
              )}
            </div>
            {riskSnap?.timed_lockout_until_utc && (
              <div className="banner banner-warn" style={{ marginTop: 8, fontSize: 11.5 }}>{studioText("Timed hard lockout active until UTC: ")}<b>{riskSnap.timed_lockout_until_utc}</b>
              </div>
            )}
          </div>
        )}

        {section === "orders" && (
          <div className="card">
            <h3><span>{studioText("Order & ATM Defaults")}</span></h3>
            <div className="form-grid" style={{ marginBottom: 10 }}>
              <div className="field">
                <label>{studioText("Default Stop Loss (ticks)")}</label>
                <input
                  type="number"
                  value={settings.defaultSlTicks}
                  onChange={(e) => onUpdateSettings({ ...settings, defaultSlTicks: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>{studioText("Default Take Profit (ticks)")}</label>
                <input
                  type="number"
                  value={settings.defaultTpTicks}
                  onChange={(e) => onUpdateSettings({ ...settings, defaultTpTicks: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>{studioText("Auto-Breakeven Trigger (ticks, 0=off)")}</label>
                <input
                  type="number"
                  value={settings.defaultBeTicks}
                  onChange={(e) => onUpdateSettings({ ...settings, defaultBeTicks: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>{studioText("Trailing Stop (ticks, 0=off)")}</label>
                <input
                  type="number"
                  value={settings.defaultTrailTicks}
                  onChange={(e) => onUpdateSettings({ ...settings, defaultTrailTicks: Number(e.target.value) })}
                />
              </div>
            </div>
            <div style={{ display: "grid", gap: 6, fontSize: 12 }}>
              <label><input type="checkbox" checked={settings.oneClickTrading} onChange={(e) => onUpdateSettings({ ...settings, oneClickTrading: e.target.checked })} />{studioText(" One-Click Instant Trading")}</label>
              <label><input type="checkbox" checked={settings.confirmMarket} onChange={(e) => onUpdateSettings({ ...settings, confirmMarket: e.target.checked })} />{studioText(" Confirm Market Orders")}</label>
              <label><input type="checkbox" checked={settings.confirmFlatten} onChange={(e) => onUpdateSettings({ ...settings, confirmFlatten: e.target.checked })} />{studioText(" Confirm Flatten All")}</label>
              <label><input type="checkbox" checked={settings.confirmReverse} onChange={(e) => onUpdateSettings({ ...settings, confirmReverse: e.target.checked })} />{studioText(" Confirm Reverse Position")}</label>
              <label><input type="checkbox" checked={settings.confirmCancelAll} onChange={(e) => onUpdateSettings({ ...settings, confirmCancelAll: e.target.checked })} />{studioText(" Confirm Cancel All Pending")}</label>
            </div>
          </div>
        )}

        {section === "hotkeys" && (
          <div className="card">
            <h3>
              <span>{studioText("Customizable Trading Hotkeys")}</span>
              <button
                className="btn btn-sec btn-sm"
                onClick={() => onUpdateSettings({ ...settings, hotkeys: DEFAULT_PLATFORM_SETTINGS.hotkeys })}
              >{studioText("Reset Defaults")}</button>
            </h3>
            <table className="grid">
              <thead><tr><th>{studioText("Action")}</th><th>{studioText("Shortcut")}</th><th /></tr></thead>
              <tbody>
                {HOTKEY_LABELS.map(({ key, label }) => (
                  <tr key={key}>
                    <td>{studioText(label)}</td>
                    <td><code>{recordingKey === key ? studioText("Press key combo...") : settings.hotkeys[key]}</code></td>
                    <td style={{ textAlign: "right" }}>
                      <button
                        className={`btn btn-sm ${recordingKey === key ? "btn-ok" : "btn-sec"}`}
                        onKeyDown={(ev) => recordingKey === key && onRecordKey(ev, key)}
                        onClick={() => setRecordingKey(recordingKey === key ? null : key)}
                      >
                        {recordingKey === key ? studioText("Listening...") : studioText("Rebind")}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {section === "sounds" && (
          <div className="card">
            <h3><span>{studioText("Audio Alerts & Cues (WebAudio Local)")}</span></h3>
            <div style={{ display: "grid", gap: 8, fontSize: 12 }}>
              <label><input type="checkbox" checked={settings.sounds.enabled} onChange={(e) => onUpdateSettings({ ...settings, sounds: { ...settings.sounds, enabled: e.target.checked } })} /> <b>{studioText("Master Sound Enabled")}</b></label>
              {(
                [
                  ["onFill", "fill", "Order Filled"],
                  ["onTp", "tp", "Take Profit Hit"],
                  ["onSl", "sl", "Stop Loss Hit"],
                  ["onReject", "reject", "Order Rejected"],
                  ["onLockout", "lockout", "Risk Lockout / Breach"],
                ] as const
              ).map(([flag, kind, lbl]) => (
                <div key={flag} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", maxWidth: 340 }}>
                  <label>
                    <input
                      type="checkbox"
                      checked={settings.sounds[flag]}
                      onChange={(e) =>
                        onUpdateSettings({
                          ...settings,
                          sounds: { ...settings.sounds, [flag]: e.target.checked },
                        })
                      }
                    />{" "}
                    {studioText(lbl)}
                  </label>
                  <button className="btn btn-sec btn-sm" onClick={() => playStudioSound(kind, { ...settings, sounds: { ...settings.sounds, enabled: true, [flag]: true } })}>{studioText("Test")}</button>
                </div>
              ))}
            </div>
          </div>
        )}

        {section === "privacy" && (
          <div className="card">
            <h3><span>{studioText("Privacy Mode & Workspace Preferences")}</span></h3>
            <div style={{ display: "grid", gap: 10, fontSize: 12.5 }}>
              <div className="field" style={{ maxWidth: 240 }}>
                <label htmlFor="studio-language">{studioText("Language")}</label>
                <select id="studio-language" value={settings.language}
                  onChange={(e) => onUpdateSettings({ ...settings, language: e.target.value === "vi" ? "vi" : "en" })}>
                  <option value="en" lang="en">English</option>
                  <option value="vi" lang="vi">Tiếng Việt</option>
                </select>
              </div>
              <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <input
                  type="checkbox"
                  checked={settings.privacyMode}
                  onChange={(e) => onUpdateSettings({ ...settings, privacyMode: e.target.checked })}
                />
                <b>{studioText("Privacy Mode")}</b>{studioText(" — Mask balances, PnL & risk limits as ")}<code>••••</code>{studioText(" (stream/screen-share safe)")}</label>
              <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <input
                  type="checkbox"
                  checked={settings.compactMode}
                  onChange={(e) => onUpdateSettings({ ...settings, compactMode: e.target.checked })}
                />{studioText("Compact Density Mode")}</label>
              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <span className="muted">{studioText("Theme:")}</span>
                <button className="btn btn-sec btn-sm" onClick={onToggleTheme}>
                  {theme === "dark" ? studioText("Switch to Light") : studioText("Switch to Dark")}
                </button>
              </div>
              <div className="field" style={{ maxWidth: 240 }}>
                <label>{studioText("Default Timezone")}</label>
                <select value={settings.timezone} onChange={(e) => onUpdateSettings({ ...settings, timezone: e.target.value })}>
                  <option value="UTC">{studioText("UTC")}</option>
                  <option value="America/New_York">{studioText("America/New_York")}</option>
                  <option value="America/Chicago">{studioText("America/Chicago")}</option>
                  <option value="Europe/Helsinki">{studioText("Europe/Helsinki")}</option>
                  <option value="Asia/Ho_Chi_Minh">{studioText("Asia/Ho_Chi_Minh")}</option>
                </select>
              </div>
              <div style={{ display: "flex", gap: 8, paddingTop: 8, borderTop: "1px solid var(--border)" }}>
                <button className="btn btn-sec btn-sm" onClick={exportSettings}>{studioText("Export Settings JSON")}</button>
                <label className="btn btn-sec btn-sm" style={{ cursor: "pointer" }}>{studioText("Import Settings JSON")}<input type="file" accept=".json" onChange={importSettings} style={{ display: "none" }} />
                </label>
              </div>
            </div>
          </div>
        )}

        {section === "accounts" && (
          <div className="card">
            <h3>
              <span>{studioText("Accounts & Copy Trading")}</span>
              <span className="badge b-info">{accountsState.accounts.length}{studioText(" accounts")}</span>
            </h3>
            <div
              className={`banner ${copyMirror ? "banner-ok" : ""}`}
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 8,
                marginBottom: 10,
              }}
            >
              <div>
                <b>{studioText("Copy Trading Mirror:")}</b>{" "}
                {copyMirror
                  ? studioText("ON — mirroring leader orders to {0} enabled follower(s)", [copyFollowers])
                  : studioText("OFF — orders only execute on the active account")}
              </div>
              {onToggleCopyMirror && (
                <button
                  className={`btn btn-sm ${copyMirror ? "btn-bad" : "btn-ok"}`}
                  onClick={onToggleCopyMirror}
                >
                  {copyMirror ? studioText("Turn Copy OFF") : studioText("Turn Copy ON")}
                </button>
              )}
            </div>
            <div className="scroll-box" style={{ maxHeight: 230, marginBottom: 12 }}>
              <table className="grid">
                <thead>
                  <tr><th>{studioText("Account")}</th><th>{studioText("Preset")}</th><th>{studioText("Balance")}</th><th>{studioText("RP&L")}</th><th>{studioText("Status")}</th><th>{studioText("Actions")}</th></tr>
                </thead>
                <tbody>
                  {accountsState.accounts.map((a) => (
                    <tr key={a.account_id} style={{ background: a.active ? "rgba(41,98,255,0.10)" : undefined }}>
                      <td><b>{a.account_name}</b> {a.active && <span className="badge b-ok">{studioText("ACTIVE")}</span>}</td>
                      <td className="muted">{a.account_preset}</td>
                      <td>{maskMoney(`$${Number(a.balance).toLocaleString(studioNumberLocale())}`, settings.privacyMode)}</td>
                      <td className={a.realized_pnl_usd >= 0 ? "pos" : "neg"}>
                        {maskMoney(`${a.realized_pnl_usd >= 0 ? "+" : ""}$${Number(a.realized_pnl_usd).toFixed(2)}`, settings.privacyMode)}
                      </td>
                      <td>
                        <span className={`badge ${a.lockout_active ? "b-bad" : "b-ok"}`}>
                          {a.lockout_active ? studioText("LOCKED") : studioText("OK")}
                        </span>
                      </td>
                      <td style={{ whiteSpace: "nowrap" }}>
                        {!a.active && (
                          <button className="btn btn-sm" style={{ marginRight: 4 }} onClick={() => onSwitchAccount(a.account_id)}>{studioText("Switch")}</button>
                        )}
                        <button
                          className="btn btn-sec btn-sm"
                          style={{ marginRight: 4 }}
                          onClick={() => openEditAccount(a)}
                        >{studioText("Edit")}</button>
                        <button className="btn btn-sec btn-sm" style={{ marginRight: 4 }} onClick={() => resetActiveAccount(a.account_id)}>{studioText("Reset")}</button>
                        <button className="btn btn-bad btn-sm" onClick={() => deleteAccount(a.account_id)}>{studioText("Del")}</button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {editingAccId && (
              <div
                id="edit-account-panel"
                className="banner"
                style={{ marginBottom: 12, padding: 10, border: "1px solid var(--border)" }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                  <b>{studioText("Edit Account: ")}{editName}</b>
                  <button className="btn btn-sec btn-sm" onClick={() => setEditingAccId(null)}>{studioText("Cancel")}</button>
                </div>
                <div className="form-grid">
                  <div className="field"><label>{studioText("Account Name")}</label><input value={editName} onChange={(e) => setEditName(e.target.value)} /></div>
                  <div className="field">
                    <label>{studioText("Preset")}</label>
                    <select value={editPreset} onChange={(e) => setEditPreset(e.target.value)}>
                      <option value="50k_combine">{studioText("$50K Combine")}</option>
                      <option value="100k_combine">{studioText("$100K Combine")}</option>
                      <option value="150k_express">{studioText("$150K Express")}</option>
                      <option value="custom">{studioText("Custom")}</option>
                    </select>
                  </div>
                  <div className="field"><label>{studioText("Starting Equity ($)")}</label><input type="number" value={editEq} onChange={(e) => setEditEq(Number(e.target.value))} /></div>
                  <div className="field"><label>{studioText("Daily Loss Limit ($)")}</label><input type="number" value={editDll} onChange={(e) => setEditDll(Number(e.target.value))} /></div>
                  <div className="field"><label>{studioText("Trailing Max DD ($)")}</label><input type="number" value={editMll} onChange={(e) => setEditMll(Number(e.target.value))} /></div>
                  <div className="field"><label>{studioText("Profit Target ($)")}</label><input type="number" value={editTarget} onChange={(e) => setEditTarget(Number(e.target.value))} /></div>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 8 }}>
                  <label style={{ fontSize: 11.5 }}>
                    <input type="checkbox" checked={editReset} onChange={(e) => setEditReset(e.target.checked)} />{studioText(" Reset balance & trades on save")}</label>
                  <button className="btn btn-ok btn-sm" onClick={saveEditAccount}>{studioText("Save Changes")}</button>
                </div>
              </div>
            )}

            <div className="form-grid" style={{ marginBottom: 4, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
              <div className="field"><label>{studioText("New Account Name")}</label><input value={newAccName} onChange={(e) => setNewAccName(e.target.value)} /></div>
              <div className="field">
                <label>{studioText("Preset")}</label>
                <select
                  value={newAccPreset}
                  onChange={(e) => {
                    const p = e.target.value;
                    setNewAccPreset(p);
                    if (p === "50k_combine") setNewAccEq(50000);
                    else if (p === "100k_combine") setNewAccEq(100000);
                    else if (p === "150k_express") setNewAccEq(150000);
                  }}
                >
                  <option value="50k_combine">{studioText("$50K Combine")}</option>
                  <option value="100k_combine">{studioText("$100K Combine")}</option>
                  <option value="150k_express">{studioText("$150K Express")}</option>
                  <option value="custom">{studioText("Custom")}</option>
                </select>
              </div>
              <div className="field"><label>{studioText("Starting Equity ($)")}</label><input type="number" value={newAccEq} onChange={(e) => setNewAccEq(Number(e.target.value))} /></div>
              <div className="field" style={{ display: "flex", alignItems: "flex-end" }}>
                <button className="btn btn-ok btn-sm" style={{ width: "100%" }} onClick={createAccount}>{studioText("+ Create Account")}</button>
              </div>
            </div>
          </div>
        )}

        {section === "admin" && (
          <div className="card">
            <h3>
              <span>{studioText("Admin / Operator Console")}</span>
              <span className="badge b-warn">{studioText("Operators Only")}</span>
            </h3>
            <p className="muted" style={{ fontSize: 12 }}>{studioText("Regular traders do not need to enter an API token. When running QRL Studio on a shared or remote server with ")}<code>QRL_STUDIO_API_TOKEN</code>{studioText(" enabled, operators configure the server token via environment variable and sign in once per browser session (stored in local session storage).")}</p>
            <div className="field" style={{ maxWidth: 420, marginBottom: 10 }}>
              <label>{studioText("Operator Session Token Override (optional)")}</label>
              <input
                type="password"
                value={token}
                placeholder={studioText("Managed by server / single sign-in")}
                onChange={(e) => {
                  onChangeToken(e.target.value);
                  setAuthToken(e.target.value);
                }}
              />
            </div>
            <button
              className="btn btn-sec btn-sm"
              onClick={() => {
                onChangeToken("");
                setAuthToken("");
                onToast(studioText("Cleared saved browser session token."), "info");
              }}
            >{studioText("Clear Saved Session Token")}</button>
          </div>
        )}
      </div>
    </div>
  );
};
