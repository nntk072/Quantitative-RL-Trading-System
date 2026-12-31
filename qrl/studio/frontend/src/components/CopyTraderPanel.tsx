import { studioNumberLocale } from "../i18n";
import { studioText } from "../i18n";
import React, { useEffect, useRef, useState } from "react";
import { apiGet, apiPost } from "../api";

interface Props {
  symbol: string;
  accountId: string;
  hasPosition: boolean;
  onCopyStatusChanged?: () => void;
  onToast: (msg: string, level?: string) => void;
}

export const CopyTraderPanel: React.FC<Props> = ({
  symbol,
  accountId,
  hasPosition,
  onCopyStatusChanged,
  onToast,
}) => {
  const [status, setStatus] = useState<any>(null);
  const [showAdd, setShowAdd] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [label, setLabel] = useState("Lucid Follower $50k");
  const [broker, setBroker] = useState<"rithmic_sim" | "mt5_sim" | "paper_local">("rithmic_sim");
  const [role, setRole] = useState<"leader" | "follower">("follower");
  const [tier, setTier] = useState("50k");
  const [sizingMode, setSizingMode] = useState<"multiplier" | "fixed_qty" | "risk_pct">("multiplier");
  const [sizeVal, setSizeVal] = useState(0.5);
  const [mapTarget, setMapTarget] = useState("MNQ");
  const [lastReceipt, setLastReceipt] = useState<any>(null);
  const fanRequest = useRef<{ key: string; id: string; at: number; pending: boolean; failed: boolean } | null>(null);

  const refresh = () =>
    apiGet("/api/copy-trader/status")
      .then((d) => {
        setStatus(d);
        if (d.recent_receipts?.length) setLastReceipt(d.recent_receipts[0]);
      })
      .catch(() => {});

  useEffect(() => {
    refresh();
  }, []);

  const addAccount = async () => {
    const symMap: Record<string, string> = {};
    if (mapTarget.trim()) {
      symMap[symbol] = mapTarget.trim();
      symMap["NQ=F"] = mapTarget.trim();
    }
    try {
      await apiPost("/api/copy-trader/accounts", {
        ...(editingId ? { account_id: editingId } : {}),
        label,
        broker,
        role,
        tier_name: tier,
        sizing_mode: sizingMode,
        size_value: sizeVal,
        symbol_map: symMap,
      });
      setShowAdd(false);
      setEditingId(null);
      refresh();
      onCopyStatusChanged?.();
      onToast(`${editingId ? "Updated" : "Added"} ${label} (${role.toUpperCase()} · ${tier})`, "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const openEditCopyAccount = (acc: any) => {
    setEditingId(acc.account_id);
    setLabel(acc.label || "");
    setBroker(acc.broker || "rithmic_sim");
    setRole(acc.role === "leader" ? "leader" : "follower");
    setTier(acc.tier_name || "50k");
    setSizingMode(acc.sizing_mode || "multiplier");
    setSizeVal(Number(acc.size_value ?? 1.0));
    const mapVals = Object.values(acc.symbol_map || {});
    setMapTarget(mapVals.length ? String(mapVals[0]) : "");
    setShowAdd(true);
  };

  const toggleRole = async (acc: any) => {
    const nextRole = acc.role === "leader" ? "follower" : "leader";
    await apiPost("/api/copy-trader/accounts", { ...acc, role: nextRole });
    refresh();
    onCopyStatusChanged?.();
    onToast(`${acc.label} → ${nextRole.toUpperCase()}`, "ok");
  };

  const toggleFlag = async (acc: any, field: "enabled" | "locked") => {
    await apiPost("/api/copy-trader/accounts", { ...acc, [field]: !acc[field] });
    refresh();
    onCopyStatusChanged?.();
  };

  const removeAccount = async (accountId: string) => {
    await apiPost("/api/copy-trader/accounts/delete", { account_id: accountId });
    refresh();
    onCopyStatusChanged?.();
  };

  const runFanout = async () => {
    const key = JSON.stringify([accountId, symbol]);
    const previous = fanRequest.current;
    if (previous?.key === key && (previous.pending || Date.now() - previous.at < 400)) return;
    const request = { key, id: previous?.key === key && previous.failed && Date.now() - previous.at < 30000
      ? previous.id : crypto.randomUUID(), at: Date.now(), pending: true, failed: false };
    fanRequest.current = request;
    try {
      const rec = await apiPost("/api/copy-trader/fanout", {
        request_id: request.id,
        account_id: accountId,
        symbol,

      });
      setLastReceipt(rec);
      refresh();
      onToast(studioText("Fan-out: {0} filled · {1} blocked", [rec.filled_count, rec.blocked_count]), "ok");
    } catch (err: any) {
      request.failed = true;
      onToast(err.message, "warn");
    } finally {
      request.pending = false;
      request.at = Date.now();
    }
  };

  const flattenAll = async () => {
    const res = await apiPost("/api/copy-trader/flatten");
    setStatus(res.status);
    onToast(studioText("Flattened {0} simulated positions", [res.closed_count]), "info");
  };

  const toggleAutoMirror = async () => {
    const next = !status?.auto_mirror_enabled;
    const res = await apiPost("/api/copy-trader/settings", { auto_mirror_enabled: next });
    setStatus(res);
    onCopyStatusChanged?.();
    onToast(studioText("Auto-mirror {0}", [(next ? studioText("ENABLED") : studioText("OFF"))]), next ? "ok" : "info");
  };

  const applyGroupPreset = async (presetId: string) => {
    if (!presetId) return;
    try {
      const res = await apiPost("/api/copy-trader/group-preset", { preset_id: presetId });
      setStatus(res.status);
      onCopyStatusChanged?.();
      onToast(studioText("Added {0} accounts ({1})", [res.created_count, presetId]), "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const accounts: any[] = status?.accounts || [];

  if (status?.recovery_required) return <div className="dock-pane-pad" id="copy-trader-panel">
    <h3>{studioText("Multi-Account Copy Trader")}</h3>
    <p role="status">{studioText("Stored copy profiles are shown for inspection. Their state is unverified.")}</p>
    <ul>{accounts.map(account => <li key={account.account_id}>{account.label || account.account_id}</li>)}</ul>
  </div>;

  return (
    <div className="dock-pane-pad" id="copy-trader-panel">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap", marginBottom: 6 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <b>{studioText("Multi-Account Copy Trader")}</b>
          <span className="badge b-warn">{studioText("PAPER SIM · LIVE LOCKED")}</span>
          <span className="muted">
            {accounts.length}{studioText(" accts · $")}{Number(status?.total_equity_usd || 0).toLocaleString(studioNumberLocale())}
          </span>
        </div>
        <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
          <button className="btn btn-ok btn-sm" id="btn-copy-fanout" disabled={!hasPosition || !accountId} onClick={runFanout}>{studioText("Copy Open Position")}</button>
          <button className="btn btn-bad btn-sm" onClick={flattenAll}>{studioText("Flatten All")}</button>
          <button
            className={`btn btn-sm ${status?.auto_mirror_enabled ? "btn-ok" : "btn-sec"}`}
            onClick={toggleAutoMirror}
            title={studioText("Mirror paper trades executed on the Terminal chart/DOM")}
          >{studioText("Mirror: ")}{status?.auto_mirror_enabled ? studioText("ON") : studioText("OFF")}
          </button>
          <select
            defaultValue=""
            onChange={(e) => {
              applyGroupPreset(e.target.value);
              e.target.value = "";
            }}
            style={{ padding: "3px 5px" }}
          >
            <option value="">{studioText("Group Preset...")}</option>
            <option value="topstep_3x_50k">{studioText("3× Topstep $50k")}</option>
            <option value="lucid_5x_100k">{studioText("5× Lucid $100k")}</option>
          </select>
          <button className="btn btn-sec btn-sm" onClick={() => setShowAdd((v) => !v)}>
            {showAdd ? studioText("Close") : studioText("+ Account")}
          </button>
        </div>
      </div>

      {showAdd && (
        <div className="banner" style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "flex-end", marginBottom: 6 }}>
          <div className="field"><label>{studioText("Label")}</label><input value={label} onChange={(e) => setLabel(e.target.value)} style={{ width: 140 }} /></div>
          <div className="field"><label>{studioText("Broker")}</label>
            <select value={broker} onChange={(e) => setBroker(e.target.value as any)}>
              <option value="rithmic_sim">{studioText("Rithmic / Lucid (Sim)")}</option>
              <option value="mt5_sim">{studioText("MT5 (Sim)")}</option>
              <option value="paper_local">{studioText("Paper Local")}</option>
            </select>
          </div>
          <div className="field"><label>{studioText("Role")}</label>
            <select value={role} onChange={(e) => setRole(e.target.value as any)}>
              <option value="follower">{studioText("Follower")}</option>
              <option value="leader">{studioText("Leader")}</option>
            </select>
          </div>
          <div className="field"><label>{studioText("Tier")}</label>
            <select value={tier} onChange={(e) => setTier(e.target.value)}>
              <option value="25k">$25k</option>
              <option value="50k">$50k</option>
              <option value="100k">$100k</option>
              <option value="150k">$150k</option>
            </select>
          </div>
          <div className="field"><label>{studioText("Sizing")}</label>
            <select value={sizingMode} onChange={(e) => setSizingMode(e.target.value as any)}>
              <option value="multiplier">{studioText("Multiplier (x)")}</option>
              <option value="fixed_qty">{studioText("Fixed Qty")}</option>
              <option value="risk_pct">{studioText("Risk %")}</option>
            </select>
          </div>
          <div className="field"><label>{studioText("Value")}</label><input type="number" step="0.1" value={sizeVal} onChange={(e) => setSizeVal(Number(e.target.value))} style={{ width: 62 }} /></div>
          <div className="field"><label>{studioText("Map ")}{symbol}→</label><input value={mapTarget} onChange={(e) => setMapTarget(e.target.value)} style={{ width: 78 }} /></div>
          <button className="btn btn-sm" onClick={addAccount}>{studioText("Save")}</button>
        </div>
      )}

      <div className="scroll-box">
        <table className="grid">
          <thead>
            <tr>
              <th>{studioText("Role")}</th>
              <th>{studioText("Account")}</th>
              <th>{studioText("Broker")}</th>
              <th>{studioText("Tier")}</th>
              <th>{studioText("Sizing")}</th>
              <th>{studioText("Symbol Map")}</th>
              <th>{studioText("Limits (DL / DD / Cap)")}</th>
              <th>{studioText("Controls")}</th>
            </tr>
          </thead>
          <tbody>
            {accounts.map((a) => (
              <tr key={a.account_id}>
                <td>
                  <button
                    className={`badge ${a.role === "leader" ? "b-info" : "b-ok"}`}
                    style={{ border: "none", cursor: "pointer" }}
                    title={studioText("Click to switch between Leader (Master) and Follower")}
                    onClick={() => toggleRole(a)}
                  >
                    {a.role.toUpperCase()} ⇄
                  </button>
                </td>
                <td><b>{a.label}</b></td>
                <td className="muted">{a.broker}</td>
                <td>${a.tier_name}</td>
                <td>{a.sizing_mode === "multiplier" ? `${a.size_value}x` : a.sizing_mode === "fixed_qty" ? studioText("Fixed {0}", [a.size_value]) : studioText("{0}% risk", [a.size_value])}</td>
                <td className="muted" style={{ fontSize: 10.5 }}>
                  {Object.entries(a.symbol_map || {}).map(([k, v]) => `${k}→${v}`).join(", ") || "—"}
                </td>
                <td style={{ fontSize: 10.5 }}>
                  -${a.daily_loss_limit_usd} / -${a.trailing_max_dd_usd} / {a.max_contracts}{studioText("ct")}</td>
                <td style={{ whiteSpace: "nowrap" }}>
                  <button className="btn btn-sec btn-sm" onClick={() => openEditCopyAccount(a)} style={{ marginRight: 3 }}>{studioText("Edit")}</button>
                  <button className={`btn btn-sm ${a.enabled ? "btn-ok" : "btn-sec"}`} onClick={() => toggleFlag(a, "enabled")} style={{ marginRight: 3 }}>
                    {a.enabled ? studioText("ON") : studioText("OFF")}
                  </button>
                  <button className={`btn btn-sm ${a.locked ? "btn-bad" : "btn-sec"}`} onClick={() => toggleFlag(a, "locked")} style={{ marginRight: 3 }}>
                    {a.locked ? studioText("LOCKED") : studioText("Lock")}
                  </button>
                  <button className="btn btn-sec btn-sm" onClick={() => removeAccount(a.account_id)}>&times;</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {lastReceipt && (
        <div className="muted" style={{ marginTop: 5, fontSize: 11 }} id="copy-last-receipt">{studioText("Last Fan-Out (")}{lastReceipt.symbol} {lastReceipt.side.toUpperCase()} {lastReceipt.leader_qty}):{" "}
          {(lastReceipt.results || [])
            .map((r: any) => `${r.label}: ${r.status === "FILLED_SIM" ? `${r.qty} ${r.symbol}` : `BLOCKED(${r.reason})`}`)
            .join(" | ")}
        </div>
      )}
    </div>
  );
};
