import { studioNumberLocale } from "../i18n";
import { studioText } from "../i18n";
import React, { useEffect, useMemo, useState } from "react";
import { apiGet, apiPost } from "../api";

interface Props {
  accountSwitchNonce?: number;
  privacyMode?: boolean;
  onInspectTrade?: (trade: any) => void;
  onToast?: (msg: string, level?: string) => void;
}

function fmtUsd(val: number): string {
  const n = Number(val || 0);
  return `${n >= 0 ? "+$" : "-$"}${Math.abs(n).toLocaleString(studioNumberLocale(), {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function fmtDuration(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  if (s >= 3600) return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
  if (s >= 60) return `${Math.floor(s / 60)}m ${s % 60}s`;
  return `${s}s`;
}

function shiftMonth(ym: string, delta: number): string {
  const [y, m] = ym.split("-").map(Number);
  const dt = new Date(Date.UTC(y, m - 1 + delta, 1));
  return `${dt.getUTCFullYear()}-${String(dt.getUTCMonth() + 1).padStart(2, "0")}`;
}

function tradeDayKey(tsSec: number): string {
  return new Date(Number(tsSec || 0) * 1000).toISOString().slice(0, 10);
}

function tradeSession(tsSec: number): string {
  const h = new Date(Number(tsSec || 0) * 1000).getUTCHours();
  if (h < 7) return "Asia";
  if (h < 13) return "London";
  if (h < 17) return "NY AM";
  return "NY PM";
}

function tradeWeekday(tsSec: number): string {
  const names = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  return names[new Date(Number(tsSec || 0) * 1000).getUTCDay()];
}

export const TradingStatsTab: React.FC<Props> = ({
  accountSwitchNonce = 0,
  privacyMode = false,
  onInspectTrade,
  onToast,
}) => {
  const [source, setSource] = useState<"paper" | "backtest">("paper");
  const [stats, setStats] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [month, setMonth] = useState<string>(() => new Date().toISOString().slice(0, 7));
  const [selectedDate, setSelectedDate] = useState<string | null>(null);
  const [sessionFilter, setSessionFilter] = useState<string | null>(null);
  const [weekdayFilter, setWeekdayFilter] = useState<string | null>(null);
  const [dayNote, setDayNote] = useState("");
  const [tradePage, setTradePage] = useState(0);

  const loadStats = async (src = source) => {
    setLoading(true);
    setStats(null);
    try {
      const data = await apiGet<any>(`/api/stats/performance?source=${src}`);
      setStats(data);
      const dayKeys = Object.keys(data?.daily_pnl || {});
      if (dayKeys.length > 0) {
        const lastKey = dayKeys[dayKeys.length - 1];
        setMonth(lastKey.slice(0, 7));
        setSelectedDate((prev) => (prev && data?.daily_pnl?.[prev] ? prev : lastKey));
      } else {
        setSelectedDate(null);
      }
    } catch (e: any) {
      onToast?.(e.message || "Failed to load trading statistics", "warn");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadStats(source);
  }, [source, accountSwitchNonce]);

  const calendarWeeks = useMemo(() => {
    const daily = stats?.daily_pnl || {};
    const [y, m] = month.split("-").map(Number);
    if (!y || !m) return [];
    const first = new Date(Date.UTC(y, m - 1, 1));
    const daysInMonth = new Date(Date.UTC(y, m, 0)).getUTCDate();
    const startOffset = (first.getUTCDay() + 6) % 7; // Monday=0
    const cells: ({ day: number; key: string; pnl: number; count: number } | null)[] = [];
    for (let i = 0; i < startOffset; i++) cells.push(null);
    for (let d = 1; d <= daysInMonth; d++) {
      const key = `${y}-${String(m).padStart(2, "0")}-${String(d).padStart(2, "0")}`;
      const row = daily[key];
      cells.push({
        day: d,
        key,
        pnl: row ? Number(row.pnl_usd) : 0,
        count: row ? Number(row.count) : 0,
      });
    }
    while (cells.length % 7 !== 0) cells.push(null);
    const weeks: { days: typeof cells; totalPnl: number; totalCount: number }[] = [];
    for (let i = 0; i < cells.length; i += 7) {
      const slice = cells.slice(i, i + 7);
      weeks.push({
        days: slice,
        totalPnl: slice.reduce((acc, c) => acc + (c ? c.pnl : 0), 0),
        totalCount: slice.reduce((acc, c) => acc + (c ? c.count : 0), 0),
      });
    }
    return weeks;
  }, [stats?.daily_pnl, month]);

  const exportCsv = () => {
    const rows = stats?.trades || [];
    const header = "trade_id,mode,side,entry_price,exit_price,qty,pnl_usd,r_multiple,exit_reason\n";
    const body = rows
      .map(
        (t: any) =>
          `${t.trade_id},${t.mode},${t.side},${t.entry_price},${t.exit_price},${t.qty},${t.pnl_usd},${t.r_multiple},${t.exit_reason}`
      )
      .join("\n");
    const blob = new Blob([header + body], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `qrl_trading_stats_${source}.csv`;
    a.click();
  };

  const val = stats?.valuation || {};
  const ext = stats?.summary_ext || {};
  const cons = stats?.consistency || {};
  const eqArr: number[] = stats?.equity_curve || [];
  const ddArr: number[] = stats?.drawdown_curve || [];
  const plotSeries = (values: number[]) => {
    const stride = Math.max(1, Math.ceil(values.length / 750));
    const sampled: { index: number; value: number }[] = [];
    for (let start = 0; start < values.length; start += stride) {
      let low = start, high = start;
      for (let i = start + 1; i < Math.min(values.length, start + stride); i++) {
        if (values[i] < values[low]) low = i;
        if (values[i] > values[high]) high = i;
      }
      for (const index of [...new Set([low, high])].sort((a, b) => a - b))
        sampled.push({ index, value: values[index] });
    }
    return sampled;
  };
  const plotEq = useMemo(() => plotSeries(eqArr), [eqArr]);
  const plotDd = useMemo(() => plotSeries(ddArr), [ddArr]);
  const eqW = 680;
  const eqH = 148;

  const eqPoints = useMemo(() => {
    if (!plotEq.length) return "";
    let mn = Math.min(...plotEq.map(p => p.value));
    let mx = Math.max(...plotEq.map(p => p.value));
    if (mx === mn) {
      mn -= 100;
      mx += 100;
    }
    return plotEq
      .map(({ value: v, index: i }) => {
        const x = 10 + (i / Math.max(1, eqArr.length - 1)) * (eqW - 20);
        const y = eqH - 18 - ((v - mn) / (mx - mn)) * (eqH - 34);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  }, [plotEq, eqArr.length]);

  const maxDdPlot = Math.max(1, ...plotDd.map(p => p.value));
  const ddPoints = useMemo(() => {
    if (!plotDd.length) return "";
    return plotDd
      .map(({ value: v, index: i }) => {
        const x = 10 + (i / Math.max(1, ddArr.length - 1)) * (eqW - 20);
        const y = 12 + (v / maxDdPlot) * (eqH - 30);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  }, [plotDd, ddArr.length, maxDdPlot]);

  const sessions: any[] = stats?.session_pnl || [];
  const weekdays: any[] = stats?.weekday_pnl || [];
  const sideBd = stats?.side_breakdown || { long: {}, short: {} };
  const hist = stats?.pnl_histogram || { edges: [], counts: [] };
  const allTrades: any[] = stats?.trades || [];
  const selectedDayTrades = useMemo(
    () => (selectedDate ? allTrades.filter((t) => tradeDayKey(t.exit_time) === selectedDate) : []),
    [allTrades, selectedDate]
  );
  const filteredTrades = useMemo(
    () =>
      allTrades.filter((t) => {
        if (sessionFilter && tradeSession(t.exit_time) !== sessionFilter) return false;
        if (weekdayFilter && tradeWeekday(t.exit_time) !== weekdayFilter) return false;
        return true;
      }),
    [allTrades, sessionFilter, weekdayFilter]
  );
  const pageCount = Math.max(1, Math.ceil(filteredTrades.length / 100));
  const currentPage = Math.min(tradePage, pageCount - 1);
  const daySparkPoints = useMemo(() => {
    if (!selectedDayTrades.length) return "";
    let cum = 0;
    const vals = [0, ...selectedDayTrades.map((t) => (cum += Number(t.pnl_usd || 0)))];
    let mn = Math.min(...vals);
    let mx = Math.max(...vals);
    if (mx === mn) {
      mn -= 50;
      mx += 50;
    }
    return vals
      .map((v, i) => {
        const x = 6 + (i / Math.max(1, vals.length - 1)) * 188;
        const y = 34 - ((v - mn) / (mx - mn)) * 28;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  }, [selectedDayTrades]);

  const maxSessionAbs = Math.max(1, ...sessions.map((s) => Math.abs(Number(s.pnl_usd || 0))));
  const maxWeekdayAbs = Math.max(1, ...weekdays.map((d) => Math.abs(Number(d.pnl_usd || 0))));
  const maxHist = Math.max(1, ...(hist.counts || [1]));

  return (
    <div className="stats-page" id="trading-stats-page">
      <div className="stats-header">
        <div>
          <h2 style={{ margin: 0, fontSize: 18 }}>{studioText("Trading Statistics")}</h2>
          <div className="muted" style={{ fontSize: 11.5 }}>{studioText("QRL Studio performance journal · PnL calendar · session attribution · consistency rule")}</div>
        </div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
          <button
            id="btn-stats-paper"
            className={`btn btn-sm ${source === "paper" ? "" : "btn-sec"}`}
            onClick={() => setSource("paper")}
          >{studioText("Live Demo Account (")}{stats?.paper_trade_count ?? 0})
          </button>
          <button
            id="btn-stats-backtest"
            className={`btn btn-sm ${source === "backtest" ? "" : "btn-sec"}`}
            onClick={() => setSource("backtest")}
          >{studioText("Backtest Preview")}</button>
          <button className="btn btn-sec btn-sm" onClick={() => loadStats(source)} disabled={loading}>
            {loading ? studioText("Loading...") : studioText("Refresh")}
          </button>
          <button className="btn btn-sec btn-sm" onClick={exportCsv}>{studioText("Export CSV")}</button>
          <button
            className="btn btn-sec btn-sm"
            id="btn-export-html-report"
            onClick={() => window.open(`/api/stats/report.html?source=${source}`, "_blank", "noopener")}
          >{studioText("Printable HTML")}</button>
        </div>
      </div>
      {(stats?.tilt_alerts || []).length > 0 && (
        <div className="banner banner-warn" id="stats-tilt-banner" style={{ marginBottom: 10 }}>
          <b>{studioText("Tilt / Lot-Escalation Alert:")}</b>{studioText(" Detected ")}{stats.tilt_alerts.length}{studioText(" trade(s) increasing position size by >25% immediately after a loss. Review risk discipline.")}</div>
      )}

      {/* 8-Card TopstepX KPI Strip */}
      <div className="stats-kpi-grid" id="stats-kpi-grid">
        <div className="kpi-box">
          <div className="lbl">{studioText("Net PnL")}</div>
          <div className={`val ${Number(val.net_pnl_usd || 0) >= 0 ? "pos" : "neg"}`}>
            {fmtUsd(val.net_pnl_usd || 0)}
          </div>
          <div className="muted" style={{ fontSize: 10 }}>{Number(val.return_pct || 0).toFixed(2)}{studioText("% return")}</div>
        </div>
        <div className="kpi-box">
          <div className="lbl">{studioText("Win Rate")}</div>
          <div className="val">{Number(val.win_rate_pct || 0).toFixed(1)}%</div>
          <div className="muted" style={{ fontSize: 10 }}>{ext.total_trades || 0}{studioText(" trades · Avg ")}{Number(ext.avg_r_multiple || 0)}R</div>
        </div>
        <div className="kpi-box">
          <div className="lbl">{studioText("Profit Factor")}</div>
          <div className={`val ${Number(val.profit_factor || 0) >= 1.2 ? "pos" : "neu"}`}>
            {Number(val.profit_factor || 0).toFixed(2)}
          </div>
          <div className="muted" style={{ fontSize: 10 }}>{studioText("W/L Ratio ")}{Number(ext.win_loss_ratio || 0).toFixed(2)}</div>
        </div>
        <div className="kpi-box">
          <div className="lbl">{studioText("Expectancy")}</div>
          <div className={`val ${Number(val.expectancy_usd || 0) >= 0 ? "pos" : "neg"}`}>
            {fmtUsd(val.expectancy_usd || 0)}
          </div>
          <div className="muted" style={{ fontSize: 10 }}>{studioText("Avg Hold ")}{fmtDuration(ext.avg_duration_sec || 0)}</div>
        </div>
        <div className="kpi-box">
          <div className="lbl">{studioText("Avg Win / Loss")}</div>
          <div className="val" style={{ fontSize: 13 }}>
            <span className="pos">+${Number(stats?.avg_win_usd || 0).toFixed(0)}</span>
            <span className="muted"> / </span>
            <span className="neg">-${Math.abs(Number(stats?.avg_loss_usd || 0)).toFixed(0)}</span>
          </div>
          <div className="muted" style={{ fontSize: 10 }}>{studioText("Streaks ")}{stats?.max_consecutive_wins || 0}W / {stats?.max_consecutive_losses || 0}L</div>
        </div>
        <div className="kpi-box">
          <div className="lbl">{studioText("Best / Worst Trade")}</div>
          <div className="val" style={{ fontSize: 13 }}>
            <span className="pos">{fmtUsd(ext.best_trade_usd || 0)}</span>
            <span className="muted"> / </span>
            <span className="neg">{fmtUsd(ext.worst_trade_usd || 0)}</span>
          </div>
          <div className="muted" style={{ fontSize: 10 }}>{studioText("Max DD -")}{Number(val.max_drawdown_pct || 0).toFixed(2)}%</div>
        </div>
        <div className="kpi-box">
          <div className="lbl">{studioText("Day Win Rate")}</div>
          <div className="val">{Number(ext.day_win_rate_pct || 0).toFixed(1)}%</div>
          <div className="muted" style={{ fontSize: 10 }}>
            {ext.winning_days || 0}W / {ext.losing_days || 0}{studioText("L days")}</div>
        </div>
        <div className="kpi-box" id="stats-consistency-card">
          <div className="lbl">{studioText("50% Consistency")}</div>
          <div style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 2 }}>
            <span className={`badge ${cons.status === "PASS" ? "b-ok" : cons.status === "WARN" ? "b-warn" : "b-info"}`}>
              {cons.status || "N/A"}
            </span>
            <b>{Number(cons.best_day_pct_of_profit || 0).toFixed(1)}%</b>
          </div>
          <div className="muted" style={{ fontSize: 10 }}>{studioText("Best Day ")}{fmtUsd(ext.best_day_usd || 0)}</div>
        </div>
      </div>

      {/* Row 2: Monthly PnL Calendar + Equity/Drawdown Curve */}
      <div className="stats-two-col">
        <div className="card" id="stats-pnl-calendar">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <b>{studioText("Monthly PnL Calendar")}</b>
            <div style={{ display: "flex", gap: 5, alignItems: "center" }}>
              <button className="btn btn-sec btn-sm" onClick={() => setMonth((m) => shiftMonth(m, -1))}>&lt;</button>
              <code style={{ fontSize: 11.5 }}>{month}</code>
              <button className="btn btn-sec btn-sm" onClick={() => setMonth((m) => shiftMonth(m, 1))}>&gt;</button>
            </div>
          </div>
          <div className="stats-cal-head">
            {["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Week"].map((h) => (
              <div key={h}>{h}</div>
            ))}
          </div>
          <div className="stats-cal-body">
            {calendarWeeks.map((wk, wi) => (
              <div key={wi} className="stats-cal-row">
                {wk.days.map((cell, ci) =>
                  cell ? (
                    <div
                      key={cell.key}
                      data-date={cell.key}
                      className={`stats-cal-cell ${
                        cell.count === 0 ? "" : cell.pnl > 0 ? "cal-win" : cell.pnl < 0 ? "cal-loss" : ""
                      } ${selectedDate === cell.key ? "cal-selected" : ""}`}
                      style={{ cursor: "pointer" }}
                      title={studioText("Click to view trades for this day")}
                      onClick={() => setSelectedDate(cell.key)}
                    >
                      <span className="cal-day">{cell.day}</span>
                      {cell.count > 0 && (
                        <>
                          <b className="cal-pnl">{cell.pnl >= 0 ? `+$${cell.pnl.toFixed(0)}` : `-$${Math.abs(cell.pnl).toFixed(0)}`}</b>
                          <span className="cal-cnt">{cell.count}t</span>
                        </>
                      )}
                    </div>
                  ) : (
                    <div key={`e${ci}`} className="stats-cal-cell cal-empty" />
                  )
                )}
                <div className={`stats-cal-cell cal-week ${wk.totalCount === 0 ? "" : wk.totalPnl >= 0 ? "cal-win" : "cal-loss"}`}>
                  <span className="cal-day">W{wi + 1}</span>
                  {wk.totalCount > 0 ? (
                    <>
                      <b className="cal-pnl">{wk.totalPnl >= 0 ? `+$${wk.totalPnl.toFixed(0)}` : `-$${Math.abs(wk.totalPnl).toFixed(0)}`}</b>
                      <span className="cal-cnt">{wk.totalCount}t</span>
                    </>
                  ) : (
                    <span className="muted" style={{ fontSize: 10 }}>-</span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="card" id="stats-equity-chart">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <b>{studioText("Equity & Drawdown Curve")}</b>
            <span className="muted" style={{ fontSize: 11 }}>{studioText("Sharpe ")}{Number(val.sharpe_ratio || 0).toFixed(2)}{studioText(" · Final $")}{Number(val.final_equity || 0).toLocaleString(studioNumberLocale())}
            </span>
          </div>
          {eqArr.length > 1 ? (
            <svg viewBox={`0 0 ${eqW} ${eqH}`} style={{ width: "100%", height: 185, display: "block" }}>
              <polyline fill="none" stroke="#38bdf8" strokeWidth="2.2" points={eqPoints} />
              <polyline fill="none" stroke="rgba(239,83,80,0.6)" strokeWidth="1.3" strokeDasharray="4 3" points={ddPoints} />
            </svg>
          ) : (
            <div className="muted" style={{ padding: 48, textAlign: "center" }}>{studioText("No closed trades yet. Switch to ")}<b>{studioText("Backtest Preview")}</b>{studioText(" or execute demo trades on Terminal.")}</div>
          )}
          <div style={{ display: "flex", gap: 12, fontSize: 10.5, marginTop: 4 }} className="muted">
            <span className="equity-legend">{studioText("― Equity ($)")}</span>
            <span className="drawdown-legend">{studioText("┄ Drawdown (%)")}</span>
          </div>
        </div>
      </div>

      {/* FTMO-style Selected Day Drill-Down Panel */}
      {selectedDate && (
        <div className="card" id="stats-day-detail">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap", marginBottom: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <b>{studioText("Day Breakdown: ")}{selectedDate}</b>
              <span className={`badge ${selectedDayTrades.reduce((a, t) => a + Number(t.pnl_usd || 0), 0) >= 0 ? "b-ok" : "b-bad"}`}>
                {fmtUsd(selectedDayTrades.reduce((a, t) => a + Number(t.pnl_usd || 0), 0))}
              </span>
              <span className="muted" style={{ fontSize: 11 }}>
                {selectedDayTrades.length}{studioText(" trade(s) · WR")}{" "}
                {selectedDayTrades.length
                  ? (
                      (selectedDayTrades.filter((t) => Number(t.pnl_usd) > 0).length /
                        selectedDayTrades.length) *
                      100
                    ).toFixed(0)
                  : 0}
                %
              </span>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              {selectedDayTrades.length > 0 && (
                <svg viewBox="0 0 200 40" width={140} height={30} style={{ background: "var(--panel)", borderRadius: 4, border: "1px solid var(--border)" }}>
                  <polyline
                    fill="none"
                    stroke={selectedDayTrades.reduce((a, t) => a + Number(t.pnl_usd || 0), 0) >= 0 ? "#26a69a" : "#ef5350"}
                    strokeWidth="2"
                    points={daySparkPoints}
                  />
                </svg>
              )}
              <button className="btn btn-sec btn-sm" onClick={() => setSelectedDate(null)}>&times;</button>
            </div>
          </div>

          {selectedDayTrades.length ? (
            <>
              <div className="scroll-box" style={{ maxHeight: 190 }}>
                <table className="grid">
                  <thead>
                    <tr><th>#</th><th>{studioText("Side")}</th><th>{studioText("Session")}</th><th>{studioText("Entry")}</th><th>{studioText("Exit")}</th><th>{studioText("Qty")}</th><th>{studioText("PnL")}</th><th>R</th><th>{studioText("Reason")}</th><th style={{ textAlign: "right" }}>{studioText("Chart")}</th></tr>
                  </thead>
                  <tbody>
                    {selectedDayTrades.map((t) => (
                      <tr key={t.trade_id}>
                        <td>{t.trade_id}</td>
                        <td><span className={`badge ${t.side === "long" ? "b-ok" : "b-bad"}`}>{String(t.side).toUpperCase()}</span></td>
                        <td className="muted">{tradeSession(t.exit_time)}</td>
                        <td>{t.entry_price}</td>
                        <td>{t.exit_price}</td>
                        <td>{t.qty}</td>
                        <td className={Number(t.pnl_usd) >= 0 ? "pos" : "neg"}>{fmtUsd(t.pnl_usd)}</td>
                        <td className={Number(t.r_multiple) >= 0 ? "pos" : "neg"}>{t.r_multiple}R</td>
                        <td>{t.exit_reason}</td>
                        <td style={{ textAlign: "right" }}>
                          {onInspectTrade && (
                            <button
                              id="btn-view-trade-chart"
                              className="btn btn-sm"
                              onClick={() => onInspectTrade(t)}
                            >{studioText("View on Chart")}</button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div style={{ display: "flex", gap: 6, marginTop: 8 }}>
                <input
                  value={dayNote}
                  onChange={(e) => setDayNote(e.target.value)}
                  placeholder={studioText("Daily journal note for {0} (DuckDB)...", [selectedDate])}
                  style={{ flex: 1 }}
                />
                <button
                  className="btn btn-ok btn-sm"
                  onClick={() =>
                    apiPost("/api/journal", {
                      trade_id: selectedDayTrades[selectedDayTrades.length - 1]?.trade_id || 0,
                      symbol: "DAY",
                      side: "review",
                      pnl_usd: selectedDayTrades.reduce((a, t) => a + Number(t.pnl_usd || 0), 0),
                      tags: selectedDate,
                      note: dayNote,
                    })
                      .then(() => {
                        setDayNote("");
                        loadStats(source);
                        onToast?.(studioText("Saved journal note for {0}", [selectedDate]), "ok");
                      })
                      .catch((e: any) => onToast?.(e.message, "warn"))
                  }
                >{studioText("Save Note")}</button>
              </div>
            </>
          ) : (
            <div className="muted" style={{ padding: 10, fontSize: 12 }}>{studioText("No trades closed on ")}{selectedDate}.</div>
          )}
        </div>
      )}

      {/* Row 3: Session PnL, Day-of-Week, Long vs Short + Histogram */}
      <div className="stats-three-col">
        <div className="card">
          <b style={{ display: "block", marginBottom: 8 }}>{studioText("Session PnL (UTC)")}</b>
          {sessions.map((s) => {
            const pct = (Math.abs(Number(s.pnl_usd || 0)) / maxSessionAbs) * 100;
            const pos = Number(s.pnl_usd || 0) >= 0;
            return (
              <div
                key={s.session}
                className="stats-bar-row"
                style={{ cursor: "pointer", opacity: sessionFilter && sessionFilter !== s.session ? 0.45 : 1 }}
                title={studioText("Click to filter Closed Trades by session")}
                onClick={() => setSessionFilter((prev) => (prev === s.session ? null : s.session))}
              >
                <span style={{ width: 58 }}>{s.session}</span>
                <div className="stats-bar-track">
                  <div className={`stats-bar-fill ${pos ? "fill-pos" : "fill-neg"}`} style={{ width: `${pct}%` }} />
                </div>
                <span className={pos ? "pos" : "neg"} style={{ width: 78, textAlign: "right", fontFamily: "ui-monospace, monospace" }}>
                  {fmtUsd(s.pnl_usd)}
                </span>
                <span className="muted" style={{ width: 42, textAlign: "right" }}>{s.win_rate_pct}%</span>
              </div>
            );
          })}
        </div>

        <div className="card">
          <b style={{ display: "block", marginBottom: 8 }}>{studioText("Day of Week (UTC)")}</b>
          {weekdays.slice(0, 5).map((d) => {
            const pct = (Math.abs(Number(d.pnl_usd || 0)) / maxWeekdayAbs) * 100;
            const pos = Number(d.pnl_usd || 0) >= 0;
            return (
              <div
                key={d.day}
                className="stats-bar-row"
                style={{ cursor: "pointer", opacity: weekdayFilter && weekdayFilter !== d.day ? 0.45 : 1 }}
                title={studioText("Click to filter Closed Trades by day of week")}
                onClick={() => setWeekdayFilter((prev) => (prev === d.day ? null : d.day))}
              >
                <span style={{ width: 42 }}>{d.day}</span>
                <div className="stats-bar-track">
                  <div className={`stats-bar-fill ${pos ? "fill-pos" : "fill-neg"}`} style={{ width: `${pct}%` }} />
                </div>
                <span className={pos ? "pos" : "neg"} style={{ width: 78, textAlign: "right", fontFamily: "ui-monospace, monospace" }}>
                  {fmtUsd(d.pnl_usd)}
                </span>
                <span className="muted" style={{ width: 32, textAlign: "right" }}>{d.count}t</span>
              </div>
            );
          })}
        </div>

        <div className="card">
          <b style={{ display: "block", marginBottom: 8 }}>{studioText("Long vs Short & PnL Distribution")}</b>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, marginBottom: 10 }}>
            <div className="kpi-box">
              <div className="lbl">{studioText("LONG (")}{sideBd.long?.count || 0})</div>
              <div className={`val ${Number(sideBd.long?.pnl_usd || 0) >= 0 ? "pos" : "neg"}`} style={{ fontSize: 13 }}>
                {fmtUsd(sideBd.long?.pnl_usd || 0)}
              </div>
              <div className="muted" style={{ fontSize: 10 }}>{studioText("WR ")}{sideBd.long?.win_rate_pct || 0}%</div>
            </div>
            <div className="kpi-box">
              <div className="lbl">{studioText("SHORT (")}{sideBd.short?.count || 0})</div>
              <div className={`val ${Number(sideBd.short?.pnl_usd || 0) >= 0 ? "pos" : "neg"}`} style={{ fontSize: 13 }}>
                {fmtUsd(sideBd.short?.pnl_usd || 0)}
              </div>
              <div className="muted" style={{ fontSize: 10 }}>{studioText("WR ")}{sideBd.short?.win_rate_pct || 0}%</div>
            </div>
          </div>
          <div className="stats-hist">
            {(hist.counts || []).map((c: number, i: number) => {
              const h = Math.max(4, (c / maxHist) * 44);
              const edge = Number(hist.edges?.[i] ?? 0);
              return (
                <div key={i} className="stats-hist-col" title={studioText("Bin {0}: {1} trades", [edge.toFixed(0), c])}>
                  <div className={`stats-hist-bar ${edge >= 0 ? "fill-pos" : "fill-neg"}`} style={{ height: h }} />
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Row 4: Closed Trades & Journal Notes */}
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6, gap: 6, flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <b>{studioText("Closed Trades (")}{filteredTrades.length})</b>
            <button className="btn btn-sec btn-sm" disabled={currentPage === 0} onClick={() => setTradePage(currentPage - 1)}>{studioText("Previous")}</button>
            <span>{currentPage + 1} / {pageCount}</span>
            <button className="btn btn-sec btn-sm" disabled={currentPage + 1 >= pageCount} onClick={() => setTradePage(currentPage + 1)}>{studioText("Next")}</button>
            {(sessionFilter || weekdayFilter) && (
              <>
                {sessionFilter && <span className="badge b-info">{sessionFilter}</span>}
                {weekdayFilter && <span className="badge b-info">{weekdayFilter}</span>}
                <button className="btn btn-sec btn-sm" onClick={() => { setSessionFilter(null); setWeekdayFilter(null); }}>{studioText("Clear")}</button>
              </>
            )}
          </div>
          <span className="muted" style={{ fontSize: 11 }}>{studioText("Journal entries: ")}{(stats?.journal_entries || []).length}
          </span>
        </div>
        <div className="scroll-box" style={{ maxHeight: 240 }}>
          <table className="grid">
            <thead>
              <tr><th>#</th><th>{studioText("Mode")}</th><th>{studioText("Side")}</th><th>{studioText("Session")}</th><th>{studioText("Entry")}</th><th>{studioText("Exit")}</th><th>{studioText("Qty")}</th><th>{studioText("PnL")}</th><th>R</th><th>{studioText("Reason")}</th><th style={{ textAlign: "right" }}>{studioText("Chart")}</th></tr>
            </thead>
            <tbody>
              {filteredTrades.length ? (
                filteredTrades.slice().reverse().slice(currentPage * 100, (currentPage + 1) * 100).map((t: any) => (
                  <tr key={t.trade_id}>
                    <td>{t.trade_id}</td>
                    <td>{t.mode}</td>
                    <td><span className={`badge ${t.side === "long" ? "b-ok" : "b-bad"}`}>{String(t.side).toUpperCase()}</span></td>
                    <td className="muted">{tradeSession(t.exit_time)}</td>
                    <td>{t.entry_price}</td>
                    <td>{t.exit_price}</td>
                    <td>{t.qty}</td>
                    <td className={Number(t.pnl_usd) >= 0 ? "pos" : "neg"}>{fmtUsd(t.pnl_usd)}</td>
                    <td className={Number(t.r_multiple) >= 0 ? "pos" : "neg"}>{t.r_multiple}R</td>
                    <td>{t.exit_reason}</td>
                    <td style={{ textAlign: "right" }}>
                      {onInspectTrade && (
                        <button className="btn btn-sec btn-sm" onClick={() => onInspectTrade(t)}>{studioText("View")}</button>
                      )}
                    </td>
                  </tr>
                ))
              ) : (
                <tr><td colSpan={11} className="muted" style={{ textAlign: "center", padding: 14 }}>{studioText("No trades recorded yet.")}</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
