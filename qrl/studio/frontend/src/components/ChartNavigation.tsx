import React, { useEffect, useState } from "react";
import { apiGet } from "../api";
import { studioNumberLocale, studioText } from "../i18n";

type SymbolResult = { ticker: string; name: string; exchange: string; market: string; source: string };
const groups: [string, string[]][] = [
  ["Seconds", ["S1", "S5", "S15", "S30"]],
  ["Minutes", ["M1", "M3", "M5", "M15", "M30"]],
  ["Hours", ["H1", "H2", "H4"]],
  ["Days", ["D1", "W1", "MN1", "Y1"]],
];
const supported: Record<string, string[]> = {
  yfinance: ["M1", "M5", "M15", "M30", "H1", "D1", "W1", "MN1"],
  binance: ["S1", "S5", "S15", "S30", "M1", "M3", "M5", "M15", "M30", "H1", "H2", "H4", "D1", "W1", "MN1"],
};
export const intervalLabel = (tf: string): string => {
  const match = /^([SMHWDY])(\d+)$/.exec(tf);
  return tf === "MN1" ? "1M" : match ? `${match[2]}${match[1].toLowerCase()}` : tf;
};

export function ChartNavigation({ symbol, source, timeframe, date, dateRequest, onSymbol, onInterval, onDate }: {
  symbol: string; source: string; timeframe: string; date: string; dateRequest: number;
  onSymbol: (ticker: string, source: string) => void; onInterval: (tf: string) => void; onDate: (date: string) => void;
}) {
  const [dialog, setDialog] = useState<"symbol" | "interval" | "date" | null>(null);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<SymbolResult[]>([]);
  const [searchState, setSearchState] = useState<"loading" | "ready" | "error">("ready");
  const [market, setMarket] = useState("All");
  const [favorites, setFavorites] = useState<string[]>(() => {
    try { const saved = JSON.parse(localStorage.getItem("qrl_interval_favorites") || "null");
      return Array.isArray(saved) && saved.every(x => typeof x === "string") ? saved : ["M1", "M5", "M15", "H1", "H4", "D1"]; }
    catch { return ["M1", "M5", "M15", "H1", "H4", "D1"]; }
  });
  const [editing, setEditing] = useState(false);
  const today = new Date().toISOString().slice(0, 10);
  const [selectedDate, setSelectedDate] = useState(today);
  const [month, setMonth] = useState(today.slice(0, 7));
  const allowed = source === "local_csv" ? [timeframe] : supported[source] || groups.flatMap(([, items]) => items);
  useEffect(() => {
    if (dialog !== "symbol") return;
    let active = true;
    setSearchState("loading");
    const timer = window.setTimeout(() => {
      apiGet<{ symbols: SymbolResult[] }>(`/api/symbols/search?q=${encodeURIComponent(query)}`)
        .then(d => { if (active) { setResults((d.symbols || []).filter(s => ["yfinance", "binance"].includes(s.source))); setSearchState("ready"); } })
        .catch(() => { if (active) setSearchState("error"); });
    }, 120);
    return () => { active = false; window.clearTimeout(timer); };
  }, [dialog, query]);
  useEffect(() => {
    if (!dialog) return;
    const close = (e: KeyboardEvent) => { if (e.key === "Escape") setDialog(null); };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [dialog]);
  const toggleFavorite = (tf: string) => {
    const next = favorites.includes(tf) ? favorites.filter(x => x !== tf) : [...favorites, tf];
    setFavorites(next);
    try { localStorage.setItem("qrl_interval_favorites", JSON.stringify(next)); } catch { /* storage unavailable */ }
  };
  useEffect(() => {
    if (dateRequest) { const d = date || today; setSelectedDate(d); setMonth(d.slice(0, 7)); setDialog("date"); }
  }, [dateRequest]);
  const [year, monthNumber] = month.split("-").map(Number);
  const first = (new Date(Date.UTC(year, monthNumber - 1, 1)).getUTCDay() + 6) % 7;
  const days = new Date(Date.UTC(year, monthNumber, 0)).getUTCDate();
  const shiftMonth = (delta: number) => {
    const d = new Date(Date.UTC(year, monthNumber - 1 + delta, 1));
    setMonth(d.toISOString().slice(0, 7));
  };
  const changeMonth = (y: number, m: number) => setMonth(`${y}-${String(m).padStart(2, "0")}`);
  const months = Array.from({ length: 12 }, (_, i) => new Intl.DateTimeFormat(studioNumberLocale(), { month: "long", timeZone: "UTC" }).format(new Date(Date.UTC(2020, i, 1))));
  return <>
    <div className="chart-navigation" aria-label={studioText("Chart navigation")}>
      <button className="chart-nav-symbol" onClick={() => { setQuery(""); setMarket("All"); setDialog("symbol"); }} title={studioText("Search symbols")}>{symbol} <span>⌕</span></button>
      <div className="chart-nav-intervals">{favorites.filter(tf => allowed.includes(tf)).map(tf =>
        <button key={tf} className={tf === timeframe ? "selected" : ""} onClick={() => onInterval(tf)}>{intervalLabel(tf)}</button>)}
        <button aria-label={studioText("Chart interval")} onClick={() => { setQuery(""); setEditing(false); setDialog("interval"); }}>⌄</button>
      </div>
      {date && <button onClick={() => onDate("")}>{studioText("Latest")}</button>}
    </div>
    {dialog && <div className="chart-nav-backdrop" onMouseDown={() => setDialog(null)}><section role="dialog" aria-modal="true" aria-label={studioText(dialog === "symbol" ? "Search symbols" : dialog === "interval" ? "Chart interval" : "Go to date")} className="chart-nav-dialog" onMouseDown={e => e.stopPropagation()}>
      <header><strong>{studioText(dialog === "symbol" ? "Search symbols" : dialog === "interval" ? "Chart interval" : "Go to date")}</strong><button aria-label={studioText("Close")} onClick={() => setDialog(null)}>×</button></header>
      {dialog === "symbol" && <>
        <input autoFocus value={query} placeholder={studioText("Search symbols")} onChange={e => setQuery(e.target.value)} />
        <div className="chart-nav-categories">{["All", "Indices", "Futures", "Stocks", "Forex", "Crypto"].map(m => <button key={m} className={market === m ? "selected" : ""} onClick={() => setMarket(m)}>{studioText(m)}</button>)}</div>
        <div className="chart-nav-results">{searchState === "loading" ? studioText("Loading market data") : searchState === "error" ? studioText("Source refresh failed") : results.filter(s => market === "All" || ({ Indices: "index", Futures: "futures", Stocks: "stocks", Forex: "forex", Crypto: "crypto" } as Record<string, string>)[market] === s.market).map(s =>
          <button key={`${s.source}:${s.ticker}`} onClick={() => { setDialog(null); onSymbol(s.ticker, s.source); }}><b>{s.ticker}</b><span>{s.name}</span><small>{s.exchange}</small></button>)}
          {searchState === "ready" && !results.length && studioText("No matching symbols")}</div>
      </>}
      {dialog === "interval" && <>
        <input autoFocus placeholder={studioText("Search intervals")} value={query} onChange={e => setQuery(e.target.value)} />
        <button onClick={() => setEditing(v => !v)}>{studioText(editing ? "Done" : "Edit favorites")}</button>
        {groups.map(([group, items]) => <div className="chart-nav-group" key={group}><small>{studioText(group)}</small><div>{items.filter(tf => allowed.includes(tf) && (!query || `${tf} ${intervalLabel(tf)}`.toLowerCase().includes(query.toLowerCase()))).map(tf =>
          <span key={tf}><button className={timeframe === tf ? "selected" : ""} onClick={() => { onInterval(tf); setDialog(null); }}>{intervalLabel(tf)}</button>
          {editing && <button aria-label={studioText("Edit favorites")} onClick={() => toggleFavorite(tf)}>{favorites.includes(tf) ? "★" : "☆"}</button>}</span>)}</div></div>)}
        <small>{studioText("Tick and range intervals require a tick feed")}</small>
      </>}
      {dialog === "date" && <>
        <div className="chart-nav-calendar-head"><button aria-label={studioText("Previous month")} onClick={() => shiftMonth(-1)}>‹</button>
          <select aria-label={studioText("Month")} value={monthNumber} onChange={e => changeMonth(year, Number(e.target.value))}>{months.map((m, i) => <option key={i} value={i + 1}>{m}</option>)}</select>
          <select aria-label={studioText("Year")} value={year} onChange={e => changeMonth(Number(e.target.value), monthNumber)}>{Array.from({ length: Number(today.slice(0, 4)) - 1899 }, (_, i) => 1900 + i).map(y => <option key={y}>{y}</option>)}</select>
          <button aria-label={studioText("Next month")} onClick={() => shiftMonth(1)}>›</button></div>
        <div className="chart-nav-calendar">{["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"].map(d => <small key={d}>{studioText(d)}</small>)}
          {Array.from({ length: first }, (_, i) => <span key={`empty${i}`} />)}
          {Array.from({ length: days }, (_, i) => { const d = `${month}-${String(i + 1).padStart(2, "0")}`; return <button key={d} disabled={d > today} className={d === selectedDate ? "selected" : ""} onClick={() => setSelectedDate(d)}>{i + 1}</button>; })}</div>
        <footer><span>{selectedDate}</span><button onClick={() => { onDate(selectedDate); setDialog(null); }}>{studioText("Go to date")}</button></footer>
      </>}
    </section></div>}
  </>;
}
