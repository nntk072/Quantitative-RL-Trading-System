import React, { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { studioText } from "../i18n";

const studies = [
  ["EMA", "Exponential Moving Average"], ["SMA", "Simple Moving Average"],
  ["VOL", "Volume"], ["RSI", "Relative Strength Index"], ["MACD", "Moving Average Convergence Divergence"],
] as const;
const favoriteKey = "qrl_studio_indicator_favorites_v1";

/** Search, add and favorite the studies supported by the chart. */
export function IndicatorPicker({ selected, onToggle, onClose, onStrategy }: {
  selected: string[]; onToggle: (name: string) => void; onClose: () => void; onStrategy: () => void;
}) {
  const [query, setQuery] = useState("");
  const [tab, setTab] = useState<"Technical indicators" | "Favorites" | "Strategies">("Technical indicators");
  const [favorites, setFavorites] = useState<string[]>(() => {
    try { const saved = JSON.parse(localStorage.getItem(favoriteKey) || "null");
      return Array.isArray(saved) ? saved.filter(v => typeof v === "string") : ["EMA", "SMA", "VOL"];
    } catch { return ["EMA", "SMA", "VOL"]; }
  });
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") closeRef.current(); };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  const pin = (name: string) => {
    const next = favorites.includes(name) ? favorites.filter(n => n !== name) : [...favorites, name];
    setFavorites(next); try { localStorage.setItem(favoriteKey, JSON.stringify(next)); } catch { /* storage unavailable */ }
  };
  return createPortal(<div className="chart-nav-backdrop" onMouseDown={onClose}>
    <section role="dialog" aria-modal="true" aria-label={studioText("Indicators")} className="chart-nav-dialog indicator-picker"
      onMouseDown={e => e.stopPropagation()}>
      <header><strong>{studioText("Indicators")}</strong><button aria-label={studioText("Close")} onClick={onClose}>×</button></header>
      <input autoFocus placeholder={studioText("Search indicators")} value={query} onChange={e => setQuery(e.target.value)} />
      <div className="indicator-picker-tabs">{(["Technical indicators", "Favorites", "Strategies"] as const).map(t =>
        <button key={t} className={tab === t ? "selected" : ""} onClick={() => setTab(t)}>{studioText(t)}</button>)}</div>
      <div className="indicator-picker-list">
        {tab === "Strategies" ? <button onClick={onStrategy}>{studioText("Strategy Builder")}</button> :
          studies.filter(([id, name]) => (tab !== "Favorites" || favorites.includes(id)) &&
            `${id} ${name} ${studioText(name)}`.toLowerCase().includes(query.toLowerCase())).map(([id, name]) =>
            <div key={id}><button className="indicator-add" onClick={() => onToggle(id)} aria-pressed={selected.includes(id)}>
              <b>{id}</b><span>{studioText(name)}</span><i>{selected.includes(id) ? "✓" : "+"}</i>
            </button><button aria-label={`${studioText(favorites.includes(id) ? "Unpin" : "Pin")} ${id}`}
              onClick={() => pin(id)}>{favorites.includes(id) ? "★" : "☆"}</button></div>)}
      </div>
    </section>
  </div>, document.body);
}
