import React, { useEffect, useState } from "react";
import { studioText } from "../i18n";

const products = [
  { key: "watchlist", name: "Watchlist", path: "M4 5h16M4 10h16M4 15h10M4 20h8" },
  { key: "copilot", name: "AI Copilot", path: "M12 2c1 6 4 9 10 10-6 1-9 4-10 10-1-6-4-9-10-10 6-1 9-4 10-10Z" },
  { key: "alerts", name: "Alerts", path: "M6 17h12l-2-3V9a4 4 0 0 0-8 0v5l-2 3Zm4 3h4M12 3v2" },
  { key: "news", name: "News", path: "M4 5h16v14H4zM7 9h10M7 13h10M7 16h6" },
  { key: "exec_deck", name: "Execution", path: "M3 8h18M3 16h18M8 5v6M16 13v6" },
  { key: "order_ticket", name: "Order Ticket", path: "M6 3h12v18l-3-2-3 2-3-2-3 2zM9 8h6M9 12h6" },
  { key: "dom", name: "DOM", path: "M4 5h16M4 10h10M10 15h10M4 20h16" },
  { key: "tester", name: "Strategy Tester", path: "M4 19V5M4 19h16M7 15l4-5 4 3 5-7" },
  { key: "builder", name: "Strategy Builder", path: "M4 6h6v5H4zM14 13h6v5h-6zM10 8h5v5" },
  { key: "object_tree", name: "Object Tree", path: "m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5" },
  { key: "data_window", name: "Data Window", path: "M4 4h16v16H4zM4 9h16M10 9v11" },
  { key: "ledger", name: "Trade Ledger & Journal", path: "M6 3h12v18H6zM9 8h6M9 12h6M9 16h4" },
  { key: "script_editor", name: "Script Editor", path: "m8 7-5 5 5 5m8-10 5 5-5 5m-2-14-4 18" },
  { key: "copy_trader", name: "Copy Trader", path: "M8 8h12v12H8zM4 16V4h12" },
];
const storageKey = "qrl_studio_pinned_products_v1";

export function StudioProductRail({ onOpen, active }: { onOpen: (key: string, name: string) => void; active: string[] }) {
  const [menu, setMenu] = useState(false);
  const [pins, setPins] = useState<string[]>(() => {
    try { const saved = JSON.parse(localStorage.getItem(storageKey) || "null");
      return Array.isArray(saved) && saved.every(k => typeof k === "string") ? saved.filter(k => products.some(p => p.key === k)) : ["watchlist", "alerts", "exec_deck", "tester"]; }
    catch { return ["watchlist", "alerts", "exec_deck", "tester"]; }
  });
  useEffect(() => {
    if (!menu) return;
    const close = (e: KeyboardEvent) => { if (e.key === "Escape") setMenu(false); };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [menu]);
  const toggle = (key: string) => {
    const next = pins.includes(key) ? pins.filter(p => p !== key) : [...pins, key];
    setPins(next);
    try { localStorage.setItem(storageKey, JSON.stringify(next)); } catch { /* storage unavailable */ }
  };
  const icon = (path: string) => <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={path} /></svg>;
  return <aside className="studio-product-rail" aria-label={studioText("Products")}>
    {!active.includes("chart") && <button title={studioText("Open chart")} aria-label={studioText("Open chart")}
      onClick={() => onOpen("chart", "Chart")}>{icon("M3 19V5M3 19h18M7 15l4-5 4 3 6-8")}</button>}
    {pins.map(key => { const p = products.find(item => item.key === key); return p && <button key={key} className={active.includes(key) ? "active" : ""} aria-pressed={active.includes(key)} title={studioText(p.name)} aria-label={studioText(p.name)} onClick={() => { setMenu(false); onOpen(p.key, p.name); }}>{icon(p.path)}</button>; })}
    <button className={menu ? "active" : ""} title={studioText("Products")} aria-label={studioText("Products")} aria-expanded={menu} onClick={() => setMenu(v => !v)}>{icon("M4 4h4v4H4zM10 4h4v4h-4zM16 4h4v4h-4zM4 10h4v4H4zM10 10h4v4h-4zM16 10h4v4h-4zM4 16h4v4H4zM10 16h4v4h-4zM16 16h4v4h-4z")}</button>
    {menu && <div className="studio-products-menu"><small>{studioText("Products")}</small>{products.map(p => <div key={p.key} className="studio-product-row">
      <button onClick={() => { setMenu(false); onOpen(p.key, p.name); }}>{icon(p.path)}<span>{studioText(p.name)}</span></button>
      <button className="studio-pin" aria-label={studioText(pins.includes(p.key) ? "Unpin" : "Pin")} aria-pressed={pins.includes(p.key)} onClick={() => toggle(p.key)}>{pins.includes(p.key) ? "★" : "☆"}</button>
    </div>)}</div>}
  </aside>;
}
