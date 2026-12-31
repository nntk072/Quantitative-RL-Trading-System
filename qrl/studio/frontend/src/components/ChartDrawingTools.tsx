import React, { useEffect, useRef, useState } from "react";
import { studioText } from "../i18n";

const tools = [
  { id: "cursor", name: "Cursor", path: "M5 3l13 11-7 1-3 6z" },
  { id: "straightLine", name: "Trend", path: "M5 19L19 5M3 19a2 2 0 1 0 4 0 2 2 0 0 0-4 0m14-14a2 2 0 1 0 4 0 2 2 0 0 0-4 0" },
  { id: "horizontalStraightLine", name: "H-Line", path: "M3 12h18M10 10h4v4h-4z" },
  { id: "qrlRect", name: "Rect", path: "M5 5h14v14H5zM3 3h4v4H3zM17 17h4v4h-4z" },
  { id: "fibonacciLine", name: "Fib", path: "M3 5h18M3 10h13M3 14h16M3 19h11" },
  { id: "qrlLongPos", name: "Long R:R", path: "M4 13h16M12 12V3m-4 4 4-4 4 4M5 17h14v4H5z" },
  { id: "qrlShortPos", name: "Short R:R", path: "M4 11h16M12 12v9m-4-4 4 4 4-4M5 3h14v4H5z" },
  { id: "qrlRuler", name: "Ruler", path: "M3 16 16 3l5 5L8 21zM8 13l3 3m1-7 3 3m1-7 3 3" },
] as const;
type ToolId = typeof tools[number]["id"];
const defaults: ToolId[] = ["straightLine", "horizontalStraightLine", "qrlRect", "fibonacciLine"];
const key = "qrl_studio_draw_favorites_v1";
const icon = (path: string) => <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={path} /></svg>;

/** Drawing rail and movable toolbar for the user's pinned tools. */
export function ChartDrawingTools({ active, magnet, onSelect, onMagnet, onUndo, onClear }: {
  active: string; magnet: boolean; onSelect: (id: string) => void; onMagnet: () => void;
  onUndo: () => void; onClear: () => void;
}) {
  const [favorites, setFavorites] = useState<ToolId[]>(() => {
    try { const saved = JSON.parse(localStorage.getItem(key) || "null");
      return Array.isArray(saved) ? saved.filter((v): v is ToolId => tools.some(t => t.id === v && v !== "cursor")) : defaults;
    } catch { return defaults; }
  });
  const [menu, setMenu] = useState(false);
  const [shown, setShown] = useState(true);
  const [position, setPosition] = useState({ x: 54, y: 48 });
  const body = useRef<HTMLDivElement>(null);
  const bar = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; left: number; top: number } | null>(null);
  useEffect(() => {
    if (!menu) return;
    const close = (e: PointerEvent) => { if (!body.current?.contains(e.target as Node)) setMenu(false); };
    const keydown = (e: KeyboardEvent) => { if (e.key === "Escape") setMenu(false); };
    window.addEventListener("pointerdown", close); window.addEventListener("keydown", keydown);
    return () => { window.removeEventListener("pointerdown", close); window.removeEventListener("keydown", keydown); };
  }, [menu]);
  const pin = (id: ToolId) => {
    const next = favorites.includes(id) ? favorites.filter(t => t !== id) : [...favorites, id];
    setFavorites(next); try { localStorage.setItem(key, JSON.stringify(next)); } catch { /* storage unavailable */ }
  };
  const toolButton = (tool: typeof tools[number]) => <button key={tool.id} className={active === tool.id ? "active" : ""}
    aria-label={studioText(tool.name)} title={studioText(tool.name)} onClick={() => onSelect(tool.id)}>{icon(tool.path)}</button>;
  return <div ref={body} className="drawing-controls">
    <aside className="drawing-rail" aria-label={studioText("Favorite drawing tools")}>
      {tools.map(toolButton)}
      <button className={menu ? "active" : ""} title={studioText("Favorite drawing tools")} aria-label={studioText("Favorite drawing tools")} aria-expanded={menu} onClick={() => setMenu(v => !v)}>{icon("m12 3 2.8 5.7 6.2.9-4.5 4.4 1.1 6.2L12 17.3l-5.6 2.9 1.1-6.2L3 9.6l6.2-.9z")}</button>
      <span className="drawing-rail-divider" />
      <button className={magnet ? "active" : ""} title={studioText("Magnet")} aria-label={studioText("Magnet")} onClick={onMagnet}>{icon("M5 4v9a7 7 0 0 0 14 0V4h-5v9a2 2 0 0 1-4 0V4zM5 8h5m4 0h5")}</button>
      <button title={studioText("Undo")} aria-label={studioText("Undo")} onClick={onUndo}>{icon("M9 5 3 11l6 6M4 11h10a6 6 0 0 1 6 6")}</button>
      <button title={studioText("Clear")} aria-label={studioText("Clear")} onClick={onClear}>{icon("M4 7h16M9 7V4h6v3M7 7l1 14h8l1-14M10 10v8m4-8v8")}</button>
    </aside>
    {menu && <div className="drawing-favorites-menu"><b>{studioText("Favorite drawing tools")}</b>
      {tools.filter(t => t.id !== "cursor").map(tool => <div key={tool.id}>
        {toolButton(tool)}<span>{studioText(tool.name)}</span><button aria-label={`${studioText(favorites.includes(tool.id) ? "Unpin" : "Pin")} ${studioText(tool.name)}`}
          onClick={() => pin(tool.id)}>{favorites.includes(tool.id) ? "★" : "☆"}</button>
      </div>)}
      <button onClick={() => { setShown(v => !v); setMenu(false); }}>{studioText(shown ? "Hide favorite drawing tools" : "Show favorite drawing tools")}</button>
    </div>}
    {shown && favorites.length > 0 && <div ref={bar} className="drawing-favorites-bar" style={{ left: position.x, top: position.y }}>
      <button className="drawing-grip" aria-label={studioText("Drag panel")} title={studioText("Drag panel")}
        onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); drag.current = { x: e.clientX, y: e.clientY, left: position.x, top: position.y }; }}
        onPointerMove={e => {
          if (!drag.current || !body.current || !bar.current) return;
          const maxX = Math.max(0, body.current.clientWidth - bar.current.offsetWidth);
          const maxY = Math.max(0, body.current.clientHeight - bar.current.offsetHeight);
          setPosition({ x: Math.max(0, Math.min(maxX, drag.current.left + e.clientX - drag.current.x)),
            y: Math.max(0, Math.min(maxY, drag.current.top + e.clientY - drag.current.y)) });
        }} onPointerUp={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }}>⠿</button>
      {tools.filter(t => favorites.includes(t.id)).map(toolButton)}
      <button aria-label={studioText("Hide favorite drawing tools")} onClick={() => setShown(false)}>×</button>
    </div>}
  </div>;
}
