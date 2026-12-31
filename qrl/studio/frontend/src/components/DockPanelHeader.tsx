import React, { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { studioText } from "../i18n";
import { PanelWindowControls } from "./PanelWindowControls";

export type PanelPlacement = "left" | "right" | "top" | "bottom" | "float";

const placements: { value: PanelPlacement; label: Parameters<typeof studioText>[0] }[] = [
  { value: "left", label: "Dock left" }, { value: "right", label: "Dock right" },
  { value: "top", label: "Dock top" }, { value: "bottom", label: "Dock bottom" },
  { value: "float", label: "Float panel" },
];

/** Panel controls shared by docked and floating workspace panels. */
export function DockPanelHeader({ name, execution, onPlace, onDrag, windowControls }: {
  name: string; execution: boolean; onPlace: (place: PanelPlacement) => void;
  onDrag: (active: boolean) => void;
  windowControls: { maximized: boolean; onMinimize: () => void; onMaximize: () => void; onClose: () => void };
}) {
  const [menu, setMenu] = useState<{ left: number; top: number } | null>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const popup = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; active: boolean } | null>(null);
  useEffect(() => {
    if (!menu) return;
    popup.current?.querySelector("button")?.focus();
    const close = (e: PointerEvent) => {
      if (!popup.current?.contains(e.target as Node) && !trigger.current?.contains(e.target as Node)) setMenu(null);
    };
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") { setMenu(null); trigger.current?.focus(); }
    };
    const dismiss = () => setMenu(null);
    window.addEventListener("pointerdown", close);
    window.addEventListener("keydown", key);
    window.addEventListener("resize", dismiss);
    return () => { window.removeEventListener("pointerdown", close); window.removeEventListener("keydown", key); window.removeEventListener("resize", dismiss); };
  }, [menu]);
  const openMenu = () => {
    if (menu) { setMenu(null); return; }
    const rect = trigger.current!.getBoundingClientRect();
    const width = 196, height = 220;
    setMenu({ left: Math.max(4, Math.min(rect.right - width, window.innerWidth - width - 4)),
      top: rect.bottom + height < window.innerHeight ? rect.bottom + 4 : Math.max(4, rect.top - height) });
  };
  return <header className="execution-placement"
    title={studioText("Drag panel")}
    onPointerDown={e => {
      if ((e.target as HTMLElement).closest("button") || e.button !== 0) return;
      drag.current = { x: e.clientX, y: e.clientY, active: false };
      e.currentTarget.setPointerCapture(e.pointerId);
    }}
    onPointerMove={e => {
      if (!drag.current) return;
      if (!drag.current.active && Math.hypot(e.clientX - drag.current.x, e.clientY - drag.current.y) > 6) {
        drag.current.active = true; setMenu(null); onDrag(true);
      }
    }}
    onPointerUp={e => {
      if (!drag.current) return;
      const active = drag.current.active;
      drag.current = null;
      if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
      if (active) {
        const target = document.elementFromPoint(e.clientX, e.clientY)?.closest<HTMLElement>("[data-placement]");
        onPlace((target?.dataset.placement as PanelPlacement | undefined) || "float"); onDrag(false);
      }
    }}
    onPointerCancel={() => { if (drag.current?.active) onDrag(false); drag.current = null; }}>
    <strong>{studioText(name)}</strong>
    <button ref={trigger} className="panel-menu-trigger" aria-label={studioText("Panel options")}
      aria-haspopup="menu" aria-expanded={Boolean(menu)} onClick={openMenu}>⋯</button>
    <PanelWindowControls {...windowControls} />
    {menu && createPortal(<div ref={popup} className="panel-options-menu" role="menu" style={menu}>
      {placements.map(({ value, label }) => <button key={value} role="menuitem" onClick={() => {
        setMenu(null); onPlace(value);
      }}>{studioText(value === "float" && execution ? "Undock order ticket" : label)}</button>)}
    </div>, document.body)}
  </header>;
}
