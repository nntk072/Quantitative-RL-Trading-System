import React from "react";
import { studioText } from "../i18n";

export function PanelWindowControls({ maximized, onMinimize, onMaximize, onClose }: {
  maximized: boolean; onMinimize: () => void; onMaximize: () => void; onClose: () => void;
}) {
  const controls = [
    { name: "Minimize", path: "M5 16h14", action: onMinimize },
    { name: maximized ? "Restore" : "Maximize", path: maximized ? "M8 5h11v11H8zM5 8v11h11" : "M5 5h14v14H5z", action: onMaximize },
    { name: "Close", path: "M6 6l12 12M18 6 6 18", action: onClose },
  ];
  return <div className="panel-window-controls">{controls.map(c => <button key={c.name}
    aria-label={studioText(c.name)} title={studioText(c.name)} onClick={c.action}>
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true"><path d={c.path} /></svg>
  </button>)}</div>;
}
