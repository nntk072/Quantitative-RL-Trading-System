import { studioText } from "../i18n";
import React from "react";

interface Props {
  onClose: () => void;
}

const SHORTCUTS: [string, string][] = [
  ["Hold Ctrl / Cmd", "Temporary Strong Magnet snap to candle OHLC extreme / body"],
  ["Ctrl + Mouse Wheel", "Smooth zoom chart candles around cursor (no browser zoom)"],
  ["Alt + R", "Reset / fit chart view"],
  ["Alt + T", "Draw Trendline"],
  ["Alt + H", "Draw Horizontal Line"],
  ["Alt + A", "Create Price Alert at cursor"],
  ["Shift + T", "Quick Order Ticket at cursor price"],
  ["Ctrl + Z", "Undo last drawing overlay"],
  ["Space", "Play / Pause Bar Replay"],
  ["→ (ArrowRight)", "Step Bar Replay forward 1 candle"],
  ["Right Click on Chart", "Open TradingView Context Menu at exact price"],
  ["Escape", "Cancel drawing tool or close active modal"],
  ["?", "Open this Keyboard Shortcuts guide"],
];

export const ShortcutsModal: React.FC<Props> = ({ onClose }) => (
  <div className="tv-modal-backdrop" onClick={onClose}>
    <div className="tv-modal" onClick={(e) => e.stopPropagation()} id="shortcuts-modal">
      <h3 style={{ marginTop: 0, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <span>{studioText("Keyboard & Mouse Interactions")}</span>
        <button className="btn btn-sec btn-sm" onClick={onClose}>
          &times;
        </button>
      </h3>
      <table className="grid">
        <thead>
          <tr>
            <th>{studioText("Shortcut")}</th>
            <th>{studioText("Action")}</th>
          </tr>
        </thead>
        <tbody>
          {SHORTCUTS.map(([k, desc]) => (
            <tr key={k}>
              <td>
                <span className="badge b-info" style={{ fontFamily: "ui-monospace, monospace" }}>
                  {k}
                </span>
              </td>
              <td>{studioText(desc)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  </div>
);
