import { studioNumberLocale } from "../i18n";
import { studioText } from "../i18n";
import React from "react";

export interface ContextMenuProps {
  x: number;
  y: number;
  symbol: string;
  price: number;
  qty: number;
  onClose: () => void;
  onResetView: () => void;
  onCopyPrice: () => void;
  onAddAlert: () => void;
  onBuyLimit: () => void;
  onSellStop: () => void;
  onAddOrder: () => void;
  onOpenObjectTree: () => void;
  onSaveTemplate: () => void;
  onRemoveDrawings: () => void;
  onRemoveIndicators: () => void;
  onOpenSettings: () => void;
}

export const ChartContextMenu: React.FC<ContextMenuProps> = ({
  x,
  y,
  symbol,
  price,
  qty,
  onClose,
  onResetView,
  onCopyPrice,
  onAddAlert,
  onBuyLimit,
  onSellStop,
  onAddOrder,
  onOpenObjectTree,
  onSaveTemplate,
  onRemoveDrawings,
  onRemoveIndicators,
  onOpenSettings,
}) => {
  const formatted = price.toLocaleString(studioNumberLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const left = Math.min(x, window.innerWidth - 260);
  const top = Math.min(y, window.innerHeight - 360);

  const act = (fn: () => void) => {
    fn();
    onClose();
  };

  return (
    <div
      className="ctx-menu"
      style={{ left: `${Math.max(8, left)}px`, top: `${Math.max(8, top)}px` }}
      onMouseDown={(e) => e.stopPropagation()}
      id="tv-context-menu"
    >
      <div className="ctx-item" onClick={() => act(onResetView)}>
        <span>{studioText("Reset chart view")}</span>
        <span className="ctx-k">{studioText("Alt + R")}</span>
      </div>
      <div className="ctx-sep" />
      <div className="ctx-item" onClick={() => act(onCopyPrice)}>
        <span>{studioText("Copy price ")}{formatted}</span>
      </div>
      <div className="ctx-sep" />
      <div className="ctx-item" onClick={() => act(onAddAlert)}>
        <span>{studioText("Add alert on ")}{symbol}{studioText(" at ")}{formatted}...</span>
        <span className="ctx-k">{studioText("Alt + A")}</span>
      </div>
      <div className="ctx-item" onClick={() => act(onBuyLimit)}>
        <span>{studioText("Buy ")}{qty} {symbol} @ {formatted}{studioText(" limit")}</span>
        <span className="ctx-k">{studioText("Alt+Shift+B")}</span>
      </div>
      <div className="ctx-item" onClick={() => act(onSellStop)}>
        <span>{studioText("Sell ")}{qty} {symbol} @ {formatted}{studioText(" stop")}</span>
      </div>
      <div className="ctx-item" onClick={() => act(onAddOrder)}>
        <span>{studioText("Add order on ")}{symbol}{studioText(" at ")}{formatted}...</span>
        <span className="ctx-k">{studioText("Shift + T")}</span>
      </div>
      <div className="ctx-sep" />
      <div className="ctx-item" onClick={() => act(onOpenObjectTree)}>
        <span>{studioText("Object tree")}</span>
      </div>
      <div className="ctx-item" onClick={() => act(onSaveTemplate)}>
        <span>{studioText("Save chart template")}</span>
      </div>
      <div className="ctx-sep" />
      <div className="ctx-item" onClick={() => act(onRemoveDrawings)}>
        <span>{studioText("Remove all drawings")}</span>
      </div>
      <div className="ctx-item" onClick={() => act(onRemoveIndicators)}>
        <span>{studioText("Remove all indicators")}</span>
      </div>
      <div className="ctx-sep" />
      <div className="ctx-item" onClick={() => act(onOpenSettings)}>
        <span>{studioText("Settings...")}</span>
        <span className="ctx-k">{studioText("Ctrl + ,")}</span>
      </div>
    </div>
  );
};
