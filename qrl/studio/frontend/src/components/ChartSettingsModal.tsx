import { studioText } from "../i18n";
import React, { useState } from "react";

export type SettingsSection =
  | "symbol"
  | "status"
  | "scales"
  | "canvas"
  | "trading"
  | "events";

export interface ChartSettings {
  // Symbol
  candleType: "candle_solid" | "candle_stroke" | "candle_up_stroke" | "candle_down_stroke" | "ohlc" | "area";
  upColor: string;
  downColor: string;
  borderUpColor: string;
  borderDownColor: string;
  wickUpColor: string;
  wickDownColor: string;
  timezone: string;
  pricePrecision: number;
  // Status line
  showSymbol: boolean;
  showSource: boolean;
  showOhlc: boolean;
  showBarChange: boolean;
  showVolume: boolean;
  showIndicatorValues: boolean;
  showBuySellButtons: boolean;
  // Scales & Lines
  showCountdown: boolean;
  priceScaleMode: "normal" | "percentage" | "log";
  priceScalePosition: "right" | "left";
  showHighLowMarks: boolean;
  showLastPriceLine: boolean;
  crosshairStyle: "dashed" | "solid" | "hidden";
  // Canvas
  backgroundColor: string;
  gridVertShow: boolean;
  gridVertColor: string;
  gridVertDashed: boolean;
  gridHorizShow: boolean;
  gridHorizColor: string;
  gridHorizDashed: boolean;
  crosshairColor: string;
  axisTextColor: string;
  axisFontSize: number;
  watermarkShow: boolean;
  watermarkText: string;
  watermarkOpacity: number;
  // Trading
  showPositionsOnChart: boolean;
  showExecutions: boolean;
  instantOrderPlacement: boolean;
  pnlDisplayMode: "money_ticks" | "money" | "ticks" | "points" | "percent";
  tickSize: number;
  pointValue: number;
  // Alerts & Events
  showAlertLines: boolean;
  alertSound: boolean;
  showNewsMarkers: boolean;
  showSessionBreaks: boolean;
}

export const DEFAULT_CHART_SETTINGS: ChartSettings = {
  candleType: "candle_solid",
  upColor: "#26a69a",
  downColor: "#ef5350",
  borderUpColor: "#26a69a",
  borderDownColor: "#ef5350",
  wickUpColor: "#26a69a",
  wickDownColor: "#ef5350",
  timezone: "UTC",
  pricePrecision: 2,
  showSymbol: true,
  showSource: true,
  showOhlc: true,
  showBarChange: true,
  showVolume: true,
  showIndicatorValues: true,
  showBuySellButtons: true,
  showCountdown: true,
  priceScaleMode: "normal",
  priceScalePosition: "right",
  showHighLowMarks: true,
  showLastPriceLine: true,
  crosshairStyle: "dashed",
  backgroundColor: "#131722",
  gridVertShow: true,
  gridVertColor: "#2a2e39",
  gridVertDashed: true,
  gridHorizShow: true,
  gridHorizColor: "#2a2e39",
  gridHorizDashed: true,
  crosshairColor: "#787b86",
  axisTextColor: "#94a3b8",
  axisFontSize: 11,
  watermarkShow: true,
  watermarkText: "QRL Studio",
  watermarkOpacity: 0.08,
  showPositionsOnChart: true,
  showExecutions: true,
  instantOrderPlacement: false,
  pnlDisplayMode: "money_ticks",
  tickSize: 0.25,
  pointValue: 1,
  showAlertLines: true,
  alertSound: true,
  showNewsMarkers: true,
  showSessionBreaks: false,
};

export const SETTINGS_PRESETS: Record<string, Partial<ChartSettings>> = {
  "TradingView Dark": {
    ...DEFAULT_CHART_SETTINGS,
  },
  "TradingView Light": {
    backgroundColor: "#ffffff",
    gridVertColor: "#e2e8f0",
    gridHorizColor: "#e2e8f0",
    axisTextColor: "#334155",
    crosshairColor: "#64748b",
    upColor: "#089981",
    downColor: "#f23645",
    borderUpColor: "#089981",
    borderDownColor: "#f23645",
    wickUpColor: "#089981",
    wickDownColor: "#f23645",
  },
  "QRL Obsidian": {
    backgroundColor: "#0b0f19",
    gridVertColor: "#1e293b",
    gridHorizColor: "#1e293b",
    upColor: "#22c55e",
    downColor: "#f43f5e",
    borderUpColor: "#22c55e",
    borderDownColor: "#f43f5e",
    wickUpColor: "#4ade80",
    wickDownColor: "#fb7185",
    axisTextColor: "#cbd5e1",
  },
  "High Contrast": {
    backgroundColor: "#000000",
    gridVertColor: "#333333",
    gridHorizColor: "#333333",
    upColor: "#00e676",
    downColor: "#ff1744",
    borderUpColor: "#00e676",
    borderDownColor: "#ff1744",
    wickUpColor: "#00e676",
    wickDownColor: "#ff1744",
    axisTextColor: "#ffffff",
    axisFontSize: 12,
  },
};

export function applyChartSettingsToApi(
  api: any,
  settings: ChartSettings,
  theme: "dark" | "light"
): void {
  if (!api) return;
  const isLight = theme === "light";
  const gridVertColor =
    isLight && settings.gridVertColor === DEFAULT_CHART_SETTINGS.gridVertColor
      ? "#e5e7eb"
      : settings.gridVertColor;
  const gridHorizColor =
    isLight && settings.gridHorizColor === DEFAULT_CHART_SETTINGS.gridHorizColor
      ? "#e5e7eb"
      : settings.gridHorizColor;
  const axisTextColor =
    isLight && settings.axisTextColor === DEFAULT_CHART_SETTINGS.axisTextColor
      ? "#475569"
      : settings.axisTextColor;
  const crosshairColor =
    isLight && settings.crosshairColor === DEFAULT_CHART_SETTINGS.crosshairColor
      ? "#94a3b8"
      : settings.crosshairColor;
  const gridStyle = (show: boolean, color: string, dashed: boolean) => ({
    show,
    size: 1,
    color,
    style: dashed ? "dashed" : "solid",
    dashedValue: [3, 3],
  });
  const chShow = settings.crosshairStyle !== "hidden";
  const chLineStyle = settings.crosshairStyle === "solid" ? "solid" : "dashed";
  try {
    if (typeof api.setStyles === "function") {
      api.setStyles({
        grid: {
          show: settings.gridVertShow || settings.gridHorizShow,
          horizontal: gridStyle(settings.gridHorizShow, gridHorizColor, settings.gridHorizDashed),
          vertical: gridStyle(settings.gridVertShow, gridVertColor, settings.gridVertDashed),
        },
        candle: {
          type: settings.candleType,
          bar: {
            upColor: settings.upColor,
            downColor: settings.downColor,
            noChangeColor: "#888888",
            upBorderColor: settings.borderUpColor,
            downBorderColor: settings.borderDownColor,
            noChangeBorderColor: "#888888",
            upWickColor: settings.wickUpColor,
            downWickColor: settings.wickDownColor,
            noChangeWickColor: "#888888",
          },
          priceMark: {
            show: true,
            high: { show: settings.showHighLowMarks, color: axisTextColor },
            low: { show: settings.showHighLowMarks, color: axisTextColor },
            last: {
              show: true,
              upColor: settings.upColor,
              downColor: settings.downColor,
              noChangeColor: "#888888",
              line: { show: settings.showLastPriceLine, style: "dashed", dashedValue: [4, 4], size: 1 },
            },
          },
          tooltip: {
            showRule: "none",
            showType: "standard",
          },
        },
        indicator: {
          tooltip: {
            showRule: settings.showIndicatorValues ? "always" : "none",
          },
        },
        xAxis: {
          tickText: { color: axisTextColor, size: settings.axisFontSize },
        },
        yAxis: {
          position: settings.priceScalePosition,
          type: settings.priceScaleMode,
          tickText: { color: axisTextColor, size: settings.axisFontSize },
        },
        crosshair: {
          show: chShow,
          horizontal: {
            show: chShow,
            line: { show: chShow, style: chLineStyle, color: crosshairColor, dashedValue: [4, 2] },
          },
          vertical: {
            show: chShow,
            line: { show: chShow, style: chLineStyle, color: crosshairColor, dashedValue: [4, 2] },
          },
        },
      });
    }
    if (typeof api.getIndicatorByPaneId === "function") {
      const panes = api.getIndicatorByPaneId();
      const volumePanes: string[] = [];
      if (panes instanceof Map) {
        for (const [paneId, indicators] of panes) {
          if (indicators instanceof Map && indicators.has("VOL")) volumePanes.push(paneId);
        }
      }
      if (!settings.showVolume) {
        for (const paneId of volumePanes) api.removeIndicator(paneId, "VOL");
      } else if (!volumePanes.length && typeof api.createIndicator === "function") {
        api.createIndicator("VOL", false, { id: "qrl_volume_pane" });
      }
    }
    if (typeof api.setTimezone === "function") {
      api.setTimezone(settings.timezone);
    }
    if (typeof api.setPriceVolumePrecision === "function") {
      api.setPriceVolumePrecision(settings.pricePrecision, 2);
    }
  } catch {
    // ignore unsupported style keys across minor KLineChart versions
  }
}

interface Props {
  settings: ChartSettings;
  savedTemplates: { name: string; payload: any }[];
  onApply: (next: ChartSettings) => void;
  onPreview: (next: ChartSettings) => void;
  onSaveTemplate: (name: string, next: ChartSettings) => void;
  onClose: () => void;
}

const SECTIONS: { key: SettingsSection; label: string }[] = [
  { key: "symbol", label: "Symbol" },
  { key: "status", label: "Status line" },
  { key: "scales", label: "Scales & Lines" },
  { key: "canvas", label: "Canvas" },
  { key: "trading", label: "Trading" },
  { key: "events", label: "Alerts & Events" },
];

const SECTION_KEYS: Record<SettingsSection, (keyof ChartSettings)[]> = {
  symbol: ["candleType", "upColor", "downColor", "borderUpColor", "borderDownColor", "wickUpColor", "wickDownColor", "timezone", "pricePrecision"],
  status: ["showSymbol", "showSource", "showOhlc", "showBarChange", "showVolume", "showIndicatorValues", "showBuySellButtons"],
  scales: ["showCountdown", "priceScaleMode", "priceScalePosition", "showHighLowMarks", "showLastPriceLine", "crosshairStyle"],
  canvas: ["backgroundColor", "gridVertShow", "gridVertColor", "gridVertDashed", "gridHorizShow", "gridHorizColor", "gridHorizDashed", "crosshairColor", "axisTextColor", "axisFontSize", "watermarkShow", "watermarkText", "watermarkOpacity"],
  trading: ["showBuySellButtons", "showPositionsOnChart", "showExecutions", "instantOrderPlacement", "pnlDisplayMode", "tickSize", "pointValue"],
  events: ["showAlertLines", "alertSound", "showNewsMarkers", "showSessionBreaks"],
};

export const ChartSettingsModal: React.FC<Props> = ({
  settings,
  savedTemplates,
  onApply,
  onPreview,
  onSaveTemplate,
  onClose,
}) => {
  const [section, setSection] = useState<SettingsSection>("symbol");
  const [draft, setDraft] = useState<ChartSettings>({ ...settings });
  const [tplName, setTplName] = useState("My Chart Style");

  const set = <K extends keyof ChartSettings>(key: K, value: ChartSettings[K]) => {
    const next = { ...draft, [key]: value };
    setDraft(next);
    onPreview(next);
  };

  const applyPreset = (name: string) => {
    const builtIn = SETTINGS_PRESETS[name];
    if (builtIn) {
      const next = { ...draft, ...builtIn };
      setDraft(next);
      onPreview(next);
      return;
    }
    const found = savedTemplates.find((t) => t.name === name);
    if (found?.payload?.chartSettings) {
      const next = { ...draft, ...found.payload.chartSettings };
      setDraft(next);
      onPreview(next);
    }
  };

  const cancel = () => {
    onPreview(settings);
    onClose();
  };

  return (
    <div className="tv-modal-backdrop" onMouseDown={cancel} id="chart-settings-modal">
      <div className="tv-modal tv-settings-modal" onMouseDown={(e) => e.stopPropagation()}>
        <div className="tv-settings-head">
          <b>{studioText("Chart settings")}</b>
          <button className="btn btn-sec btn-sm" onClick={cancel} aria-label={studioText("Close chart settings")}>
            &times;
          </button>
        </div>

        <div className="tv-settings-body">
          <aside className="tv-settings-nav">
            {SECTIONS.map((s) => (
              <button
                key={s.key}
                className={`tv-settings-nav-item ${section === s.key ? "active" : ""}`}
                onClick={() => setSection(s.key)}
              >
                {studioText(s.label)}
              </button>
            ))}
          </aside>

          <div className="tv-settings-content">
            {section === "symbol" && (
              <div className="tv-set-group">
                <div className="tv-set-row">
                  <label>{studioText("Candle type")}</label>
                  <select value={draft.candleType} onChange={(e) => set("candleType", e.target.value as any)}>
                    <option value="candle_solid">{studioText("Candles (Solid)")}</option>
                    <option value="candle_stroke">{studioText("Hollow Candles")}</option>
                    <option value="candle_up_stroke">{studioText("Up Hollow / Down Solid")}</option>
                    <option value="candle_down_stroke">{studioText("Up Solid / Down Hollow")}</option>
                    <option value="ohlc">{studioText("OHLC Bars")}</option>
                    <option value="area">{studioText("Area / Line")}</option>
                  </select>
                </div>
                <div className="tv-set-row">
                  <label>{studioText("Body (Up / Down)")}</label>
                  <div className="tv-color-pair">
                    <input type="color" value={draft.upColor} onChange={(e) => set("upColor", e.target.value)} />
                    <input type="color" value={draft.downColor} onChange={(e) => set("downColor", e.target.value)} />
                  </div>
                </div>
                <div className="tv-set-row">
                  <label>{studioText("Border (Up / Down)")}</label>
                  <div className="tv-color-pair">
                    <input type="color" value={draft.borderUpColor} onChange={(e) => set("borderUpColor", e.target.value)} />
                    <input type="color" value={draft.borderDownColor} onChange={(e) => set("borderDownColor", e.target.value)} />
                  </div>
                </div>
                <div className="tv-set-row">
                  <label>{studioText("Wick (Up / Down)")}</label>
                  <div className="tv-color-pair">
                    <input type="color" value={draft.wickUpColor} onChange={(e) => set("wickUpColor", e.target.value)} />
                    <input type="color" value={draft.wickDownColor} onChange={(e) => set("wickDownColor", e.target.value)} />
                  </div>
                </div>
                <div className="tv-set-row">
                  <label>{studioText("Timezone")}</label>
                  <select value={draft.timezone} onChange={(e) => set("timezone", e.target.value)}>
                    <option value="UTC">{studioText("UTC")}</option>
                    <option value="America/New_York">{studioText("New York (ET)")}</option>
                    <option value="Europe/London">{studioText("London (GMT/BST)")}</option>
                    <option value="Europe/Helsinki">{studioText("Helsinki (EET/EEST)")}</option>
                    <option value="Asia/Ho_Chi_Minh">{studioText("Ho Chi Minh (ICT)")}</option>
                  </select>
                </div>
                <div className="tv-set-row">
                  <label>{studioText("Price precision")}</label>
                  <input
                    type="number"
                    min={0}
                    max={5}
                    value={draft.pricePrecision}
                    onChange={(e) => set("pricePrecision", Math.max(0, Math.min(5, Number(e.target.value))))}
                    style={{ width: 64 }}
                  />
                </div>
              </div>
            )}

            {section === "status" && (
              <div className="tv-set-group">
                <label className="tv-check-row"><input type="checkbox" checked={draft.showSymbol} onChange={(e) => set("showSymbol", e.target.checked)} />{studioText(" Symbol")}</label>
                <label className="tv-check-row"><input type="checkbox" checked={draft.showSource} onChange={(e) => set("showSource", e.target.checked)} />{studioText(" Source")}</label>
                <label className="tv-check-row"><input type="checkbox" checked={draft.showOhlc} onChange={(e) => set("showOhlc", e.target.checked)} />{studioText(" OHLC values")}</label>
                <label className="tv-check-row"><input type="checkbox" checked={draft.showBarChange} onChange={(e) => set("showBarChange", e.target.checked)} />{studioText(" Bar change values")}</label>
                <label className="tv-check-row"><input type="checkbox" checked={draft.showVolume} onChange={(e) => set("showVolume", e.target.checked)} />{studioText(" Volume pane and readout")}</label>
                <label className="tv-check-row"><input type="checkbox" checked={draft.showIndicatorValues} onChange={(e) => set("showIndicatorValues", e.target.checked)} />{studioText(" Indicator titles & values")}</label>
                <label className="tv-check-row"><input type="checkbox" checked={draft.showBuySellButtons} onChange={(e) => set("showBuySellButtons", e.target.checked)} />{studioText(" Quick Buy / Sell buttons")}</label>
              </div>
            )}

            {section === "scales" && (
              <div className="tv-set-group">
                <label className="tv-check-row">
                  <input type="checkbox" checked={draft.showCountdown} onChange={(e) => set("showCountdown", e.target.checked)} />
                  <b>{studioText("Countdown to bar close")}</b>
                </label>
                <div className="tv-set-row">
                  <label>{studioText("Price scale mode")}</label>
                  <select value={draft.priceScaleMode} onChange={(e) => set("priceScaleMode", e.target.value as any)}>
                    <option value="normal">{studioText("Normal")}</option>
                    <option value="percentage">{studioText("Percentage (%)")}</option>
                    <option value="log">{studioText("Logarithmic")}</option>
                  </select>
                </div>
                <div className="tv-set-row">
                  <label>{studioText("Price scale side")}</label>
                  <select value={draft.priceScalePosition} onChange={(e) => set("priceScalePosition", e.target.value as any)}>
                    <option value="right">{studioText("Right")}</option>
                    <option value="left">{studioText("Left")}</option>
                  </select>
                </div>
                <label className="tv-check-row"><input type="checkbox" checked={draft.showHighLowMarks} onChange={(e) => set("showHighLowMarks", e.target.checked)} />{studioText(" High / Low price labels")}</label>
                <label className="tv-check-row"><input type="checkbox" checked={draft.showLastPriceLine} onChange={(e) => set("showLastPriceLine", e.target.checked)} />{studioText(" Last price dashed line")}</label>
                <div className="tv-set-row">
                  <label>{studioText("Crosshair style")}</label>
                  <select value={draft.crosshairStyle} onChange={(e) => set("crosshairStyle", e.target.value as any)}>
                    <option value="dashed">{studioText("Dashed")}</option>
                    <option value="solid">{studioText("Solid")}</option>
                    <option value="hidden">{studioText("Hidden")}</option>
                  </select>
                </div>
              </div>
            )}

            {section === "canvas" && (
              <div className="tv-set-group">
                <div className="tv-set-row">
                  <label>{studioText("Background color")}</label>
                  <input type="color" value={draft.backgroundColor} onChange={(e) => set("backgroundColor", e.target.value)} />
                </div>
                <div className="tv-set-row">
                  <label className="tv-inline-check">
                    <input type="checkbox" checked={draft.gridVertShow} onChange={(e) => set("gridVertShow", e.target.checked)} />{studioText(" Vertical grid")}</label>
                  <div className="tv-color-pair">
                    <input type="color" value={draft.gridVertColor} onChange={(e) => set("gridVertColor", e.target.value)} />
                    <label className="muted"><input type="checkbox" checked={draft.gridVertDashed} onChange={(e) => set("gridVertDashed", e.target.checked)} />{studioText(" Dashed")}</label>
                  </div>
                </div>
                <div className="tv-set-row">
                  <label className="tv-inline-check">
                    <input type="checkbox" checked={draft.gridHorizShow} onChange={(e) => set("gridHorizShow", e.target.checked)} />{studioText(" Horizontal grid")}</label>
                  <div className="tv-color-pair">
                    <input type="color" value={draft.gridHorizColor} onChange={(e) => set("gridHorizColor", e.target.value)} />
                    <label className="muted"><input type="checkbox" checked={draft.gridHorizDashed} onChange={(e) => set("gridHorizDashed", e.target.checked)} />{studioText(" Dashed")}</label>
                  </div>
                </div>
                <div className="tv-set-row">
                  <label>{studioText("Crosshair color")}</label>
                  <input type="color" value={draft.crosshairColor} onChange={(e) => set("crosshairColor", e.target.value)} />
                </div>
                <div className="tv-set-row">
                  <label>{studioText("Axis text color & size")}</label>
                  <div className="tv-color-pair">
                    <input type="color" value={draft.axisTextColor} onChange={(e) => set("axisTextColor", e.target.value)} />
                    <input type="number" min={9} max={16} value={draft.axisFontSize} onChange={(e) => set("axisFontSize", Number(e.target.value))} style={{ width: 52 }} />
                  </div>
                </div>
                <div className="tv-set-row">
                  <label className="tv-inline-check">
                    <input type="checkbox" checked={draft.watermarkShow} onChange={(e) => set("watermarkShow", e.target.checked)} />{studioText(" Watermark")}</label>
                  <input value={draft.watermarkText} onChange={(e) => set("watermarkText", e.target.value)} style={{ width: 130 }} />
                </div>
                <div className="tv-set-row">
                  <label>{studioText("Watermark opacity (")}{Math.round(draft.watermarkOpacity * 100)}%)</label>
                  <input type="range" min={0.02} max={0.35} step={0.01} value={draft.watermarkOpacity} onChange={(e) => set("watermarkOpacity", Number(e.target.value))} />
                </div>
              </div>
            )}

            {section === "trading" && (
              <div className="tv-set-group">
                <label className="tv-check-row"><input type="checkbox" checked={draft.showBuySellButtons} onChange={(e) => set("showBuySellButtons", e.target.checked)} />{studioText(" Show Buy / Sell buttons on chart")}</label>
                <label className="tv-check-row"><input type="checkbox" checked={draft.showPositionsOnChart} onChange={(e) => set("showPositionsOnChart", e.target.checked)} />{studioText(" Positions & orders on chart")}</label>
                <label className="tv-check-row"><input type="checkbox" checked={draft.showExecutions} onChange={(e) => set("showExecutions", e.target.checked)} />{studioText(" Execution arrows")}</label>
                <label className="tv-check-row"><input type="checkbox" checked={draft.instantOrderPlacement} onChange={(e) => set("instantOrderPlacement", e.target.checked)} />{studioText(" Instant order placement (skip confirm)")}</label>
                <div className="tv-set-row" style={{ marginTop: 6 }}>
                  <label>{studioText("TP / SL / Position display")}</label>
                  <select
                    id="select-pnl-display-mode"
                    value={draft.pnlDisplayMode}
                    onChange={(e) => set("pnlDisplayMode", e.target.value as any)}
                  >
                    <option value="money_ticks">{studioText("Money + Ticks ($ & t)")}</option>
                    <option value="money">{studioText("Money ($)")}</option>
                    <option value="ticks">{studioText("Ticks (t)")}</option>
                    <option value="points">{studioText("Points (pts)")}</option>
                    <option value="percent">{studioText("Percentage (%)")}</option>
                  </select>
                </div>
                <p className="muted">{studioText("Paper sizing uses the active account settings.")}</p>
              </div>
            )}

            {section === "events" && (
              <div className="tv-set-group">
                <label className="tv-check-row"><input type="checkbox" checked={draft.showAlertLines} onChange={(e) => set("showAlertLines", e.target.checked)} />{studioText(" Alert lines on chart")}</label>
                <label className="tv-check-row"><input type="checkbox" checked={draft.alertSound} onChange={(e) => set("alertSound", e.target.checked)} />{studioText(" Play sound chime on alert trigger")}</label>
                <label className="tv-check-row"><input type="checkbox" checked={draft.showNewsMarkers} onChange={(e) => set("showNewsMarkers", e.target.checked)} />{studioText(" High-impact news markers")}</label>
                <label className="tv-check-row"><input type="checkbox" checked={draft.showSessionBreaks} onChange={(e) => set("showSessionBreaks", e.target.checked)} />{studioText(" Session break lines")}</label>
              </div>
            )}
          </div>
        </div>

        <div className="tv-settings-foot">
          <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
            <select defaultValue="" onChange={(e) => e.target.value && applyPreset(e.target.value)} style={{ padding: "4px 6px" }}>
              <option value="">{studioText("Template...")}</option>
              {Object.keys(SETTINGS_PRESETS).map((k) => (
                <option key={k} value={k}>{k}</option>
              ))}
              {savedTemplates.map((t) => (
                <option key={t.name} value={t.name}>★ {t.name}</option>
              ))}
            </select>
            <input value={tplName} onChange={(e) => setTplName(e.target.value)} style={{ width: 112, padding: "4px 6px" }} />
            <button className="btn btn-sec btn-sm" onClick={() => onSaveTemplate(tplName, draft)}>{studioText("Save")}</button>
            <button
              className="btn btn-sec btn-sm"
              onClick={() => {
                const defaults = Object.fromEntries(SECTION_KEYS[section].map(key => [key, DEFAULT_CHART_SETTINGS[key]]));
                const next = { ...draft, ...defaults };
                setDraft(next);
                onPreview(next);
              }}
            >{studioText("Reset group")}</button>
            <button
              className="btn btn-sec btn-sm"
              onClick={() => {
                setDraft({ ...DEFAULT_CHART_SETTINGS });
                onPreview({ ...DEFAULT_CHART_SETTINGS });
              }}
            >{studioText("Reset all")}</button>
          </div>
          <div style={{ display: "flex", gap: 6 }}>
            <button
              className="btn btn-sec btn-sm"
              onClick={() => {
                cancel();
              }}
            >{studioText("Cancel")}</button>
            <button
              className="btn btn-sm"
              onClick={() => {
                onApply(draft);
                onClose();
              }}
            >{studioText("Apply")}</button>
          </div>
        </div>
      </div>
    </div>
  );
};
