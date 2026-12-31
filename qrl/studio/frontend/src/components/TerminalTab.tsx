import { studioNumberLocale } from "../i18n";
import type { StudioLanguage } from "../i18n";
import { chartLocale } from "../chart/chartLocales";
import { studioText } from "../i18n";
import React, { useEffect, useRef, useState } from "react";
import { Actions, DockLocation, Layout, Model, Rect, type TabNode } from "flexlayout-react";
import * as klinecharts from "klinecharts";
import { KLineChartPro } from "@klinecharts/pro";
import { apiGet, apiPost, playAlertChime } from "../api";
import { chartMarkers, statusValues } from "../chart/content";
import { ChartFrameBatch } from "../chart/frameBatch";
import { barsInRange, chartRanges, rangeStartMs, rangeTimeframe, type ChartRange } from "../chart/ranges";
import { disposeChartWidget, requireChartLifecycle } from "../chart/widgetLifecycle";
import { paperOrderTicket, chartOrderScope, samePriceTick, isPriceOnTick, snapPrice, tickPrecision } from "../chart/ticket";
import { utcStreamBounds, createChartClock, remainingSeconds, updateChartClock, type ChartClock } from "../chart/clock";
import { buildLayoutPreset, PANEL_CATALOG, type LayoutPresetKey } from "../chart/layouts";
import { drawingScope, nextChartGroup, updateChartLink, type ChartGroup, type ChartLink, type ChartLinks } from "../chart/groups";
import {
  applyMagnetModeToAll,
  registerQrlChartExtensions,
  setPositionFillCallback,
  startOverlayWithMagnet,
} from "../chart/overlays";
import { ChartContextMenu } from "./ChartContextMenu";
import {
  applyChartSettingsToApi,
  ChartSettingsModal,
  DEFAULT_CHART_SETTINGS,
  type ChartSettings,
} from "./ChartSettingsModal";
import { CopyTraderPanel } from "./CopyTraderPanel";
import { DiskBrowserPanel } from "./DiskBrowserPanel";
import { VirtualTableBody } from "./VirtualTableBody";
import { ScriptEditorPanel } from "./ScriptEditorPanel";
import { ShortcutsModal } from "./ShortcutsModal";
import { StrategyBuilderTab } from "./StrategyBuilderTab";
import { WatchlistPanel } from "./WatchlistPanel";
import { ChartNavigation } from "./ChartNavigation";
import { ChartDrawingTools } from "./ChartDrawingTools";
import { IndicatorPicker } from "./IndicatorPicker";
import { BracketField } from "./BracketField";
import { ChartOrderDraft } from "./ChartOrderDraft";
import { ChartPriceCountdown } from "./ChartPriceCountdown";
import { StudioProductRail } from "./StudioProductRail";
import { DockPanelHeader, type PanelPlacement } from "./DockPanelHeader";
import { PanelWindowControls } from "./PanelWindowControls";
import { type PlatformSettings, playStudioSound } from "../settings/platformSettings";

// Yahoo FX quotes use additional decimal places, including three for JPY pairs.
function marketPricePrecision(ticker: string): number {
  return ticker.toUpperCase().endsWith("=X") ? (ticker.toUpperCase().includes("JPY") ? 3 : 5) : 2;
}

interface Props {
  visible: boolean;
  recoveryWorkspace?: boolean;
  theme: "dark" | "light";
  features: any[];
  pendingPlotFeature: any | null;
  onClearPlotFeature: () => void;
  copilotCheckpoint: string | null;
  onClearCopilotCheckpoint: () => void;
  pendingLocalCsv?: { filePath: string; symbol: string } | null;
  onClearPendingLocalCsv?: () => void;
  inspectTrade?: any | null;
  onClearInspectTrade?: () => void;
  onOpenStats?: () => void;
  privacyMode?: boolean;
  platformSettings?: PlatformSettings;
  pendingStrategyResult?: any | null;
  onClearPendingStrategyResult?: () => void;
  onAccountMutated?: () => void;
  onCopyStatusChanged?: () => void;
  accountSwitchNonce?: number;
  onOpenSettings?: () => void;
  onSwitchAccount?: (accountId: string) => Promise<void>;
  onSymbolChange: (symbol: string, timeframe: string, source: string) => void;
  onToast: (msg: string, level?: string) => void;
}

const TF_TO_PERIOD: Record<string, any> = {
  S1: { multiplier: 1, timespan: "second", text: "1s" },
  S5: { multiplier: 5, timespan: "second", text: "5s" },
  S15: { multiplier: 15, timespan: "second", text: "15s" },
  S30: { multiplier: 30, timespan: "second", text: "30s" },
  M1: { multiplier: 1, timespan: "minute", text: "1m" },
  M3: { multiplier: 3, timespan: "minute", text: "3m" },
  M5: { multiplier: 5, timespan: "minute", text: "5m" },
  M15: { multiplier: 15, timespan: "minute", text: "15m" },
  M30: { multiplier: 30, timespan: "minute", text: "30m" },
  H1: { multiplier: 1, timespan: "hour", text: "1H" },
  H2: { multiplier: 2, timespan: "hour", text: "2H" },
  H4: { multiplier: 4, timespan: "hour", text: "4H" },
  D1: { multiplier: 1, timespan: "day", text: "1D" },
  W1: { multiplier: 1, timespan: "week", text: "1W" },
  MN1: { multiplier: 1, timespan: "month", text: "1M" },
  Y1: { multiplier: 1, timespan: "year", text: "1Y" },
};

type ChartSelection = { source: string; symbol: string; timeframe: string; file_path?: string; limit?: number; end_date?: string; paper?: boolean };
const CHART_SELECTION_KEY = "qrl_studio_chart_selection_v2";

function readChartSelection(): ChartSelection {
  const fallback = { source: "yfinance", symbol: "^NDX", timeframe: "M15" };
  try {
    const saved = JSON.parse(localStorage.getItem(CHART_SELECTION_KEY) ||
      localStorage.getItem("qrl_studio_chart_selection_v1") || "null");
    if (saved?.source === "demo") return fallback;
    if (!saved || !["demo", "binance", "yfinance", "local_csv"].includes(saved.source)
      || typeof saved.symbol !== "string" || !saved.symbol.trim() || saved.symbol.length > 100
      || !Object.hasOwn(TF_TO_PERIOD, saved.timeframe)
      || (saved.source === "local_csv" && (typeof saved.file_path !== "string" || !saved.file_path))) {
      return fallback;
    }
    return { source: saved.source, symbol: saved.symbol, timeframe: saved.timeframe,
      file_path: saved.source === "local_csv" ? saved.file_path : undefined,
      end_date: /^\d{4}-\d{2}-\d{2}$/.test(saved.end_date || "") ? saved.end_date : undefined,
      paper: saved.paper === true,
      limit: Number.isInteger(saved.limit) && saved.limit >= 20 && saved.limit <= 2000 ? saved.limit : undefined };
  } catch {
    return fallback;
  }
}

function saveChartSelection(selection: ChartSelection): void {
  try {
    localStorage.setItem(CHART_SELECTION_KEY, JSON.stringify(selection));
  } catch {
    // Chart loading remains available when browser storage is disabled.
  }
}

const KLINE_BAR_PERIODS = [
  TF_TO_PERIOD.M1,
  TF_TO_PERIOD.M5,
  TF_TO_PERIOD.M15,
  TF_TO_PERIOD.M30,
  TF_TO_PERIOD.H1,
  TF_TO_PERIOD.H4,
  TF_TO_PERIOD.D1,
];

function toKlineBars(candles: any[]) {
  return candles.map((c) => ({
    timestamp: Number(c.time) * 1000,
    open: Number(c.open),
    high: Number(c.high),
    low: Number(c.low),
    close: Number(c.close),
    volume: Number(c.volume || 0),
  }));
}

interface SavedDrawing {
  id?: string;
  name: string;
  points: { timestamp?: number; value?: number }[];
}

function drawingsStorageKey(sym: string): string {
  return `qrl_studio_drawings_${sym.trim().toUpperCase()}`;
}

const TF_TO_SECONDS: Record<string, number> = {
  S1: 1,
  S5: 5,
  S15: 15,
  S30: 30,
  M1: 60,
  M5: 300,
  M15: 900,
  M30: 1800,
  H1: 3600,
  H2: 7200,
  H4: 14400,
  D1: 86400,
  W1: 604800,
  MN1: 2592000,
  Y1: 31536000,
};

function periodToStudioTf(period: any, fallback = "M15"): string {
  if (!period) return fallback;
  const txt = String(period.text || "").trim();
  const match = Object.entries(TF_TO_PERIOD).find(
    ([, p]) => String(p.text).toLowerCase() === txt.toLowerCase()
  );
  if (match) return match[0];
  const m = Number(period.multiplier || 1);
  const ts = String(period.timespan || "").toLowerCase();
  if (ts === "second") return `S${m}`;
  if (ts === "minute") return `M${m}`;
  if (ts === "hour") return `H${m}`;
  if (ts === "day") return "D1";
  if (ts === "week") return "W1";
  if (ts === "month") return "MN1";
  if (ts === "year") return "Y1";
  return fallback;
}

function periodToSeconds(period: any, fallbackTf = "M15"): number {
  const tf = periodToStudioTf(period, fallbackTf);
  return TF_TO_SECONDS[tf] || TF_TO_SECONDS[fallbackTf] || 900;
}

const SETTINGS_STORAGE_KEY = "qrl_studio_chart_settings_v1";
const LAYOUT_STORAGE_KEY = "qrl_studio_flexlayout_v13";
const LEGACY_LAYOUT_STORAGE_KEY = "qrl_studio_flexlayout_v12";
const LINK_COLORS: Record<string, string> = {
  blue: "#2962ff",
  green: "#26a69a",
  orange: "#f59e0b",
  none: "transparent",
};

interface ExtraChartProps {
  initialSymbol: string;
  initialTimeframe: string;
  initialSource: string;
  groupLinks: ChartLinks;
  onLink: (group: ChartGroup, link: ChartLink) => void;
  initialGroup?: ChartGroup;
  initialFile?: string;
  session: string;
  account: string;
  chartId: string;
  language: StudioLanguage;
  theme: "dark" | "light";
}

const ExtraChartPane: React.FC<ExtraChartProps> = ({
  initialSymbol,
  initialTimeframe,
  initialSource,
  groupLinks,
  onLink,
  initialGroup = "A",
  initialFile,
  session,
  account,
  chartId,
  language,
  theme,
}) => {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const loadGenerationRef = useRef(0);
  const kpRef = useRef<any>(null);
  const [sym, setSym] = useState(initialSymbol);
  const [tf, setTf] = useState(initialTimeframe);
  const [src, setSrc] = useState(initialSource);
  const [group, setGroup] = useState<ChartGroup>(initialGroup);
  const fileRef = useRef(initialFile);
  const scopeRef = useRef("");
  const drawingIds = useRef<string[]>([]);
  const [error, setError] = useState("");
  const chartApi = () => kpRef.current?._chartApi?.getChart?.() || kpRef.current?.getChart?.();
  const saveExtraDrawings = () => {
    const api = chartApi();
    if (!api || !scopeRef.current) return;
    const drawings = drawingIds.current.map(id => api.getOverlayById?.(id))
      .filter(Boolean).map((ov: any) => ({ name: ov.name, points: ov.points }));
    try { sessionStorage.setItem(scopeRef.current, JSON.stringify(drawings)); } catch { /* storage unavailable */ }
  };
  const disposeExtra = () => {
    disposeChartWidget(kpRef.current);
    kpRef.current = null;
    drawingIds.current = [];
  };

  const loadExtra = async (s = sym, t = tf, sr = src) => {
    const generation = ++loadGenerationRef.current;
    try {
      const data = await apiPost("/api/chart/preview", { source: sr, symbol: s, timeframe: t, limit: 180, file_path: fileRef.current });
      const loaded = data.candles || [];
      if (!wrapRef.current || generation !== loadGenerationRef.current) return;
      disposeExtra();
      scopeRef.current = drawingScope(session, account, sr, s, t, `${chartId}:${fileRef.current || ""}`);
      wrapRef.current.innerHTML = "";
      kpRef.current = new KLineChartPro({
        container: wrapRef.current,
        symbol: {
          exchange: sr === "binance" ? "BINANCE" : "QRL",
          market: sr === "binance" ? "crypto" : "index",
          name: s,
          shortName: s,
          ticker: s,
          priceCurrency: "",
          type: sr,
          pricePrecision: 2,
          volumePrecision: 2,
        },
        period: TF_TO_PERIOD[t] || TF_TO_PERIOD.M15,
        periods: KLINE_BAR_PERIODS,
        subIndicators: ["VOL"],
        mainIndicators: ["EMA"],
        theme,
        locale: chartLocale(language),
        watermark: "",
        datafeed: {
          searchSymbols: async () => [],
          getHistoryKLineData: async () => toKlineBars(loaded),
          subscribe: () => {},
          unsubscribe: () => {},
        },
      } as any);
      requireChartLifecycle(kpRef.current);
      setError("");
      const api = chartApi();
      if (api?.createOverlay) {
        let saved: any[] = [];
        try { saved = JSON.parse(sessionStorage.getItem(scopeRef.current) || "[]"); } catch { /* invalid draft */ }
        for (const drawing of saved) {
          const id = api.createOverlay({ ...drawing, onPressedMoveEnd: saveExtraDrawings });
          if (typeof id === "string") drawingIds.current.push(id);
        }
      }
    } catch (e: any) {
      if (generation === loadGenerationRef.current) setError(e.message || "Chart feed unavailable");
    }
  };

  useEffect(() => {
    loadExtra();
    const ro = new ResizeObserver(() => {
      kpRef.current?.getChart?.()?.resize?.();
    });
    if (wrapRef.current) ro.observe(wrapRef.current);
    return () => {
      loadGenerationRef.current++;
      ro.disconnect();
      disposeExtra();
    };
  }, []);

  useEffect(() => {
    const link = group === "none" ? undefined : groupLinks[group];
    if (!link || (link.symbol === sym && link.source === src && link.file_path === fileRef.current)) return;
    fileRef.current = link.file_path;
    setSym(link.symbol);
    setSrc(link.source);
    void loadExtra(link.symbol, tf, link.source);
  }, [group, groupLinks]);

  useEffect(() => { kpRef.current?.setLocale?.(chartLocale(language)); }, [language]);

  useEffect(() => {
    kpRef.current?.setTheme?.(theme);
  }, [theme]);

  const publish = () => {
    onLink(group, { symbol: sym, source: src, file_path: fileRef.current });
    void loadExtra(sym, tf, src);
  };

  return (
    <div className="chart-pane-root">
      <div className="extra-chart-bar">
        <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
          <button
            className="link-dot-btn"
            style={{ backgroundColor: LINK_COLORS[({ A: "blue", B: "green", C: "orange", none: "none" } as const)[group]] }}
            onClick={() => setGroup(nextChartGroup(group))}
            title={studioText("Chart group: {0}", [group])}
          />
          <input value={sym} onChange={(e) => setSym(e.target.value)} style={{ width: 82, padding: "2px 5px", fontSize: 11 }} />
          <select value={tf} onChange={(e) => { setTf(e.target.value); loadExtra(sym, e.target.value, src); }} style={{ padding: "2px 4px", fontSize: 11 }}>
            {Object.keys(TF_TO_PERIOD).map((k) => <option key={k} value={k}>{k}</option>)}
          </select>
          <button className="btn btn-sec btn-sm" onClick={publish}>{studioText("Load")}</button>
          <button className="btn btn-sec btn-sm" onClick={() => {
            const id = chartApi()?.createOverlay?.({ name: "straightLine", onDrawEnd: ({ overlay }: any) => {
              if (overlay?.id && !drawingIds.current.includes(overlay.id)) drawingIds.current.push(overlay.id);
              saveExtraDrawings();
            }, onPressedMoveEnd: saveExtraDrawings });
            if (typeof id === "string" && !drawingIds.current.includes(id)) drawingIds.current.push(id);
          }}>{studioText("Line")}</button>
          <button className="btn btn-sec btn-sm" onClick={() => chartApi()?.createIndicator?.("RSI", false)}>{studioText("RSI")}</button>
        </div>
        <span className="muted" style={{ fontSize: 10 }}>{group === "none" ? studioText("Unlinked") : studioText("Group {0}", [group])}</span>
      </div>
      {error && <div role="status">{studioText(error)}</div>}
      <div ref={wrapRef} className="kline-host" style={{ flex: 1, minHeight: 0 }} />
    </div>
  );
};

function fmtCountdown(totalSec: number): string {
  const s = Math.max(0, Math.floor(totalSec));
  const days = Math.floor(s / 86400);
  const hrs = Math.floor((s % 86400) / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const secs = s % 60;
  const pad = (v: number) => String(v).padStart(2, "0");
  if (days > 0) return `${days}d ${pad(hrs)}:${pad(mins)}:${pad(secs)}`;
  return hrs > 0 ? `${pad(hrs)}:${pad(mins)}:${pad(secs)}` : `${pad(mins)}:${pad(secs)}`;
}

function formatClock(tz: string): string {
  try {
    return new Intl.DateTimeFormat(studioNumberLocale(), {
      timeZone: tz,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    }).format(new Date());
  } catch {
    return new Date().toISOString().slice(11, 19);
  }
}

type BorderTabKey = "watchlist" | "order_ticket" | "dom" | "copilot" | "alerts" | "news";

export const TerminalTab: React.FC<Props> = ({
  visible,
  recoveryWorkspace = false,
  theme,
  features,
  pendingPlotFeature,
  onClearPlotFeature,
  copilotCheckpoint,
  onClearCopilotCheckpoint,
  pendingLocalCsv,
  onClearPendingLocalCsv,
  inspectTrade,
  onClearInspectTrade,
  onOpenStats,
  privacyMode = false,
  platformSettings,
  pendingStrategyResult,
  onClearPendingStrategyResult,
  onAccountMutated,
  onCopyStatusChanged,
  accountSwitchNonce = 0,
  onOpenSettings,
  onSwitchAccount,
  onSymbolChange,
  onToast,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const initializedHost = useRef<HTMLDivElement | null>(null);
  const recoveryPreviewRef = useRef(false);
  const previewRef = useRef(false);
  const paperFeedStaleRef = useRef(false);
  const [paperActive, setPaperActive] = useState(false);
  const [executionFeed, setExecutionFeed] = useState<{ source: string; symbol: string; timeframe: string; limit: number; accountId: string } | null>(null);
  const loadedSourceRef = useRef<{ source: string; generation: number } | null>(null);
  const verifiedQuote = useRef<{ accountId: string; symbol: string; price: number; index: number; time: number; timeKind: "open" | "close" } | null>(null);
  const historyScrollRef = useRef<HTMLDivElement | null>(null);
  const host2Ref = useRef<HTMLDivElement | null>(null);
  const eqCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const kpRef = useRef<any>(null);
  const kp2Ref = useRef<any>(null);
  const chartApiRef = useRef<any>(null);
  const chart2ApiRef = useRef<any>(null);
  const orderOverlayIdsRef = useRef<string[]>([]);
  const overlaySyncRef = useRef<() => void>(() => {});
  const [chartOrderDraft, setChartOrderDraft] = useState(false);
  const [dragPanelId, setDragPanelId] = useState<string | null>(null);
  const chartDraftScopeRef = useRef("");
  const replayOverlayIdsRef = useRef<string[]>([]);
  const wsRef = useRef<WebSocket | null>(null);
  const connectStreamRef = useRef<(() => void) | null>(null);
  const lastStreamEventMonoRef = useRef<number | null>(null);
  const [initialChart] = useState(readChartSelection);
  const chartFileRef = useRef<string | undefined>(initialChart.file_path);
  const liveTickCbRef = useRef<((bar: any) => void) | null>(null);
  const customSeriesRef = useRef<Record<number, number | null>>({});
  const overlayStackRef = useRef<string[]>([]);
  const savedDrawingsRef = useRef<SavedDrawing[]>([]);
  const redoDrawingsRef = useRef<SavedDrawing[]>([]);
  const [drawingRevision, setDrawingRevision] = useState(0);
  const [chartSession] = useState(() => {
    try {
      const key = "qrl_studio_chart_session_v2";
      const existing = sessionStorage.getItem(key);
      if (existing) return existing;
      const id = crypto.randomUUID();
      sessionStorage.setItem(key, id);
      return id;
    } catch { return crypto.randomUUID(); }
  });
  const drawingScopeRef = useRef("");
  const replayTimerRef = useRef<number | null>(null);
  const liveTimerRef = useRef<number | null>(null);
  const generationRef = useRef(0);
  const widgetGenerationRef = useRef(0);
  const clockRef = useRef<ChartClock>(createChartClock({ sourceId: "demo", symbol: "US100.cash", timeframe: "M15", generation: 0, mode: "sim" }));
  const candlesRef = useRef<any[]>([]);
  const cursorRef = useRef(0);
  const replayPendingRef = useRef(false);
  const replayGenerationRef = useRef(0);
  const renderTimerRef = useRef<number | null>(null);
  const liveVolCarryRef = useRef<number>(0);

  const extraChartCounterRef = useRef<number>(2);
  const [preset, setPreset] = useState<LayoutPresetKey | "custom">(() => {
    try {
      const saved = sessionStorage.getItem(LAYOUT_STORAGE_KEY) || localStorage.getItem(LEGACY_LAYOUT_STORAGE_KEY);
      if (saved && JSON.parse(saved)?.layout) return "custom";
    } catch { /* invalid or unavailable storage */ }
    return window.innerWidth <= 600 ? "focus" : "topstepx";
  });
  const [layoutRevision, setLayoutRevision] = useState(0);
  const [model, setModel] = useState<Model>(() => {
    try {
      const saved = sessionStorage.getItem(LAYOUT_STORAGE_KEY) || localStorage.getItem(LEGACY_LAYOUT_STORAGE_KEY);
      if (saved) {
        const restored = Model.fromJson(JSON.parse(saved));
        const seen = new Set<string>();
        const duplicates: string[] = [];
        restored.visitNodes(node => {
          if (node.getType() !== "tab") return;
          const tab = node as TabNode;
          const component = tab.getComponent();
          if (!component || ["chart", "chart2", "chart_extra"].includes(component)) return;
          if (seen.has(component)) duplicates.push(tab.getId());
          else seen.add(component);
        });
        duplicates.forEach(id => restored.doAction(Actions.deleteTab(id)));
        sessionStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(restored.toJson()));
        return restored;
      }
    } catch {
      // fall back to default TopstepX preset
    }
    return Model.fromJson(buildLayoutPreset(window.innerWidth <= 600 ? "focus" : "topstepx"));
  });
  const [groupLinks, setGroupLinks] = useState<ChartLinks>({});
  const [primaryGroup, setPrimaryGroup] = useState<ChartGroup>("A");
  const primaryGroupRef = useRef(primaryGroup);
  primaryGroupRef.current = primaryGroup;
  const publishLink = (group: ChartGroup, link: ChartLink) => setGroupLinks(old => updateChartLink(old, group, link));
  const [showReplayBar, setShowReplayBar] = useState(false);
  const [replaySpeed, setReplaySpeed] = useState(1);
  const [selectingReplayBar, setSelectingReplayBar] = useState(false);
  const [showAddMenu, setShowAddMenu] = useState(false);
  const [showShortcuts, setShowShortcuts] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [tickRateMs, setTickRateMs] = useState<number>(100);
  const [ticksReceived, setTicksReceived] = useState<number>(0);
  const [savedChartSettings, setSavedChartSettings] = useState<ChartSettings>(() => {
    try {
      const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
      if (raw) return { ...DEFAULT_CHART_SETTINGS, ...JSON.parse(raw) };
    } catch {
      // ignore storage errors
    }
    return DEFAULT_CHART_SETTINGS;
  });
  const [chartSettings, setChartSettings] = useState(savedChartSettings);
  const [chartReady, setChartReady] = useState(0);
  const commitChartSettings = (next: ChartSettings) => {
    setSavedChartSettings(next);
    setChartSettings(next);
  };
  const [chartClock, setChartClock] = useState<ChartClock>(clockRef.current);
  const [clockText, setClockText] = useState<string>(() => formatClock("UTC"));
  const [liveQuoteOverride, setLiveQuoteOverride] = useState<{
    ticker: string;
    last: number;
    high?: number;
    low?: number;
    volume?: number;
  } | null>(null);

  const [source, setSource] = useState(initialChart.source);
  const [symbol, setSymbol] = useState(initialChart.symbol);
  const [priceUnit, setPriceUnit] = useState<string | null>(null);
  const [timeframe, setTimeframe] = useState(initialChart.timeframe);
  const [chartEndDate, setChartEndDate] = useState(initialChart.end_date || "");
  const [chartError, setChartError] = useState("");
  const [chartLoading, setChartLoading] = useState(false);
  const [showDataPicker, setShowDataPicker] = useState(false);
  const [dataFiles, setDataFiles] = useState<string[]>([]);
  const [symbolInput, setSymbolInput] = useState(initialChart.symbol);
  const [capabilities, setCapabilities] = useState<{
    paper_supported: boolean; demo_supported?: boolean; live_supported: boolean; point_value: number; quantity_step: number | null; tick_size?: number | null;
  } | null>(null);
  const pricePrecision = Math.max(chartSettings.pricePrecision, marketPricePrecision(symbol), tickPrecision(capabilities?.tick_size));
  const [limit, setLimit] = useState(initialChart.limit ?? 250);
  const [chartNeedsReload, setChartNeedsReload] = useState(
    initialChart.source === "binance" || initialChart.source === "yfinance"
  );
  const [candles, setCandles] = useState<any[]>([]);
  const [cursorIdx, setCursorIdx] = useState(0);
  const [liveOn, setLiveOn] = useState(false);
  const [replaying, setReplaying] = useState(false);

  const publishClock = (clock: ChartClock) => {
    clockRef.current = clock;
    setChartClock(clock);
  };
  const stopWriters = () => {
    if (liveTimerRef.current !== null) window.clearInterval(liveTimerRef.current);
    if (replayTimerRef.current !== null) window.clearInterval(replayTimerRef.current);
    if (renderTimerRef.current !== null) window.clearTimeout(renderTimerRef.current);
    liveTimerRef.current = replayTimerRef.current = renderTimerRef.current = null;
    replayGenerationRef.current++;
    setLiveOn(false);
    setReplaying(false);
  };
  const closeStream = () => {
    if (wsRef.current) {
      wsRef.current.onmessage = null;
      wsRef.current.close();
      wsRef.current = null;
    }
    liveTickCbRef.current = null;
    connectStreamRef.current = null;
    lastStreamEventMonoRef.current = null;
  };
  const beginGeneration = (src: string, sym: string, tf: string) => {
    loadedSourceRef.current = null;
    setDom(null);
    setPriceUnit(null);
    stopWriters();
    closeStream();
    setLiveQuoteOverride(null);
    const generation = ++generationRef.current;
    publishClock(createChartClock({
      sourceId: src, symbol: sym, timeframe: tf, generation,
      mode: src === "demo" ? "sim" : src === "binance" || src === "yfinance" ? "stream" : "replay",
    }));
    return generation;
  };
  const installCandles = (loaded: any[], src: string, generation: number) => {
    if (generation !== generationRef.current) return;
    candlesRef.current = loaded;
    setCandles(loaded);
    setChartReady(n => n + 1);
    cursorRef.current = Math.max(0, loaded.length - 1);
    setCursorIdx(cursorRef.current);
    const last = loaded[loaded.length - 1];
    if (!last) return;
    const open = Number(last.time) * 1000;
    const close = last.close_time == null ? null : Number(last.close_time) * 1000;
    const isDemo = src === "demo";
    const now = Date.now();
    const liveBinanceBar = src === "binance" && close !== null && open <= now && now < close && !chartEndDate;
    publishClock(updateChartClock(clockRef.current, {
      generation, sequence: 0, barOpen: Number.isFinite(open) ? open : null,
      barClose: close !== null && Number.isFinite(close) ? close : null,
      asOf: liveBinanceBar ? now : isDemo && Number.isFinite(open) ? open : close,
      closed: !isDemo && !liveBinanceBar && close !== null,
    }));
  };

  const [activeTool, setActiveTool] = useState("cursor");
  const [magnetPinned, setMagnetPinned] = useState(false);
  const [ctrlHeld, setCtrlHeld] = useState(false);
  const magnetActive = magnetPinned || ctrlHeld;

  const [valuation, setValuation] = useState<any>({
    final_equity: 100000,
    net_pnl_usd: 0,
    return_pct: 0,
    max_drawdown_pct: 0,
    sharpe_ratio: 0,
    win_rate_pct: 0,
    profit_factor: 0,
    expectancy_usd: 0,
  });
  const [tearsheet, setTearsheet] = useState<any>(null);
  const [monteCarlo, setMonteCarlo] = useState<any>(null);
  const [equityCurve, setEquityCurve] = useState<number[]>([100000]);
  const [trades, setTrades] = useState<any[]>([]);
  const [openPos, setOpenPos] = useState<any>(null);
  const [pendingOrders, setPendingOrders] = useState<any[]>([]);
  const [account, setAccount] = useState<any>({
    account_name: "Demo $100K Combine",
    account_preset: "100k_combine",
    initial_equity: 100000,
    balance: 100000,
    equity: 100000,
    realized_pnl_usd: 0,
    unrealized_pnl_usd: 0,
    peak_equity: 100000,
    drawdown_usd: 0,
    daily_loss_limit_usd: 2000,
    trailing_max_dd_usd: 3000,
    profit_target_usd: 6000,
    dll_remaining_usd: 2000,
    mll_remaining_usd: 3000,
    target_progress_pct: 0,
    lockout_active: false,
    lockout_reason: "",
    breach_type: "",
    last_price: 0,
  });
  const [showAccountModal, setShowAccountModal] = useState(false);
  const [acctForm, setAcctForm] = useState({
    account_name: "Demo $100K Combine",
    initial_equity: 100000,
    daily_loss_limit_usd: 2000,
    trailing_max_dd_usd: 3000,
    profit_target_usd: 6000,
    lock_on_profit_target: false,
  });
  const [bottomTab, setBottomTab] = useState<"positions" | "orders" | "history" | "account">("positions");
  const [execTab, setExecTab] = useState<"scalp" | "dom" | "order">("order");
  const [indicatorMenu, setIndicatorMenu] = useState(false);
  const [indicators, setIndicators] = useState<string[]>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem("qrl_studio_indicators_v1") || "null");
      return Array.isArray(saved) && saved.every(x => ["EMA", "SMA", "VOL", "RSI", "MACD"].includes(x)) ? saved : ["EMA", "VOL"];
    } catch { return ["EMA", "VOL"]; }
  });
  const indicatorsRef = useRef(indicators);
  indicatorsRef.current = indicators;
  const [dateRequest, setDateRequest] = useState(0);
  const [selectedRange, setSelectedRange] = useState("");
  const pendingRange = useRef<ChartRange | null>(null);
  const capabilityIdentity = useRef("");
  const autoBindAttempt = useRef("");
  const watchlistIntent = useRef<{ symbol: string; source: string; generation: number; kind: "trade" | "alert" } | null>(null);
  const [watchlistIntentRevision, setWatchlistIntentRevision] = useState(0);
  const [modSl, setModSl] = useState<number>(0);
  const [modTp, setModTp] = useState<number>(0);
  const lastTickSyncMsRef = useRef<number>(0);
  const openPosRef = useRef<any>(null);
  const pendingOrdersRef = useRef<any[]>([]);

  const [side, setSide] = useState<"long" | "short">("long");
  const [ordType, setOrdType] = useState<"market" | "limit" | "stop">("market");
  const [entryPrice, setEntryPrice] = useState(21000);
  const [slPrice, setSlPrice] = useState(20900);
  const [tpPrice, setTpPrice] = useState(21200);
  const [qty, setQty] = useState(1);
  const [sizeMode, setSizeMode] = useState<"percent_risk" | "cash_risk" | "notional">("percent_risk");
  const [sizeAmount, setSizeAmount] = useState(1);
  const [autoSize, setAutoSize] = useState(false);
  const [sizePreview, setSizePreview] = useState<any>(null);
  const [commPerUnit, setCommPerUnit] = useState(0);
  const [slippagePts, setSlippagePts] = useState(0);
  const [dom, setDom] = useState<any>(null);
  const [domOrderType, setDomOrderType] = useState<"limit" | "stop">("limit");

  const [alerts, setAlerts] = useState<any[]>([]);
  const [notifications, setNotifications] = useState<any[]>([]);
  const [alertView, setAlertView] = useState<any>(null);
  const [alertObservation, setAlertObservation] = useState<"tick" | "close">("close");
  const [alPrice, setAlPrice] = useState(21000);
  const [alCond, setAlCond] = useState("crosses_above");
  const [alMsg, setAlMsg] = useState("Breakout alert!");
  const [newsEvents, setNewsEvents] = useState<any[]>([]);
  const [templates, setTemplates] = useState<any[]>([]);
  const [tplName, setTplName] = useState("My Layout");

  const [runnerMode, setRunnerMode] = useState<"signal_only" | "paper_auto" | "live_shadow_locked">("signal_only");
  const [runnerStrategy, setRunnerStrategy] = useState("ema_fvg");
  const [testerStrategy, setTesterStrategy] = useState("custom");
  const [strategyDraft, setStrategyDraft] = useState<Record<string, any> | null>(null);
  const [runnerStatus, setRunnerStatus] = useState<any>(null);

  const [ctxMenu, setCtxMenu] = useState<{ x: number; y: number; price: number } | null>(null);
  const [journalNote, setJournalNote] = useState("");
  const [journalTags, setJournalTags] = useState("setup,review");
  const [journalRows, setJournalRows] = useState<any[]>([]);

  const lastPrice = candles[cursorIdx]?.close ?? entryPrice;
  const instrumentTickSize = capabilities?.tick_size ?? null;
  const ticketContext = useRef({ accountId: "", symbol, quote: 0, index: 0, step: null as number | null });
  const ticketRequests = useRef(new Map<string, { id: string; at: number; promise?: Promise<Record<string, any>> }>());
  ticketContext.current.symbol = symbol;
  const quoteSnapshot = verifiedQuote.current;
  const serverQuote = paperActive && quoteSnapshot && quoteSnapshot.accountId === account.account_id &&
    quoteSnapshot.symbol === symbol ? quoteSnapshot : null;
  const orderQuote = serverQuote?.price ?? Number(lastPrice);
  ticketContext.current.quote = candles.length ? orderQuote : 0;
  ticketContext.current.index = serverQuote?.index ?? cursorIdx;
  const sizingKey = JSON.stringify([sizeMode, sizeAmount, ordType, orderQuote, entryPrice, slPrice, side, account.account_id, account.balance, account.equity, paperActive, capabilities?.point_value, capabilities?.quantity_step, source, symbol]);
  const sizingKeyRef = useRef(sizingKey);
  sizingKeyRef.current = sizingKey;

  useEffect(() => {
    if (!autoSize) return;
    setSizePreview(null);
    const requestKey = sizingKey;
    const entry = Number(ordType === "market" ? orderQuote : entryPrice);
    if (!Number.isFinite(entry) || !Number.isFinite(slPrice) || entry <= 0 || slPrice <= 0 ||
      (side === "long" ? slPrice >= entry : slPrice <= entry)) {
      setSizePreview(null);
      return;
    }
    let active = true;
    const timer = window.setTimeout(() => {
      apiPost("/api/trade/size-calc", { mode: sizeMode, amount: sizeAmount, entry_price: entry, stop_price: slPrice, source, symbol })
        .then(r => { if (active && sizingKeyRef.current === requestKey && Number.isFinite(r.qty) && r.qty > 0) {
          setSizePreview({ ...r, inputKey: requestKey }); setQty(r.qty);
        } })
        .catch(() => { if (active) setSizePreview(null); });
    }, 200);
    return () => { active = false; window.clearTimeout(timer); };
  }, [autoSize, sizingKey]);

  function tradePost(path: string, body: Record<string, any> = {}, expectedAccount?: string) {
    if (paperFeedStaleRef.current) return Promise.reject(new Error(studioText("Paper feed is stale. Retry the chart connection.")));
    if (previewRef.current || recoveryPreviewRef.current) {
      return Promise.reject(new Error(studioText("Enable paper trading on the chart first")));
    }
    if ((openPos || pendingOrders.length) && account.instrument_symbol && account.instrument_symbol !== symbol) {
      return Promise.reject(new Error(studioText("Return to the open position chart first")));
    }
    const clock = clockRef.current;
    if (clock.state === "running" && (clock.mode === "sim" || clock.mode === "stream" && !serverQuote)) {
      return Promise.reject(new Error("Paper execution requires a server chart bar. Pause live display or use replay."));
    }
    const actions: Record<string, string> = {
      "/api/trade/pending": "pending", "/api/trade/pending/cancel": "cancel",
      "/api/trade/pending/cancel-all": "cancel_all", "/api/trade/pending/move": "move",
      "/api/trade/brackets": "brackets", "/api/trade/reverse": "reverse",
      "/api/trade/breakeven": "breakeven", "/api/trade/partial-close": "scale",
    };
    const ctx = ticketContext.current;
    if (expectedAccount !== undefined && expectedAccount !== ctx.accountId) return Promise.reject(new Error("Active account changed"));
    if (!ctx.accountId || !ctx.quote) return Promise.reject(new Error("Load an account and current quote"));
    const action = path === "/api/trade/manual" ? (body.action === "close" ? "close" : "open") : actions[path];
    const payload = { ...body, action, account_id: ctx.accountId, symbol: ctx.symbol,
      ...(["close", "reverse", "scale"].includes(action) ? { price: ctx.quote, exit_price: ctx.quote } : {}),
      quote_price: ctx.quote, bar_idx: ctx.index,
      ...(action === "pending" ? { entry_price: body.trigger_price ?? body.entry_price } : {}) };
    const key = JSON.stringify(payload);
    const previous = ticketRequests.current.get(key);
    if (previous?.promise && Date.now() - previous.at < 400) return previous.promise;
    const id = previous && !previous.promise && Date.now() - previous.at < 30000 ? previous.id : crypto.randomUUID();
    const record = { id, at: Date.now(), promise: undefined as Promise<Record<string, any>> | undefined };
    record.promise = apiPost("/api/trade/ticket", { ...payload, request_id: id }).then((result) => {
      if (ticketContext.current.accountId !== payload.account_id) throw new Error("Active account changed");
      return result;
    }).catch((error) => {
      record.promise = undefined;
      throw error;
    });
    ticketRequests.current.set(key, record);
    return record.promise;
  }

  const getChartApi = (kp: any = kpRef.current, host: HTMLDivElement | null = hostRef.current) => {
    const isSecondary = host === host2Ref.current && host !== null;
    const cached = isSecondary ? chart2ApiRef.current : chartApiRef.current;
    if (cached && typeof cached.createOverlay === "function") return cached;
    if (!kp) return null;
    const api = kp.getChart?.() || kp._chartApi?.getChart?.() || kp._chart;
    if (!api || typeof api.createOverlay !== "function") return null;
    if (isSecondary) chart2ApiRef.current = api;
    else chartApiRef.current = api;
    return api;
  };

  const syncOrderOverlays = (pos: any, pendings: any[], priceNow: number, chartSymbol = symbol) => {
    if (account.instrument_symbol && account.instrument_symbol !== chartSymbol) {
      pos = null;
      pendings = [];
    }
    const overlayAccount = ticketContext.current.accountId;
    const api = getChartApi();
    if (!api || typeof api.createOverlay !== "function") return;
    for (const id of orderOverlayIdsRef.current) {
      try {
        api.removeOverlay?.(id);
      } catch {
        // ignore stale overlay ids
      }
    }
    orderOverlayIdsRef.current = [];
    if (!chartSettings.showPositionsOnChart && !chartSettings.showAlertLines) return;
    const baseTs = candles[cursorIdx]?.time
      ? Number(candles[cursorIdx].time) * 1000
      : Date.now();
    const pushLine = (
      price: number,
      color: string,
      opts: {
        label?: string;
        prefix?: string;
        dashed?: boolean;
        locked?: boolean;
        draggable?: boolean;
        entryPrice?: number;
        isLong?: boolean;
        qty?: number;
        onMoveEnd?: (newPrice: number) => void;
      }
    ) => {
      if (!Number.isFinite(price) || price <= 0) return;
      try {
        const prec = pricePrecision;
        const id = api.createOverlay({
          name: "qrlOrderLine",
          lock: Boolean(opts.locked),
          points: [{ timestamp: baseTs, value: Number(price) }],
          extendData: {
            color,
            label: opts.label || "",
            prefix: opts.prefix || "",
            precision: prec,
            dashed: Boolean(opts.dashed),
            draggable: Boolean(opts.draggable),
            entryPrice: opts.entryPrice,
            isLong: opts.isLong,
            qty: opts.qty,
            tickSize: instrumentTickSize,
            pointValue: Number(capabilities?.point_value || account.paper_point_value || 1),
            pnlDisplayMode: chartSettings.pnlDisplayMode,
          },
          onPressedMoveEnd: opts.onMoveEnd
            ? ({ overlay }: any) => {
                const moved = Number(overlay?.points?.[0]?.value);
                if (Number.isFinite(moved) && moved > 0) {
                  opts.onMoveEnd?.(Number(moved.toFixed(prec)));
                }
                return true;
              }
            : undefined,
        });
        if (typeof id === "string") orderOverlayIdsRef.current.push(id);
      } catch {
        // ignore overlay creation errors
      }
    };
    if (chartSettings.showPositionsOnChart && pos) {
      const isLong = String(pos.side).toLowerCase() === "long";
      const ep = Number(pos.entry_price);
      const q = Number(pos.qty || 1);
      const pv = Number(pos.point_value || account.paper_point_value || 1);
      const uPnl = (isLong ? priceNow - ep : ep - priceNow) * q * pv;
      const sign = uPnl >= 0 ? "+$" : "-$";
      const prec = pricePrecision;
      pushLine(ep, isLong ? "#26a69a" : "#ef5350", {
        label: `${isLong ? "LONG" : "SHORT"} ${q} @ ${ep.toFixed(prec)} · ${sign}${Math.abs(uPnl).toFixed(2)}`,
        dashed: false,
        locked: true,
        draggable: false,
      });
      if (pos.stop_price) {
        pushLine(Number(pos.stop_price), "#ef5350", {
          prefix: "SL",
          dashed: true,
          locked: false,
          draggable: true,
          entryPrice: ep,
          isLong,
          qty: q,
          onMoveEnd: (newSl) => {
            tradePost("/api/trade/brackets", { stop_price: newSl }, overlayAccount)
              .then((snap) => {
                applyPaperSnapshot(snap);
                onToast(studioText("Moved SL to {0}", [newSl.toFixed(prec)]), "ok");
              })
              .catch((e: any) => {
                onToast(e.message, "warn");
                syncOrderOverlays(openPosRef.current, pendingOrdersRef.current, priceNow);
              });
          },
        });
      }
      if (pos.target_price) {
        pushLine(Number(pos.target_price), "#26a69a", {
          prefix: "TP",
          dashed: true,
          locked: false,
          draggable: true,
          entryPrice: ep,
          isLong,
          qty: q,
          onMoveEnd: (newTp) => {
            tradePost("/api/trade/brackets", { target_price: newTp }, overlayAccount)
              .then((snap) => {
                applyPaperSnapshot(snap);
                onToast(studioText("Moved TP to {0}", [newTp.toFixed(prec)]), "ok");
              })
              .catch((e: any) => {
                onToast(e.message, "warn");
                syncOrderOverlays(openPosRef.current, pendingOrdersRef.current, priceNow);
              });
          },
        });
      }
    }
    if (chartSettings.showPositionsOnChart) {
      for (const ord of pendings || []) {
        const isLong = String(ord.side).toLowerCase() === "long";
        const trig = Number(ord.trigger_price);
        const prec = pricePrecision;
        const oid = String(ord.order_id);
        pushLine(trig, "#f59e0b", {
          prefix: `${String(ord.order_type).toUpperCase()} ${isLong ? "BUY" : "SELL"} ${ord.qty} @`,
          dashed: true,
          locked: false,
          draggable: true,
          onMoveEnd: (newTrig) => {
            tradePost("/api/trade/pending/move", { order_id: oid, trigger_price: newTrig }, overlayAccount)
              .then((snap) => {
                applyPaperSnapshot(snap);
                onToast(studioText("Moved {0} to {1}", [oid, newTrig.toFixed(prec)]), "ok");
              })
              .catch((e: any) => {
                onToast(e.message, "warn");
                syncOrderOverlays(openPosRef.current, pendingOrdersRef.current, priceNow);
              });
          },
        });
      }
    }
    if (chartSettings.showAlertLines) {
      const prec = pricePrecision;
      for (const al of alerts || []) {
        if (!al.active || (al.symbol && String(al.symbol).toUpperCase() !== symbol.toUpperCase())) continue;
        const target = Number(al.target_price);
        pushLine(target, "#a855f7", {
          label: `ALERT ${al.condition} ${target.toFixed(prec)}`,
          dashed: true,
          locked: true,
          draggable: false,
        });
      }
    }
  };

  overlaySyncRef.current = () => syncOrderOverlays(openPosRef.current, pendingOrdersRef.current, Number(lastPrice));

  const openBorderTab = (key: BorderTabKey) => {
    if (key === "order_ticket" && !chartDraftScopeRef.current) startOrderDraft();
    try {
      let id: string | undefined;
      model.visitNodes(node => {
        if (node.getType() !== "tab") return;
        const tab = node as TabNode;
        if (tab.getComponent() === key) id = tab.getId();
        if ((key === "order_ticket" || key === "dom") && tab.getComponent() === "exec_deck") {
          id = tab.getId();
        }
      });
      if (id) {
        if (!(model.getNodeById(id) as TabNode).isSelected()) model.doAction(Actions.selectTab(id));
        if (key === "order_ticket" || key === "dom") setExecTab(key === "dom" ? "dom" : "order");
      } else {
        addPanelToLayout(key, key === "copilot" ? "AI Copilot" : key === "alerts" ? "Alerts" : key);
      }
    } catch {
      // ignore if user removed border tab
    }
  };

  const persistDrawings = (_sym: string, list: SavedDrawing[]) => {
    const scope = drawingScopeRef.current;
    if (!scope) return;
    savedDrawingsRef.current = list;
    setDrawingRevision(n => n + 1);
    try {
      localStorage.setItem(drawingsStorageKey(scope), JSON.stringify(list));
    } catch {
      // ignore storage errors
    }
    apiPost("/api/drawings", { symbol: scope, drawings: list }).catch(() => {});
  };

  const captureDrawingsFromChart = (sym: string) => {
    const api = getChartApi();
    if (!api || typeof api.getOverlayById !== "function") return;
    const out: SavedDrawing[] = [];
    for (const id of overlayStackRef.current) {
      try {
        const ov = api.getOverlayById(id);
        if (ov && ov.name && Array.isArray(ov.points) && ov.points.length) {
          out.push({
            id: ov.id,
            name: String(ov.name),
            points: ov.points.map((p: any) => ({ timestamp: p.timestamp, value: p.value })),
          });
        }
      } catch {
        // ignore missing overlay
      }
    }
    persistDrawings(sym, out);
  };

  const restoreDrawingsToChart = async (sym: string, kp: any = kpRef.current) => {
    const scope = drawingScopeRef.current;
    let drawings: SavedDrawing[] = [];
    try {
      const d = await apiGet<{ drawings: SavedDrawing[] }>(`/api/drawings?symbol=${encodeURIComponent(scope)}`);
      if (Array.isArray(d?.drawings) && d.drawings.length) {
        drawings = d.drawings;
      }
    } catch {
      // fallback to localStorage
    }
    if (!drawings.length) {
      try {
        const raw = localStorage.getItem(drawingsStorageKey(scope));
        if (raw) {
          const parsed = JSON.parse(raw);
          if (Array.isArray(parsed)) drawings = parsed;
        }
      } catch {
        // ignore
      }
    }
    if (scope !== drawingScopeRef.current || kp !== kpRef.current) return;
    savedDrawingsRef.current = drawings;
    redoDrawingsRef.current = [];
    setDrawingRevision(n => n + 1);
    overlayStackRef.current = [];
    const api = getChartApi(kp);
    if (!api || typeof api.createOverlay !== "function" || !drawings.length) return;
    for (const dr of drawings) {
      try {
        const newId = api.createOverlay({
          name: dr.name,
          points: dr.points,
          onDrawEnd: () => captureDrawingsFromChart(sym),
          onPressedMoveEnd: () => captureDrawingsFromChart(sym),
        });
        if (typeof newId === "string") overlayStackRef.current.push(newId);
      } catch {
        // ignore unsupported overlay name
      }
    }
  };

  useEffect(() => {
    registerQrlChartExtensions(() => customSeriesRef.current);
    setPositionFillCallback((s, e, sl, tp) => {
      setSide(s);
      const quote = ticketContext.current.quote;
      setOrdType(Math.abs(e - quote) < 0.0001 ? "market" :
        (s === "long" ? e < quote : e > quote) ? "limit" : "stop");
      setEntryPrice(e);
      setSlPrice(sl);
      setTpPrice(tp);
      setSizeMode("percent_risk"); setAutoSize(true);
      openBorderTab("order_ticket");
      onToast(studioText("{0} R:R filled E:{1} SL:{2} TP:{3}", [s.toUpperCase(), e, sl, tp]), "ok");
    });
    return () => setPositionFillCallback(null);
  }, [model]);

  const pushBars = (bars: any[], idx: number, kp: any = kpRef.current) => {
    const api = getChartApi(kp);
    if (!api || !bars.length) return;
    if (typeof api.applyNewData === "function") {
      api.applyNewData(toKlineBars(bars.slice(0, idx + 1)), false);
    }
  };

  const drawEquity = (eq: number[]) => {
    const c = eqCanvasRef.current;
    if (!c) return;
    c.width = c.clientWidth || 720;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, c.width, c.height);
    const arr = eq.length ? eq : [100000];
    let mn = Math.min(...arr);
    let mx = Math.max(...arr);
    if (mx === mn) {
      mn -= 100;
      mx += 100;
    }
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    arr.forEach((v, i) => {
      const x = 10 + (i / Math.max(arr.length - 1, 1)) * (c.width - 20);
      const y = c.height - 14 - ((v - mn) / (mx - mn)) * (c.height - 30);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = theme === "light" ? "#334155" : "#94a3b8";
    ctx.font = "11px monospace";
    ctx.fillText(studioText("Equity Curve: ${0}", [arr[arr.length - 1].toLocaleString(studioNumberLocale(), { minimumFractionDigits: 2 })]), 12, 14);
  };

  useEffect(() => {
    drawEquity(equityCurve);
  }, [equityCurve, theme, preset, platformSettings?.language]);

  const applyPaperSnapshot = (snap: any) => {
    if (!snap) return;
    const nextPos = snap.open_position || null;
    const nextPend = snap.pending_orders || [];
    openPosRef.current = nextPos;
    pendingOrdersRef.current = nextPend;
    setOpenPos(nextPos);
    setPendingOrders(nextPend);
    if (nextPos) {
      setModSl(Number(nextPos.stop_price || 0));
      setModTp(Number(nextPos.target_price || 0));
    }
    setTrades(snap.trades || []);
    if (snap.equity_curve) setEquityCurve(snap.equity_curve);
    if (snap.valuation) setValuation(snap.valuation);
    if (snap.account) {
      if (ticketContext.current.accountId && ticketContext.current.accountId !== String(snap.account.account_id)) {
        setQty(1); setSlPrice(0); setTpPrice(0); setOrdType("market"); setSide("long");
        ticketRequests.current.clear();
      }
      ticketContext.current.accountId = String(snap.account.account_id || "");
      if (typeof snap.paper_quantity_step === "number") ticketContext.current.step = snap.paper_quantity_step;
      setAccount(snap.account);
      setAcctForm({
        account_name: String(snap.account.account_name || "Demo $100K Combine"),
        initial_equity: Number(snap.account.initial_equity || 100000),
        daily_loss_limit_usd: Number(snap.account.daily_loss_limit_usd || 2000),
        trailing_max_dd_usd: Number(snap.account.trailing_max_dd_usd || 3000),
        profit_target_usd: Number(snap.account.profit_target_usd || 6000),
        lock_on_profit_target: Boolean(snap.account.lock_on_profit_target),
      });
    }
  };

  const refreshAccount = () => apiGet("/api/trade/account").then(applyPaperSnapshot).catch(() => {});
  const refreshDom = (src = source, sym = symbol) => {
    if (src !== "binance") { setDom(null); return; }
    const generation = generationRef.current;
    apiGet(`/api/market/depth?source=binance&symbol=${encodeURIComponent(sym)}`).then((dom) => {
      if (generation === generationRef.current) setDom(dom);
    }).catch(() => { if (generation === generationRef.current) setDom(null); });
  };


  const refreshAlerts = () =>
    apiGet("/api/alerts/rules")
      .then((d) => setAlerts(d.rules || []))
      .catch(() => {});
  const refreshJournal = () =>
    apiGet("/api/journal")
      .then((d) => setJournalRows(d.entries || []))
      .catch(() => {});
  const refreshTemplates = () =>
    apiGet("/api/templates")
      .then((d) => setTemplates(d.templates || []))
      .catch(() => {});

  const refreshNotifications = () => apiGet("/api/alerts/notifications")
    .then(d => setNotifications(d.notifications || [])).catch(() => {});

  useEffect(() => {
    if (visible) void refreshNotifications();
  }, [visible]);

  useEffect(() => {
    if (!visible || previewRef.current || ["yfinance", "binance"].includes(chartClock.sourceId) ||
      chartClock.mode !== "stream" || chartClock.state !== "running") return;
    let active = true;
    let pending = false;
    let failed = false;
    const poll = async () => {
      if (pending) return;
      pending = true;
      try {
        const result = await apiPost("/api/chart/market-alerts", {});
        if (!active) return;
        failed = false;
        const hits = result.triggered || [];
        const news = result.news || [];
        if (hits.length || news.length) {
          if (chartSettings.alertSound && (news.length || hits.some((a: any) => !a.muted))) playAlertChime();
          hits.filter((a: any) => !a.muted).forEach((a: any) => onToast(studioText("ALERT: {0}", [a.message]), "warn"));
          news.forEach((n: any) => onToast(studioText("News: {0}", [n.message]), "info"));
          refreshAlerts();
          refreshNotifications();
        }
      } catch {
        if (active && !failed) onToast(studioText("Market alert feed unavailable. Reload the chart to reconnect."), "warn");
        failed = true;
      } finally {
        pending = false;
      }
    };
    void poll();
    const timer = window.setInterval(poll, 2000);
    return () => { active = false; window.clearInterval(timer); };
  }, [visible, chartClock.mode, chartClock.state, chartClock.generation, chartSettings.alertSound]);

  useEffect(() => {
    if (!visible || !alerts.some(a => a.active && a.scope === "live" && ["yfinance", "binance"].includes(a.source))) return;
    let active = true;
    let pending = false;
    const poll = async () => {
      if (pending || document.hidden) return;
      pending = true;
      try {
        const result = await apiPost("/api/alerts/market-poll", {});
        if (!active) return;
        const hits = result.triggered || [];
        if (hits.length) {
          if (chartSettings.alertSound && hits.some((a: any) => !a.muted)) playAlertChime();
          hits.filter((a: any) => !a.muted).forEach((a: any) => onToast(studioText("ALERT: {0}", [a.message]), "warn"));
          refreshAlerts(); refreshNotifications();
        }
      } catch { /* The alert panel remains available when a provider is offline. */ }
      finally { pending = false; }
    };
    void poll();
    const timer = window.setInterval(poll, 60000);
    return () => { active = false; window.clearInterval(timer); };
  }, [visible, alerts, chartSettings.alertSound]);

  const lastNewsCheck = useRef("");
  useEffect(() => {
    if (!visible || chartClock.asOf === null || chartClock.state !== "running" && chartClock.mode !== "replay") return;
    const bucket = `${chartClock.generation}:${Math.floor(chartClock.asOf / 60000)}`;
    if (bucket === lastNewsCheck.current) return;
    lastNewsCheck.current = bucket;
    if (chartClock.barOpen === null || chartClock.mode === "stream") return;
    apiPost("/api/alerts/news/evaluate", { event_id: `bar:${chartClock.barOpen / 1000}` })
      .then(d => {
        if (d.notifications?.length) {
          if (chartSettings.alertSound) playAlertChime();
          refreshNotifications();
          d.notifications.forEach((n: any) => onToast(studioText("News: {0}", [n.message]), "info"));
        }
      }).catch(() => {});
  }, [chartClock, visible]);

  const checkPriceAlerts = async (prev: number, curr: number, observation: "tick" | "close", eventMs: number, eventId: string) => {
    if (observation !== "close" || !alerts.some((a) => a.active)) return;
    const generation = generationRef.current;
    try {
      const d = await apiPost("/api/alerts/evaluate", { event_id: eventId });
      if (generation !== generationRef.current) return;
      if (d.triggered?.length) {
        if (d.triggered.some((a: any) => !a.muted) && chartSettings.alertSound) playAlertChime();
        d.triggered.filter((a: any) => !a.muted).forEach((a: any) => onToast(studioText("ALERT: {0} @ {1}", [a.message, curr.toFixed(2)]), "warn"));
        refreshAlerts();
        refreshNotifications();
      }
    } catch {
      // ignore
    }
  };

  const makeDatafeed = (fixedBars?: any[], fixedTf?: string, fixedSym?: string, fixedSrc?: string) => {
    const widgetGeneration = widgetGenerationRef.current;
    let ownedSocket: WebSocket | null = null;
    return {
    searchSymbols: async (q: string) => {
      const d = await apiGet(`/api/symbols/search?q=${encodeURIComponent(q || "")}`);
      return (d.symbols || []).map((s: any) => ({
        ticker: s.ticker,
        name: s.name,
        shortName: s.ticker,
        exchange: s.exchange,
        market: s.market,
        priceCurrency: "",
        type: s.source,
        pricePrecision: s.price_precision || 2,
        volumePrecision: 2,
      }));
    },
    getHistoryKLineData: async (sym?: any, period?: any) => {
      const nextTf = periodToStudioTf(period, fixedTf || timeframe);
      const nextSym = sym?.ticker || fixedSym || symbol;
      const nextSrc = sym?.type || fixedSrc || source;
      if (widgetGeneration !== widgetGenerationRef.current) return [];
      if (fixedBars && nextTf === fixedTf && nextSym === fixedSym && nextSrc === fixedSrc) {
        return toKlineBars(fixedBars);
      }
      const nextScope = chartOrderScope(ticketContext.current.accountId, nextSrc, nextSym, nextTf, chartFileRef.current || "");
      if (chartDraftScopeRef.current && chartDraftScopeRef.current !== nextScope) {
        chartDraftScopeRef.current = "";
        setChartOrderDraft(false); setSide("long"); setOrdType("market");
        setSlPrice(0); setTpPrice(0); setAutoSize(false); setQty(1);
      }
      setTimeframe(nextTf);
      setSymbol(nextSym);
      setSource(nextSrc);
      publishLink(primaryGroupRef.current, { symbol: nextSym, source: nextSrc, file_path: chartFileRef.current });
      drawingScopeRef.current = drawingScope(chartSession, ticketContext.current.accountId, nextSrc, nextSym, nextTf, chartFileRef.current || "");
      onSymbolChange(nextSym, nextTf, nextSrc);
      const generation = beginGeneration(nextSrc, nextSym, nextTf);
      setChartLoading(true);
      try {
        previewRef.current = true;
        setPaperActive(false);
        setChartEndDate("");
        setSymbolInput(nextSym);
        const data = await apiPost("/api/chart/preview", {
          source: nextSrc,
          symbol: nextSym,
          timeframe: nextTf,
          limit,
          file_path: chartFileRef.current,
        });
        const loaded = data.candles || [];
        if (generation !== generationRef.current) return [];
        recoveryPreviewRef.current = Boolean(data.recovery_preview);
        loadedSourceRef.current = { source: data.source || nextSrc, generation };
        saveChartSelection({ source: nextSrc, symbol: nextSym, timeframe: nextTf, file_path: chartFileRef.current, limit });
        setPriceUnit(data.price_unit ?? null);
        installCandles(loaded, data.source || nextSrc, generation);
        return toKlineBars(loaded);
      } catch {
        return [];
      } finally {
        if (generation === generationRef.current) setChartLoading(false);
      }
    },
    subscribe: (sym: any, period: any, callback: (bar: any) => void) => {
      if (widgetGeneration !== widgetGenerationRef.current) return;
      liveTickCbRef.current = callback;
      const activeTf = periodToStudioTf(period, fixedTf || timeframe);
      setTimeframe(activeTf);
      const generation = generationRef.current;
      if (wsRef.current) {
        try {
          wsRef.current.close();
        } catch {
          // ignore
        }
        wsRef.current = null;
      }
      if (sym?.type === "binance" && loadedSourceRef.current?.source === "binance" &&
          loadedSourceRef.current.generation === generation && !recoveryPreviewRef.current) {
        const pair = String(sym.ticker).toLowerCase().replace(/[^a-z0-9]/g, "");
        const connect = () => {
        if (generation !== generationRef.current || widgetGeneration !== widgetGenerationRef.current ||
            loadedSourceRef.current?.source !== "binance" || recoveryPreviewRef.current) return;
        try {
          // Aggregate the source's timestamped trades into the active candle.
          const ws = new WebSocket(`wss://stream.binance.com:9443/ws/${pair}@aggTrade`);
          let curBar: any = null;
          let prevClose: number | null = null;
          let lastTradeId = -1;
          let frame: number | null = null;
          const batch = new ChartFrameBatch<any>();
          const flush = () => {
            frame = null;
            if (generation !== generationRef.current || wsRef.current !== ws) return;
            const pending = batch.drain();
            for (const bar of pending.bars) callback(bar);
            setCandles([...candlesRef.current]);
            cursorRef.current = candlesRef.current.length - 1;
            setCursorIdx(cursorRef.current);
            setChartClock(clockRef.current);
            setTicksReceived(c => c + pending.ticks);
            if (curBar) setLiveQuoteOverride({ ticker: String(sym.ticker), last: curBar.close,
              high: curBar.high, low: curBar.low, volume: curBar.volume });
          };
          ws.onmessage = (ev) => {
            if (generation !== generationRef.current || clockRef.current.state !== "running" || wsRef.current !== ws) return;
            try {
              const msg = JSON.parse(ev.data);
              const price = Number(msg.p);
              const qtyTrade = Number(msg.q || 0);
              const tradeMs = Number(msg.T);
              const tradeId = Number(msg.a);
              if (!Number.isFinite(tradeMs) || !Number.isFinite(tradeId) || tradeId <= lastTradeId) return;
              if (!Number.isFinite(price) || price <= 0) return;
              const clock = clockRef.current;
              if (curBar && tradeMs < curBar.timestamp || !clock.closed && clock.asOf !== null && tradeMs < clock.asOf) return;
              lastTradeId = tradeId;
              lastStreamEventMonoRef.current = performance.now();
              const bounds = utcStreamBounds(tradeMs, activeTf);
              if (!bounds) return;
              const bucketStartMs = bounds.open;
              const previousBar = curBar;
              if (!curBar || bucketStartMs > curBar.timestamp) {
                const last = candlesRef.current.at(-1);
                curBar = last && Number(last.time) * 1000 === bucketStartMs ? {
                  timestamp: bucketStartMs, open: Number(last.open),
                  high: Math.max(Number(last.high), price), low: Math.min(Number(last.low), price),
                  close: price, volume: Number(last.volume || 0) + qtyTrade,
                } : {
                  timestamp: bucketStartMs, open: price, high: price, low: price, close: price, volume: qtyTrade,
                };
              } else {
                curBar = {
                  ...curBar,
                  high: Math.max(curBar.high, price),
                  low: Math.min(curBar.low, price),
                  close: price,
                  volume: Number((curBar.volume + qtyTrade).toFixed(4)),
                };
              }
              clockRef.current = updateChartClock({ ...clock, asOf: clock.closed ? null : clock.asOf }, {
                generation, sequence: clock.sequence + 1, barOpen: bucketStartMs,
                barClose: bounds.close, asOf: tradeMs,
              });
              if (frame === null) candlesRef.current = [...candlesRef.current];
              const bars = candlesRef.current;
              const bar = { time: bucketStartMs / 1000, close_time: bounds.close / 1000,
                open: curBar.open, high: curBar.high, low: curBar.low, close: curBar.close, volume: curBar.volume };
              if (Number(bars.at(-1)?.time) * 1000 === bucketStartMs) bars[bars.length - 1] = bar;
              else bars.push(bar);
              if (bars.length > 10000) bars.splice(0, bars.length - 10000);
              batch.add(bucketStartMs, { ...curBar });
              if (frame === null) frame = requestAnimationFrame(flush);
              if (batch.size >= 1000) {
                cancelAnimationFrame(frame);
                flush();
              }
              if (prevClose !== null) {
                void checkPriceAlerts(prevClose, curBar.close, "tick", tradeMs, `trade:${tradeId}`);
                if (previousBar && bucketStartMs > previousBar.timestamp)
                  void checkPriceAlerts(previousBar.open, previousBar.close, "close", previousBar.timestamp, `bar:${previousBar.timestamp}`);
              }
              prevClose = curBar.close;
            } catch {
              // ignore malformed frame
            }
          };
          ws.onclose = () => {
            if (wsRef.current !== ws || generation !== generationRef.current) return;
            if (clockRef.current.state === "running") {
              publishClock({ ...clockRef.current, state: "stale" });
              setLiveOn(false);
            }
          };
          ownedSocket = ws;
          wsRef.current = ws;
        } catch {
          publishClock({ ...clockRef.current, state: "stale" });
          setLiveOn(false);
        }
        };
        connectStreamRef.current = connect;
        connect();
      }
    },
    unsubscribe: () => {
      if (ownedSocket) {
        ownedSocket.onmessage = null;
        ownedSocket.close();
        if (wsRef.current === ownedSocket) wsRef.current = null;
        ownedSocket = null;
      }
    },
    };
  };

  const initChartWidget = (
    container: HTMLDivElement,
    sym: string,
    tf: string,
    src: string,
    bars: any[]
  ) => {
    if (container === hostRef.current) initializedHost.current = container;
    registerQrlChartExtensions(() => customSeriesRef.current);
    if (container === hostRef.current) {
      disposeChartWidget(kpRef.current);
      chartApiRef.current = null;
    }
    if (container === host2Ref.current) {
      disposeChartWidget(kp2Ref.current);
      chart2ApiRef.current = null;
    }
    container.innerHTML = "";
    const instance = new KLineChartPro({
      container,
      symbol: {
        exchange: src === "binance" ? "BINANCE" : "QRL",
        market: src === "binance" ? "crypto" : "index",
        name: sym,
        shortName: sym,
        ticker: sym,
        priceCurrency: "",
        type: src,
        pricePrecision: Math.max(chartSettings.pricePrecision, marketPricePrecision(sym)),
        volumePrecision: 2,
      },
      period: TF_TO_PERIOD[tf] || TF_TO_PERIOD.M15,
      drawingBarVisible: container !== hostRef.current,
      periods: KLINE_BAR_PERIODS,
      subIndicators: indicatorsRef.current.filter(n => !["EMA", "SMA"].includes(n) && (n !== "VOL" || chartSettings.showVolume)),
      mainIndicators: indicatorsRef.current.filter(n => ["EMA", "SMA"].includes(n)),
      theme,
      locale: chartLocale(platformSettings?.language ?? "en"),
      watermark: "",
      datafeed: container === hostRef.current ? makeDatafeed(bars, tf, sym, src) : {
        searchSymbols: async () => [],
        getHistoryKLineData: async () => toKlineBars(bars),
        subscribe: () => {},
        unsubscribe: () => {},
      },
    } as any);
    requireChartLifecycle(instance as any);
    return instance;
  };

  const fetchChart = async (override?: Partial<ChartSelection> & { restore?: boolean; paper?: boolean; latest?: boolean; restoreOnFailure?: boolean; range?: ChartRange }) => {
    if (!override?.range) { pendingRange.current = null; setSelectedRange(""); }
    const src = override?.source ?? source;
    const sym = override?.symbol ?? symbol;
    const tf = override?.timeframe ?? timeframe;
    const nextFile = override?.file_path !== undefined || src !== "local_csv" ? override?.file_path : chartFileRef.current;
    const nextScope = chartOrderScope(ticketContext.current.accountId, src, sym, tf, nextFile || "");
    const changedDraft = Boolean(chartDraftScopeRef.current && chartDraftScopeRef.current !== nextScope);
    if (changedDraft) {
      chartDraftScopeRef.current = "";
      setChartOrderDraft(false); setSide("long"); setOrdType("market");
      setSlPrice(0); setTpPrice(0); setAutoSize(false); setQty(1);
    }
    const barLimit = override?.limit ?? limit;
    const endDate = override?.latest ? "" : override?.end_date ?? chartEndDate;
    setChartEndDate(endDate);
    setChartError("");
    previewRef.current = true;
    setPaperActive(false);
    setChartLoading(true);
    if (override?.limit !== undefined) setLimit(barLimit);
    const generation = beginGeneration(src, sym, tf);
    if (override?.file_path !== undefined || src !== "local_csv") chartFileRef.current = override?.file_path;
    const widgetGeneration = ++widgetGenerationRef.current;
    setSource(src);
    setSymbol(sym);
    setSymbolInput(sym);
    setTimeframe(tf);
    onSymbolChange(sym, tf, src);
    publishLink(primaryGroup, { symbol: sym, source: src, file_path: chartFileRef.current });
    drawingScopeRef.current = drawingScope(chartSession, ticketContext.current.accountId, src, sym, tf, chartFileRef.current || "");
    try {
      if (override?.paper && !ticketContext.current.accountId) {
        applyPaperSnapshot(await apiGet("/api/trade/account"));
        if (!ticketContext.current.accountId) throw new Error(studioText("Active account is unavailable"));
      }
      const data = override?.restore ? await apiPost("/api/chart/restore", {}) : await apiPost(
        override?.paper ? "/api/chart/load" : "/api/chart/preview", {
        source: src,
        symbol: sym,
        timeframe: tf,
        limit: barLimit,
        file_path: chartFileRef.current,
        ...(override?.paper ? { account_id: ticketContext.current.accountId } : {}),
        ...(override?.paper && ["yfinance", "binance"].includes(src) ? { closed_only: true } : {}),
        ...(!override?.paper && endDate ? { end_date: endDate } : {}),
      });
      if (generation !== generationRef.current || widgetGeneration !== widgetGenerationRef.current) return;
      const loaded = data.candles || [];
      previewRef.current = !(override?.restore || override?.paper);
      paperFeedStaleRef.current = false;
      setPaperActive(!previewRef.current);
      recoveryPreviewRef.current = Boolean(data.recovery_preview);
      setChartNeedsReload(Boolean(data.recovery_preview && !recoveryWorkspace));
      loadedSourceRef.current = { source: data.source || src, generation };
      saveChartSelection({ source: src, symbol: sym, timeframe: tf, file_path: chartFileRef.current,
        limit: barLimit, end_date: endDate || undefined, paper: !previewRef.current });
      setPriceUnit(data.price_unit ?? null);
      installCandles(loaded, data.source || src, generation);
      if (!endDate && (src === "binance" || src === "yfinance") && loaded.length) {
        publishClock({ ...clockRef.current, state: "running" });
        setLiveOn(true);
      }
      const lastIdx = Math.max(0, loaded.length - 1);
      setTearsheet(null);
      setMonteCarlo(null);
      if (data.account_snapshot) {
        if (loaded.length) verifiedQuote.current = { accountId: ticketContext.current.accountId, symbol: sym,
          price: Number(loaded[loaded.length - 1].close), index: loaded.length - 1,
          time: Number(loaded[loaded.length - 1].close_time ?? loaded[loaded.length - 1].time),
          timeKind: loaded[loaded.length - 1].close_time == null ? "open" : "close" };
        applyPaperSnapshot(data.account_snapshot);
        if (["yfinance", "binance"].includes(data.source || src)) {
          setExecutionFeed({ source: data.source || src, symbol: data.symbol || sym, timeframe: data.timeframe || tf,
            limit: barLimit, accountId: ticketContext.current.accountId });
        } else if (override?.paper || override?.restore) {
          setExecutionFeed(null);
        }
      }
      drawingScopeRef.current = drawingScope(chartSession, ticketContext.current.accountId, src, sym, tf, chartFileRef.current || "");
      if (loaded.length) {
        const last = Number(loaded[lastIdx].close);
        const precision = Math.max(chartSettings.pricePrecision, marketPricePrecision(sym));
        const tick = capabilityIdentity.current === JSON.stringify([sym, src, accountSwitchNonce]) ? capabilities?.tick_size : null;
        const keepDraft = Boolean(override?.paper && chartDraftScopeRef.current === nextScope && !changedDraft);
        const validStop = keepDraft && (side === "long" ? slPrice > 0 && slPrice < last : slPrice > last);
        const validTarget = keepDraft && (side === "long" ? tpPrice > last : tpPrice > 0 && tpPrice < last);
        const direction = changedDraft || side === "long" ? 1 : -1;
        setEntryPrice(Number(last.toFixed(precision)));
        if (!validStop) setSlPrice(snapPrice(last * (1 - direction * 0.005), tick, precision));
        if (!validTarget) setTpPrice(snapPrice(last * (1 + direction * 0.01), tick, precision));
        setAlPrice(Number(last.toFixed(precision)));
      }
      if (hostRef.current) {
        kpRef.current = initChartWidget(hostRef.current, sym, tf, src, loaded);
        renderTimerRef.current = window.setTimeout(() => {
          if (generation !== generationRef.current || widgetGeneration !== widgetGenerationRef.current) return;
          pushBars(loaded, lastIdx, kpRef.current);
          setChartReady(n => n + 1);
          applyChartSettingsToApi(getChartApi(kpRef.current), chartSettings, theme);
          restoreDrawingsToChart(sym, kpRef.current);
          const snapPos = data.account_snapshot?.open_position ?? openPosRef.current;
          const snapPend = data.account_snapshot?.pending_orders ?? pendingOrdersRef.current;
          syncOrderOverlays(snapPos, snapPend, Number(loaded[lastIdx]?.close ?? lastPrice), sym);
        }, 160);
      }
    } catch (err: any) {
      if (override?.restoreOnFailure && generation === generationRef.current) {
        void fetchChart({ ...override, paper: false, restoreOnFailure: false, restore: true });
        return;
      }
      if (override?.restore && generation === generationRef.current) {
        recoveryPreviewRef.current = true;
        setChartNeedsReload(true);
      }
      if (generation === generationRef.current) {
        previewRef.current = true;
        candlesRef.current = [];
        setCandles([]);
        setCursorIdx(0);
        getChartApi()?.applyNewData?.([], false);
        const detail = typeof err?.message === "string" && /^(yfinance returned no candles|binance returned no klines|timeframe is not supported by the (yfinance|binance) source|Studio connection failed)$/.test(err.message) ? err.message : "";
        setChartError(detail === "yfinance returned no candles" ? studioText("Yahoo returned no candles for this symbol and interval") :
          detail.includes("not supported") ? studioText("This interval is unavailable from the selected source") :
          studioText("Market data unavailable. Check the symbol or source connection."));
        onToast(studioText("Market data unavailable. Check the symbol or source connection."), "warn");
      }
    } finally {
      if (generation === generationRef.current) setChartLoading(false);
    }
  };

  useEffect(() => {
    const locale = chartLocale(platformSettings?.language ?? "en");
    kpRef.current?.setLocale?.(locale);
    kp2Ref.current?.setLocale?.(locale);
  }, [platformSettings?.language]);

  // Yahoo supplies delayed snapshots. Refresh only the visible, latest chart.
  useEffect(() => {
    if (!visible || source !== "yfinance" || chartEndDate || showReplayBar || recoveryWorkspace) return;
    let active = true;
    let pending = false;
    const timer = window.setInterval(async () => {
      if (!active || pending || document.hidden || !previewRef.current || !candlesRef.current.length) return;
      const generation = generationRef.current;
      pending = true;
      try {
        const data = await apiPost("/api/chart/preview", { source, symbol, timeframe, limit });
        if (!active || generation !== generationRef.current || !data.candles?.length) return;
        const bars: any[] = data.candles;
        const lastTime = Number(candlesRef.current.at(-1)?.time);
        for (const bar of bars.filter(b => Number(b.time) >= lastTime)) {
          getChartApi()?.updateData?.(toKlineBars([bar])[0]);
        }
        candlesRef.current = bars;
        cursorRef.current = bars.length - 1;
        setCandles(bars);
        setCursorIdx(bars.length - 1);
        setChartError("");
      } catch {
        if (active && generation === generationRef.current) setChartError(studioText("Source refresh failed"));
      } finally { pending = false; }
    }, 60000);
    return () => { active = false; window.clearInterval(timer); };
  }, [visible, source, symbol, timeframe, limit, chartEndDate, showReplayBar, recoveryWorkspace]);

  useEffect(() => {
    let active = true;
    setCapabilities(null);
    apiGet<{ paper_supported: boolean; demo_supported?: boolean; live_supported: boolean; point_value: number; quantity_step: number | null; tick_size?: number | null }>(`/api/studio/instrument-capabilities?symbol=${encodeURIComponent(symbol)}&source=${encodeURIComponent(source)}`)
      .then(d => {
        if (active) {
          capabilityIdentity.current = JSON.stringify([symbol, source, accountSwitchNonce]);
          setCapabilities(d);
          if (d.quantity_step) ticketContext.current.step = d.quantity_step;
        }
      }).catch(() => {});
    return () => { active = false; };
  }, [symbol, source, accountSwitchNonce]);

  // Selecting a paper account is sufficient to bind a supported current chart.
  // Historical views and an account with exposure on another symbol remain read-only.
  useEffect(() => {
    const identity = JSON.stringify([symbol, source, accountSwitchNonce]);
    if (!["yfinance", "binance"].includes(source) || chartEndDate || recoveryWorkspace) {
      autoBindAttempt.current = "";
      return;
    }
    if (chartLoading || chartError || !candles.length || !previewRef.current || !capabilities?.paper_supported ||
        capabilityIdentity.current !== identity || !account.account_id || account.account_id === "configured_policy" ||
        ((openPos || pendingOrders.length) && (!executionFeed || executionFeed.symbol !== symbol ||
          executionFeed.source !== source || executionFeed.timeframe !== timeframe))) return;
    const key = JSON.stringify([account.account_id, symbol, source, timeframe, generationRef.current]);
    if (autoBindAttempt.current === key) return;
    autoBindAttempt.current = key;
    void fetchChart({ paper: true });
  }, [symbol, source, timeframe, accountSwitchNonce, account.account_id, account.instrument_symbol,
    chartLoading, chartError, chartEndDate, recoveryWorkspace, capabilities, candles.length, openPos, pendingOrders.length, executionFeed]);

  useEffect(() => {
    getChartApi()?.setPriceVolumePrecision?.(pricePrecision, 2);
  }, [pricePrecision, chartReady]);

  useEffect(() => {
    if (!executionFeed || showReplayBar || recoveryWorkspace) return;
    const feed = executionFeed;
    let active = true;
    let pending = false;
    const poll = async () => {
      if (pending) return;
      const generation = generationRef.current;
      pending = true;
      try {
        const data = await apiPost("/api/chart/refresh", {
          source: feed.source, symbol: feed.symbol, timeframe: feed.timeframe, limit: feed.limit, closed_only: true, account_id: feed.accountId,
        });
        if (!active || generation !== generationRef.current) return;
        const bars: any[] = data.candles || [];
        if (!bars.length) throw new Error(studioText("No closed bars"));
        const recoveringThisChart = recoveryPreviewRef.current && source === feed.source && symbol === feed.symbol && timeframe === feed.timeframe;
        if (!previewRef.current || recoveringThisChart) {
          const lastTime = Number(candlesRef.current.at(-1)?.time);
          for (const bar of bars.filter(b => Number(b.time) > lastTime)) getChartApi()?.updateData?.(toKlineBars([bar])[0]);
          candlesRef.current = bars;
          cursorRef.current = bars.length - 1;
          setCandles(bars);
          setCursorIdx(bars.length - 1);
        }
        if (data.account_snapshot) applyPaperSnapshot(data.account_snapshot);
        verifiedQuote.current = { accountId: feed.accountId, symbol: feed.symbol,
          price: Number(bars[bars.length - 1].close), index: bars.length - 1,
          time: Number(bars[bars.length - 1].close_time ?? bars[bars.length - 1].time),
          timeKind: bars[bars.length - 1].close_time == null ? "open" : "close" };
        paperFeedStaleRef.current = false;
        if (!previewRef.current || recoveringThisChart) {
          previewRef.current = false;
          setPaperActive(true);
          recoveryPreviewRef.current = false;
          setChartNeedsReload(false);
          setChartError("");
        }
      } catch {
        if (active && generation === generationRef.current) {
          paperFeedStaleRef.current = true;
          if (!previewRef.current) setChartError(studioText("Paper feed is stale. Retry the chart connection."));
        }
      } finally { pending = false; }
    };
    const onVisibilityChange = () => { if (!document.hidden) void poll(); };
    document.addEventListener("visibilitychange", onVisibilityChange);
    const timer = window.setInterval(poll, 60000);
    return () => {
      active = false;
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [executionFeed, showReplayBar, recoveryWorkspace, source, symbol, timeframe]);

  const openDataPicker = () => {
    setShowDataPicker(true);
    apiGet("/api/data/files").then(d => setDataFiles((d.files || []).filter((p: string) => p.toLowerCase().endsWith(".csv"))))
      .catch((e: any) => onToast(e.message, "warn"));
  };
  const loadSymbol = async (value: string) => {
    try {
      const d = await apiGet(`/api/symbols/search?q=${encodeURIComponent(value)}`);
      const matches = (d.symbols || []).filter((s: any) => ["yfinance", "binance"].includes(s.source));
      const match = matches.find((s: any) => s.ticker.toUpperCase() === value.toUpperCase()) || matches[0];
      if (!match) { onToast(studioText("Symbol not found in market sources"), "warn"); return; }
      await fetchChart({ symbol: match.ticker, source: match.source, latest: true });
    } catch (e: any) { onToast(e.message, "warn"); }
  };

  // Initial load
  useEffect(() => {
    let active = true;
    refreshAccount();
    apiGet("/api/studio/chart-selection").then((data) => {
      if (!active) return;
      const selection = data.selection;
      const savedPaperMatches = initialChart.paper && selection &&
        initialChart.source === selection.source && initialChart.symbol === selection.symbol &&
        initialChart.timeframe === selection.timeframe && (initialChart.file_path || "") === (selection.file_path || "");
      if ((data.has_exposure || savedPaperMatches) && selection && ["demo", "binance", "yfinance", "local_csv"].includes(selection.source)
        && typeof selection.symbol === "string" && Object.hasOwn(TF_TO_PERIOD, selection.timeframe)) {
        const needsFeedRefresh = selection.source !== "demo" && !recoveryWorkspace;
        void fetchChart({ ...selection, file_path: selection.file_path || undefined,
          ...(needsFeedRefresh ? { paper: true, restoreOnFailure: true } : { restore: true }), latest: true });
      } else {
        void fetchChart(recoveryWorkspace && ["binance", "yfinance"].includes(initialChart.source)
          ? { source: "demo", symbol: "US100.cash", latest: true } : initialChart);
      }
    }).catch(() => {
      if (active && !recoveryWorkspace) void fetchChart(initialChart);
      else if (active) recoveryPreviewRef.current = true;
    });
    refreshAlerts();
    refreshJournal();
    refreshTemplates();
    apiGet("/api/news/calendar")
      .then((d) => setNewsEvents(d.events || []))
      .catch(() => {});
    apiGet("/api/model-trader/status")
      .then(setRunnerStatus)
      .catch(() => {});
    return () => {
      active = false;
      generationRef.current++;
      widgetGenerationRef.current++;
      stopWriters();
      closeStream();
      disposeChartWidget(kpRef.current);
      disposeChartWidget(kp2Ref.current);
      kpRef.current = kp2Ref.current = null;
    };
  }, []);

  // Sync theme and TradingView chart settings to primary and secondary charts
  useEffect(() => {
    [hostRef.current, host2Ref.current].forEach((h) => {
      const el = h?.querySelector(".klinecharts-pro");
      if (el) el.setAttribute("data-theme", theme);
    });
    if (kpRef.current?.setTheme) kpRef.current.setTheme(theme);
    if (kp2Ref.current?.setTheme) kp2Ref.current.setTheme(theme);
    applyChartSettingsToApi(kpRef.current, chartSettings, theme);
    applyChartSettingsToApi(kp2Ref.current, chartSettings, theme);
    applyChartSettingsToApi(getChartApi(kpRef.current), chartSettings, theme);
    applyChartSettingsToApi(getChartApi(kp2Ref.current), chartSettings, theme);
  }, [theme, chartSettings, chartReady]);

  useEffect(() => {
    try {
      localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(savedChartSettings));
    } catch {
      // ignore storage errors
    }
  }, [savedChartSettings]);

  useEffect(() => {
    const api = getChartApi();
    if (!api?.createOverlay) return;
    const ids: string[] = [];
    const markers = chartMarkers(candlesRef.current, trades, newsEvents, symbol, chartSettings, cursorRef.current);
    for (const marker of markers) {
      const ms = marker.timestamp;
      const bar = candlesRef.current.slice(0, cursorRef.current + 1).find((c) =>
        ms >= Number(c.time) * 1000 && (c.close_time == null ? ms === Number(c.time) * 1000 : ms < Number(c.close_time) * 1000)
      );
      if (!bar) continue;
      try {
        const id = api.createOverlay({
          name: "qrlContentMarker", lock: true,
          points: [{ timestamp: Number(bar.time) * 1000, value: marker.price ?? Number(bar.close) }],
          extendData: marker,
        });
        if (typeof id === "string") ids.push(id);
      } catch {
        // A chart can be disposed while the layout changes.
      }
    }
    return () => {
      for (const id of ids) {
        try { api.removeOverlay?.(id); } catch { /* chart disposed */ }
      }
    };
  }, [chartReady, trades, newsEvents, symbol, cursorIdx, candles.length, chartSettings.showExecutions, chartSettings.showNewsMarkers, chartSettings.showSessionBreaks, platformSettings?.language]);

  // The wall clock is independent of every chart's market clock.
  useEffect(() => {
    if (!visible) return;
    setClockText(formatClock(chartSettings.timezone));
    const timer = window.setInterval(() => {
      setClockText(formatClock(chartSettings.timezone));
      const clock = clockRef.current;
      if (clock.mode === "stream" && clock.state === "running" &&
          lastStreamEventMonoRef.current !== null && performance.now() - lastStreamEventMonoRef.current > 10000) {
        publishClock({ ...clock, state: "stale" });
        setLiveOn(false);
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [chartSettings.timezone, visible]);

  // Keep open position, pending order, and active alert lines synced with chart settings
  useEffect(() => {
    syncOrderOverlays(openPos, pendingOrders, Number(lastPrice));
  }, [
    openPos,
    pendingOrders,
    lastPrice,
    candles.length,
    chartSettings.pnlDisplayMode,
    instrumentTickSize,
    Number(account.paper_point_value || 1),
    capabilities?.point_value,
    chartSettings.showPositionsOnChart,
    chartSettings.showAlertLines,
    alerts,
    symbol,
  ]);

  // KLineCharts clears its overlay canvas when the dock changes size.
  useEffect(() => {
    const host = hostRef.current;
    if (!host || typeof ResizeObserver === "undefined") return;
    let frame = 0;
    let redraw = 0;
    const observer = new ResizeObserver(() => {
      cancelAnimationFrame(frame);
      cancelAnimationFrame(redraw);
      frame = requestAnimationFrame(() => {
        getChartApi()?.resize?.();
        redraw = requestAnimationFrame(() => overlaySyncRef.current());
      });
    });
    observer.observe(host);
    return () => { observer.disconnect(); cancelAnimationFrame(frame); cancelAnimationFrame(redraw); };
  }, [chartReady, layoutRevision]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host || host === initializedHost.current || !candlesRef.current.length) return;
    ++widgetGenerationRef.current;
    const bars = candlesRef.current;
    kpRef.current = initChartWidget(host, symbol, timeframe, source, bars);
    pushBars(bars, cursorRef.current, kpRef.current);
    setChartReady(n => n + 1);
  }, [layoutRevision, chartReady]);

  const [historicalView, setHistoricalView] = useState<any>(null);
  const [historicalError, setHistoricalError] = useState("");
  const [historicalExit, setHistoricalExit] = useState(false);
  const [historicalNote, setHistoricalNote] = useState("");
  useEffect(() => {
    if (!inspectTrade) { setHistoricalView(null); setHistoricalError(""); return; }
    let cancelled = false;
    setHistoricalView(null); setHistoricalError("");
    if (!inspectTrade.decision_id) { setHistoricalError("Historical source was not recorded."); return; }
    apiPost("/api/trade/replay-view", { trade_id: inspectTrade.trade_id,
      decision_id: inspectTrade.decision_id, at_exit: historicalExit })
      .then(d => { if (!cancelled) setHistoricalView(d); })
      .catch(e => { if (!cancelled) setHistoricalError(e.message); });
    return () => { cancelled = true; };
  }, [inspectTrade, historicalExit]);

  // Keep charts resized whenever FlexLayout splitters move
  useEffect(() => {
    const ro = new ResizeObserver(() => {
      getChartApi(kpRef.current)?.resize?.();
      getChartApi(kp2Ref.current)?.resize?.();
      drawEquity(equityCurve);
    });
    if (hostRef.current) ro.observe(hostRef.current);
    if (host2Ref.current) ro.observe(host2Ref.current);
    return () => ro.disconnect();
  }, [preset, equityCurve]);

  useEffect(() => {
    const link = primaryGroup === "none" ? undefined : groupLinks[primaryGroup];
    if (link && (link.symbol !== symbol || link.source !== source || link.file_path !== chartFileRef.current)) {
      void fetchChart({ ...link, timeframe });
    }
  }, [groupLinks, primaryGroup]);

  // Plot model indicator from Feature Lab
  useEffect(() => {
    if (!pendingPlotFeature) return;
    const map: Record<number, number | null> = {};
    (pendingPlotFeature.timestamps || []).forEach((t: number, i: number) => {
      map[t] = pendingPlotFeature.values[i];
    });
    customSeriesRef.current = map;
    const api = getChartApi();
    if (api && typeof api.createIndicator === "function") {
      const isMain = pendingPlotFeature.pane === "main";
      api.createIndicator(
        "QRL_MODEL",
        isMain,
        isMain ? { id: "candle_pane" } : { id: "qrl_model_pane", height: 110 }
      );
    }
    onToast(studioText("Plotted {0} ({1})", [pendingPlotFeature.name, (pendingPlotFeature.causal_passed ? studioText("CAUSAL PASS") : studioText("LEAK"))]), "ok");
    onClearPlotFeature();
  }, [pendingPlotFeature]);

  // Attach RL checkpoint from Train tab
  useEffect(() => {
    if (!copilotCheckpoint) return;
    apiPost("/api/model-trader/attach", {
      mode: "live_shadow_locked",
      source: "rl_checkpoint",
      checkpoint_path: copilotCheckpoint,
      symbol,
    })
      .then((s) => {
        setRunnerStatus(s);
        openBorderTab("copilot");
        onToast(studioText("Loaded checkpoint {0} (shadow locked)", [copilotCheckpoint]), "ok");
      })
      .catch((e: any) => onToast(e.message, "warn"));
    onClearCopilotCheckpoint();
  }, [copilotCheckpoint]);

  // Open local CSV selected from full-screen Files & Disk tab
  useEffect(() => {
    if (!pendingLocalCsv) return;
    fetchChart({ source: "local_csv", symbol: pendingLocalCsv.symbol, file_path: pendingLocalCsv.filePath });
    onClearPendingLocalCsv?.();
  }, [pendingLocalCsv]);

  // Golden Interaction: Hold Ctrl/Cmd = Strong Magnet Snap to candle OHLC extreme/body
  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Control" || ev.key === "Meta") {
        setCtrlHeld(true);
        applyMagnetModeToAll(getChartApi(), true);
      }
      const target = ev.target as HTMLElement;
      const tag = target?.tagName?.toLowerCase();
      if (ev.repeat || target?.isContentEditable || tag === "input" || tag === "textarea" || tag === "select") return;

      if (ev.key === "Escape") {
        setCtxMenu(null);
        setShowShortcuts(false);
        setShowSettings(false);
        setChartSettings(savedChartSettings);
        setShowAddMenu(false);
        setActiveTool("cursor");
      } else if ((ev.ctrlKey || ev.metaKey) && ev.key === ",") {
        ev.preventDefault();
        if (showSettings) setChartSettings(savedChartSettings);
        setShowSettings((v) => !v);
      } else if (ev.key === "?") {
        ev.preventDefault();
        setShowShortcuts((v) => !v);
      } else if (ev.altKey && ev.key.toLowerCase() === "r") {
        ev.preventDefault();
        pushBars(candles, cursorIdx);
      } else if (ev.altKey && ev.key.toLowerCase() === "t") {
        ev.preventDefault();
        selectDrawTool("straightLine");
      } else if (ev.altKey && ev.key.toLowerCase() === "h") {
        ev.preventDefault();
        selectDrawTool("horizontalStraightLine");
      } else if (ev.altKey && ev.key.toLowerCase() === "a") {
        ev.preventDefault();
        openBorderTab("alerts");
      } else if (ev.shiftKey && ev.key.toLowerCase() === "t") {
        ev.preventDefault();
        submitOrder();
      } else if ((ev.ctrlKey || ev.metaKey) && (ev.key.toLowerCase() === "y" || (ev.shiftKey && ev.key.toLowerCase() === "z"))) {
        ev.preventDefault();
        redoLastDrawing();
      } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
        ev.preventDefault();
        undoLastDrawing();
      } else if (ev.key === " ") {
        ev.preventDefault();
        toggleReplay();
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        replayStep();
      }
    };
    const onKeyUp = (ev: KeyboardEvent) => {
      if (ev.key === "Control" || ev.key === "Meta") {
        setCtrlHeld(false);
        if (!magnetPinned) {
          applyMagnetModeToAll(getChartApi(), false);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [candles, cursorIdx, magnetPinned, side, entryPrice, slPrice, tpPrice, qty, showSettings, savedChartSettings]);

  const selectDrawTool = (tool: string) => {
    setActiveTool(tool);
    if (tool === "cursor") return;
    const id = startOverlayWithMagnet(getChartApi(), tool, magnetActive);
    if (id) {
      redoDrawingsRef.current = [];
      overlayStackRef.current.push(id);
      captureDrawingsFromChart(symbol);
    }
  };

  const undoLastDrawing = () => {
    const id = overlayStackRef.current.pop();
    if (id) {
      const ov = getChartApi()?.getOverlayById?.(id);
      if (ov?.name && Array.isArray(ov.points)) {
        redoDrawingsRef.current.push({ name: ov.name, points: ov.points.map((p: any) => ({ timestamp: p.timestamp, value: p.value })) });
      }
      getChartApi()?.removeOverlay?.(id);
      captureDrawingsFromChart(symbol);
    }
  };

  const redoLastDrawing = () => {
    const drawing = redoDrawingsRef.current.pop();
    if (!drawing) return;
    const id = getChartApi()?.createOverlay?.({ name: drawing.name, points: drawing.points,
      onDrawEnd: () => captureDrawingsFromChart(symbol),
      onPressedMoveEnd: () => captureDrawingsFromChart(symbol) });
    if (typeof id === "string") {
      overlayStackRef.current.push(id);
      captureDrawingsFromChart(symbol);
    }
  };

  // Non-passive Ctrl+Wheel smooth zoom around cursor (never triggers browser zoom)
  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const onWheel = (ev: WheelEvent) => {
      if (ev.ctrlKey || ev.metaKey) {
        ev.preventDefault();
        const api = getChartApi();
        if (api && typeof api.zoomAtCoordinate === "function") {
          const rect = el.getBoundingClientRect();
          api.zoomAtCoordinate(ev.deltaY < 0 ? 1.15 : 0.85, { x: ev.clientX - rect.left }, 120);
        }
      }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [preset, candles.length]);

  const switchPreset = (key: LayoutPresetKey) => {
    setPreset(key);
    const nextModel = Model.fromJson(buildLayoutPreset(key));
    setModel(nextModel);
    try {
      sessionStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(nextModel.toJson()));
    } catch {
      // ignore storage errors
    }
    if (renderTimerRef.current !== null) window.clearTimeout(renderTimerRef.current);
    const generation = generationRef.current;
    renderTimerRef.current = window.setTimeout(() => {
      if (generation !== generationRef.current) return;
      if (hostRef.current && candlesRef.current.length) {
        const bars = candlesRef.current;
        ++widgetGenerationRef.current;
        closeStream();
        kpRef.current = initChartWidget(hostRef.current, symbol, timeframe, source, bars);
        pushBars(bars, cursorRef.current, kpRef.current);
        setChartReady(n => n + 1);
      }
    }, 60);
  };

  const addNewChartTab = () => {
    const idx = extraChartCounterRef.current++;
    const activeSet = model.getActiveTabset() || model.getFirstTabSet();
    if (!activeSet) return;
    model.doAction(
      Actions.addNode(
        {
          type: "tab",
          component: "chart_extra",
          name: `Chart ${idx}`,
          config: { symbol, timeframe, source, group: primaryGroup, file_path: chartFileRef.current },
        },
        activeSet.getId(),
        DockLocation.RIGHT,
        -1,
        true
      )
    );
  };

  const ensureWorkspaceTab = (id: string) => {
    const node = model.getNodeById(id) as TabNode | undefined;
    if (!node || node.isInsideBorder() || node.isPoppedOut()) return;
    let centerCount = 0;
    model.visitNodes(n => {
      if (n.getType() === "tab" && !(n as TabNode).isInsideBorder() && !(n as TabNode).isPoppedOut()) centerCount++;
    });
    const parent = node.getParent();
    if (centerCount === 1 && parent?.getType() === "tabset") {
      model.doAction(Actions.addTab({ type: "tab", component: "workspace_empty", name: "Workspace" },
        parent.getId(), DockLocation.CENTER, -1, false));
    }
  };

  const restorePanel = (id: string) => {
    const node = model.getNodeById(id) as TabNode | undefined;
    if (!node) return;
    const target = model.getActiveTabset() || model.getFirstTabSet();
    if (!target) return;
    model.doAction(Actions.moveNode(id, target.getId(), DockLocation.CENTER, -1, true));
    const empty: string[] = [];
    model.visitNodes(n => { if (n.getType() === "tab" && (n as TabNode).getComponent() === "workspace_empty") empty.push(n.getId()); });
    empty.forEach(emptyId => model.doAction(Actions.deleteTab(emptyId)));
  };

  const panelWindowActions = (node: TabNode) => {
    const id = node.getId();
    const parent = node.getParent();
    const maximized = parent?.getType() === "tabset" && model.getMaximizedTabset()?.getId() === parent.getId();
    return {
      maximized,
      onMinimize: () => {
        model.doAction(Actions.updateNodeAttributes(id, { enableRenderOnDemand: false }));
        if (maximized && parent) model.doAction(Actions.maximizeToggle(parent.getId()));
        if (node.isInsideBorder()) {
          if (node.isSelected()) model.doAction(Actions.selectTab(id));
        } else {
          ensureWorkspaceTab(id);
          const border = model.getNodeById("border_right");
          if (border) model.doAction(Actions.moveNode(id, border.getId(), DockLocation.CENTER, -1, false));
        }
      },
      onMaximize: () => {
        if (node.isInsideBorder() || node.isPoppedOut()) restorePanel(id);
        const nextParent = model.getNodeById(id)?.getParent();
        if (nextParent?.getType() === "tabset") model.doAction(Actions.maximizeToggle(nextParent.getId()));
      },
      onClose: () => {
        ensureWorkspaceTab(id);
        if (node.getComponent() === "exec_deck" || node.getComponent() === "order_ticket") {
          chartDraftScopeRef.current = ""; setChartOrderDraft(false);
        }
        model.doAction(Actions.deleteTab(id));
      },
    };
  };

  const addPanelToLayout = (component: string, name: string) => {
    if (component === "chart") {
      const target = model.getActiveTabset() || model.getFirstTabSet();
      if (target) {
        model.doAction(Actions.addTab({ type: "tab", component, name: "Chart" }, target.getId(), DockLocation.CENTER, -1, true));
        const empty: string[] = [];
        model.visitNodes(n => { if (n.getType() === "tab" && (n as TabNode).getComponent() === "workspace_empty") empty.push(n.getId()); });
        empty.forEach(id => model.doAction(Actions.deleteTab(id)));
      }
      return;
    }
    setShowAddMenu(false);
    if (!["chart", "chart2", "chart_extra"].includes(component)) {
      let existing: string | undefined;
      model.visitNodes(node => {
        if (node.getType() === "tab" && (node as TabNode).getComponent() === component) existing = node.getId();
      });
      if (existing) {
        const node = model.getNodeById(existing) as TabNode;
        if (!node.isSelected()) model.doAction(Actions.selectTab(existing));
        return;
      }
    }
    const activeSet = model.getActiveTabset() || model.getFirstTabSet();
    const border = model.getNodeById(["tester", "builder", "ledger", "script_editor", "copy_trader"].includes(component) ? "border_bottom" : "border_right");
    if (!activeSet && !border) return;
    model.doAction(
      Actions.addNode(
        { type: "tab", component, name },
        border?.getId() || activeSet!.getId(),
        border ? DockLocation.CENTER : DockLocation.RIGHT,
        -1,
        true
      )
    );
  };

  const toggleProduct = (component: string, name: string) => {
    if ((component === "exec_deck" || component === "order_ticket") && !visibleProducts.includes(component)) startOrderDraft();
    let existing: TabNode | undefined;
    model.visitNodes(node => {
      if (node.getType() === "tab" && (node as TabNode).getComponent() === component) existing = node as TabNode;
    });
    if (!existing) { addPanelToLayout(component, name); return; }
    const tab = existing as TabNode;
    if (component === "chart") {
      if (tab.isInsideBorder() || tab.isPoppedOut()) restorePanel(tab.getId());
      else if (!tab.isSelected()) model.doAction(Actions.selectTab(tab.getId()));
      return;
    }
    if (tab.isSelected()) {
      model.doAction(tab.isInsideBorder() ? Actions.selectTab(tab.getId()) : Actions.deleteTab(tab.getId()));
    } else if (!tab.isSelected()) model.doAction(Actions.selectTab(tab.getId()));
  };

  const visibleProducts = React.useMemo(() => {
    const visible: string[] = [];
    model.visitNodes(node => {
      if (node.getType() === "tab" && (node as TabNode).isSelected()) {
        const key = (node as TabNode).getComponent();
        if (key) visible.push(key);
      }
    });
    return visible;
  }, [model, layoutRevision]);

  const depthVisible = visibleProducts.includes("dom") || visibleProducts.includes("exec_deck") && execTab === "dom";
  useEffect(() => {
    setDom(null);
    if (!visible || !depthVisible || source !== "binance" || chartEndDate || showReplayBar) return;
    refreshDom();
    const timer = window.setInterval(() => { if (!document.hidden) refreshDom(); }, 10000);
    return () => window.clearInterval(timer);
  }, [visible, depthVisible, source, symbol, timeframe, chartEndDate, showReplayBar]);

  const placePanel = (id: string, place: PanelPlacement) => {
    if (place === "float") {
      const current = model.getNodeById(id);
      if (!current || (current as TabNode).isPoppedOut()) return;
      model.doAction(Actions.popoutTab(id, "float"));
      const floating = model.getNodeById(id);
      const layoutId = floating?.getLayoutId();
      const parent = floating?.getParent();
      if (parent?.getType() === "tabset") model.doAction(Actions.updateNodeAttributes(parent.getId(), { enableTabStrip: false }));
      const bounds = document.querySelector<HTMLElement>(".dock-main")?.getBoundingClientRect();
      if (layoutId && bounds) {
        const width = Math.min(390, Math.max(220, bounds.width - 24));
        const height = Math.min(650, Math.max(180, bounds.height - 24));
        model.doAction(Actions.moveFloat(layoutId, new Rect(Math.max(0, (bounds.width - width) / 2),
          Math.max(0, (bounds.height - height) / 3), width, height)));
      }
      return;
    }
    const border = model.getNodeById(`border_${place}`);
    if (border) model.doAction(Actions.moveNode(id, border.getId(), DockLocation.CENTER, -1, true));
    else {
      const direction = place === "left" ? DockLocation.LEFT : place === "right" ? DockLocation.RIGHT : place === "top" ? DockLocation.TOP : DockLocation.BOTTOM;
      const root = model.getRootRow();
      if (root) model.doAction(Actions.moveNode(id, root.getId(), direction, -1, true));
    }
  };

  useEffect(() => {
    if (visible) return;
    if (liveTimerRef.current !== null) window.clearInterval(liveTimerRef.current);
    if (replayTimerRef.current !== null) window.clearInterval(replayTimerRef.current);
    liveTimerRef.current = null;
    replayTimerRef.current = null;
    closeStream();
    const clock = clockRef.current;
    if (clock.state === "running") publishClock({ ...clock, state: "paused" });
    setLiveOn(false);
  }, [visible]);

  const toggleLiveTick = () => {
    if (recoveryPreviewRef.current) {
      onToast(studioText("Local chart preview"), "info");
      return;
    }
    if (liveTimerRef.current !== null || clockRef.current.state === "running" && clockRef.current.mode === "stream") {
      if (liveTimerRef.current !== null) window.clearInterval(liveTimerRef.current);
      liveTimerRef.current = null;
      publishClock({ ...clockRef.current, state: "paused" });
      setLiveOn(false);
      return;
    }
    const clock = clockRef.current;
    if (!candlesRef.current.length || clock.mode === "replay" || clock.barClose === null) return;
    if (replayTimerRef.current !== null) window.clearInterval(replayTimerRef.current);
    replayTimerRef.current = null;
    replayGenerationRef.current++;
    setReplaying(false);
    publishClock({ ...clock, state: "running" });
    setLiveOn(true);
    onToast(studioText("Live display is visual only. Paper execution uses server chart bars."), "info");
    if (clock.mode === "stream") {
      if (clock.state === "stale" && wsRef.current) {
        const oldSocket = wsRef.current;
        wsRef.current = null;
        oldSocket.onmessage = null;
        oldSocket.close();
      }
      lastStreamEventMonoRef.current = performance.now();
      if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN && wsRef.current.readyState !== WebSocket.CONNECTING) {
        connectStreamRef.current?.();
      }
      return;
    }
    const generation = clock.generation;
    let pending = false;
    const stepMs = Math.max(50, tickRateMs);
    liveTimerRef.current = window.setInterval(async () => {
      const current = clockRef.current;
      if (pending || generation !== generationRef.current || current.mode !== "sim" || current.state !== "running") return;
      pending = true;
      try {
        const event = await apiPost("/api/chart/demo-step", {});
        if (generation !== generationRef.current || clockRef.current.state !== "running") return;
        const bars = candlesRef.current;
        if (!bars.length) return;
        const nextBar = event.bar;
        const copy = [...bars];
        if (Number(copy.at(-1)?.time) === Number(nextBar.time)) copy[copy.length - 1] = nextBar;
        else copy.push(nextBar);
        const open = Number(nextBar.time) * 1000;
        const close = Number(nextBar.close_time) * 1000;
        const asOf = Date.parse(event.as_of);
        const nextClock = updateChartClock(clockRef.current, {
          generation, sequence: clockRef.current.sequence + 1, barOpen: open, barClose: close, asOf,
        });
        candlesRef.current = copy;
        setCandles(copy);
        cursorRef.current = copy.length - 1;
        setCursorIdx(cursorRef.current);
        publishClock(nextClock);
        setTicksReceived(count => count + 1);
        const payload = {
          timestamp: open, open: Number(nextBar.open), high: Number(nextBar.high),
          low: Number(nextBar.low), close: Number(nextBar.close), volume: Number(nextBar.volume),
        };
        if (liveTickCbRef.current) liveTickCbRef.current(payload);
        else getChartApi()?.updateData?.(payload);
        setLiveQuoteOverride({ ticker: current.symbol, last: nextBar.close, high: nextBar.high, low: nextBar.low, volume: nextBar.volume });
        if (event.triggered?.length) {
          if (chartSettings.alertSound && event.triggered.some((a: any) => !a.muted)) playAlertChime();
          event.triggered.filter((a: any) => !a.muted).forEach((a: any) => onToast(studioText("ALERT: {0}", [a.message]), "warn"));
          refreshAlerts();
          refreshNotifications();
        }
      } catch {
        if (generation === generationRef.current) {
          publishClock({ ...clockRef.current, state: "stale" });
          setLiveOn(false);
        }
      } finally {
        pending = false;
      }
    }, stepMs);
  };

  const seekQueue = useRef<Promise<void>>(Promise.resolve());
  const seekReplay = (idx: number) => {
    stopWriters();
    closeStream();
    const bars = candlesRef.current;
    const bar = bars[idx];
    if (!bar) return;
    const generation = generationRef.current;
    seekQueue.current = seekQueue.current.then(async () => {
      if (generation !== generationRef.current) return;
      const snap = previewRef.current || recoveryPreviewRef.current
        ? null : await apiPost("/api/trade/replay-step", { bar_idx: idx });
      if (generation !== generationRef.current) return;
      if (snap) applyPaperSnapshot(snap);
    const current = clockRef.current;
    const open = Number(bar.time) * 1000;
    const close = bar.close_time == null ? null : Number(bar.close_time) * 1000;
    const base = createChartClock({ ...current, mode: "replay" });
    publishClock(updateChartClock(base, {
      generation: current.generation, sequence: 0, barOpen: open, barClose: close,
      asOf: close, closed: close !== null,
    }));
    cursorRef.current = idx;
    setCursorIdx(idx);
    setLiveQuoteOverride(null);
    pushBars(bars, idx);
    }).catch((error) => { onToast(error.message, "warn"); });
  };

  const replayStep = async () => {
    const bars = candlesRef.current;
    const next = cursorRef.current + 1;
    if (!bars.length || replayPendingRef.current) return;
    if (next >= bars.length) { stopWriters(); return; }
    const generation = generationRef.current;
    const replayGeneration = replayGenerationRef.current;
    replayPendingRef.current = true;
    try {
      const snap = previewRef.current || recoveryPreviewRef.current
        ? null : await apiPost("/api/trade/replay-step", { bar_idx: next });
      if (generation !== generationRef.current || replayGeneration !== replayGenerationRef.current) return;
      const idx = snap ? Number(snap.cursor_idx) : next;
      const bar = bars[idx];
      if (!bar) return;
      cursorRef.current = idx;
      setCursorIdx(idx);
      const clock = clockRef.current;
      const open = Number(bar.time) * 1000;
      const close = bar.close_time == null ? null : Number(bar.close_time) * 1000;
      publishClock(updateChartClock({ ...clock, mode: "replay", asOf: null }, {
        generation, sequence: clock.sequence + 1, barOpen: open, barClose: close, asOf: close, closed: close !== null,
      }));
      if (snap) applyPaperSnapshot(snap);
      if (snap && idx > 0) void checkPriceAlerts(Number(bars[idx - 1].close), Number(bar.close), "close", open, `bar:${bar.time}`);
      pushBars(bars, idx);
      if (snap && runnerStatus?.attached) {
        const m = await apiPost("/api/model-trader/step", { bar_idx: idx });
        if (generation !== generationRef.current || replayGeneration !== replayGenerationRef.current) return;
        setRunnerStatus(m.runner);
        applyPaperSnapshot(m.paper);
      }
    } catch (err: any) {
      if (generation === generationRef.current && replayGeneration === replayGenerationRef.current) onToast(err.message, "warn");
    } finally {
      replayPendingRef.current = false;
    }
  };

  const toggleReplay = () => {
    if (replayTimerRef.current !== null) {
      window.clearInterval(replayTimerRef.current);
      replayTimerRef.current = null;
      replayGenerationRef.current++;
      setReplaying(false);
      publishClock({ ...clockRef.current, state: "paused" });
    } else {
      stopWriters();
      closeStream();
      publishClock({ ...clockRef.current, mode: "replay", state: "running" });
      setReplaying(true);
      replayTimerRef.current = window.setInterval(replayStep, 280 / replaySpeed);
    }
  };

  const openReplayBar = () => {
    setSelectingReplayBar(false);
    if (showReplayBar) {
      stopWriters();
      setShowReplayBar(false);
      if (previewRef.current) void fetchChart();
      return;
    }
    stopWriters();
    closeStream();
    publishClock({ ...clockRef.current, mode: "replay", state: "paused" });
    setShowReplayBar(true);
  };

  useEffect(() => {
    if (!selectingReplayBar || !showReplayBar) return;
    const api = getChartApi();
    if (!api?.subscribeAction) return;
    const select = (data: any) => {
      const timestamp = Number(data?.timestamp ?? data?.data?.timestamp);
      const index = candlesRef.current.findIndex(b => Number(b.time) * 1000 === timestamp);
      if (index >= 0) { setSelectingReplayBar(false); seekReplay(index); }
    };
    api.subscribeAction(klinecharts.ActionType.OnCandleBarClick, select);
    return () => api.unsubscribeAction(klinecharts.ActionType.OnCandleBarClick, select);
  }, [selectingReplayBar, showReplayBar, chartReady]);

  const applyStrategyResult = (d: any) => {
    setTrades(d.trades || []);
    setEquityCurve(d.equity_curve || [100000]);
    if (d.valuation) setValuation(d.valuation);
    setTearsheet(d.tearsheet || null);
    setMonteCarlo(null);
  };
  const runBacktest = async () => {
    const bars = candlesRef.current.slice(0, cursorRef.current + 1);
    if (bars.length < 5) { onToast(studioText("Load at least five chart bars"), "warn"); return; }
    if (testerStrategy === "custom" && !strategyDraft) {
      addPanelToLayout("builder", "Strategy Builder");
      return;
    }
    try {
      const d = testerStrategy === "custom"
        ? await apiPost("/api/strategy/backtest", { ...strategyDraft, candles: bars })
        : await apiPost("/api/backtest/run", {
          strategy: testerStrategy, initial_equity: 100000, risk_per_trade_pct: 0.01,
          rr_ratio: 2.0, candles: bars,
        });
      applyStrategyResult(d);
      onToast(studioText("Backtest: {0} trades · PnL ${1}", [(d.trades || []).length, d.valuation.net_pnl_usd]), "ok");
    } catch (err: any) { onToast(err.message, "warn"); }
  };

  const submitOrder = async (override?: { side?: "long" | "short"; type?: "market" | "limit" | "stop"; price?: number; qty?: number }) => {
    if (loadedSourceRef.current?.generation !== generationRef.current) {
      onToast(studioText("Loading market data"), "info");
      return;
    }
    if (autoSize && (sizePreview?.inputKey !== sizingKey || sizePreview.qty !== qty ||
        (override?.qty !== undefined && override.qty !== qty) ||
        (override?.side !== undefined && override.side !== side) ||
        (override?.price !== undefined && override.price !== Number(ordType === "market" ? orderQuote : entryPrice)))) {
      onToast(studioText("Calculate position size again before placing the order"), "warn");
      return;
    }
    if (previewRef.current || recoveryPreviewRef.current) {
      openBorderTab("order_ticket");
      onToast(studioText(capabilities?.paper_supported ? "Enable paper trading on the chart first" : "Paper trading is unavailable for this account and symbol"), "info");
      return;
    }
    const orderSide = override?.side ?? side;
    const orderType = override?.type ?? ordType;
    const quote = orderQuote;
    const reference = Number(ordType === "market" ? quote : entryPrice);
    const price = orderType === "market" ? quote : override?.price ?? entryPrice;
    try {
      const ticket = paperOrderTicket({
        side: orderSide, type: orderType, price, quote, qty: override?.qty ?? qty, step: ticketContext.current.step,
        stop: slPrice, target: tpPrice, reference, referenceSide: side,
        adaptBracket: orderSide !== side || price !== reference,
      });
      if (![ticket.entry_price, ticket.stop_price, ticket.target_price].every(p => isPriceOnTick(p, instrumentTickSize))) {
        onToast(studioText("Price must match the instrument tick size"), "warn");
        return;
      }
      const snap = ticket.action === "open"
        ? await tradePost("/api/trade/manual", ticket)
        : await tradePost("/api/trade/pending", { ...ticket, trigger_price: ticket.entry_price });
      applyPaperSnapshot(snap);
      chartDraftScopeRef.current = "";
      setChartOrderDraft(false);
      onToast(`${ticket.action === "open" ? "Opened" : "Queued"} ${orderSide.toUpperCase()} @ ${price.toFixed(2)}`, "ok");
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  function startOrderDraft() {
    const quote = orderQuote;
    if (chartLoading || !candles.length || !Number.isFinite(quote) || quote <= 0 ||
        loadedSourceRef.current?.generation !== generationRef.current) return;
    const entry = Number(ordType === "market" ? quote : entryPrice);
    const direction = side === "long" ? 1 : -1;
    const distance = Math.max(10 ** -pricePrecision, entry * 0.003);
    if (!(slPrice > 0 && (entry - slPrice) * direction > 0))
      setSlPrice(snapPrice(entry - direction * distance, instrumentTickSize, pricePrecision));
    if (!(tpPrice > 0 && (tpPrice - entry) * direction > 0))
      setTpPrice(snapPrice(entry + direction * distance * 2, instrumentTickSize, pricePrecision));
    chartDraftScopeRef.current = chartOrderScope(ticketContext.current.accountId, source, symbol, timeframe, chartFileRef.current || "");
    setChartOrderDraft(true);
  }

  const prepareChartOrder = (next: "long" | "short") => {
    if (loadedSourceRef.current?.generation !== generationRef.current) return;
    if (chartSettings.instantOrderPlacement) {
      void submitOrder({ side: next, type: "market", price: orderQuote });
      return;
    }
    const quote = orderQuote;
    const reference = Number(ordType === "market" ? quote : entryPrice);
    const oldDirection = side === "long" ? 1 : -1;
    const direction = next === "long" ? 1 : -1;
    const stopDistance = (reference - slPrice) * oldDirection;
    const targetDistance = (tpPrice - reference) * oldDirection;
    setSide(next); setOrdType("market"); setEntryPrice(quote);
    chartDraftScopeRef.current = chartOrderScope(ticketContext.current.accountId, source, symbol, timeframe, chartFileRef.current || "");
    setChartOrderDraft(true);
    const distance = Math.max(10 ** -pricePrecision, quote * 0.003);
    setSlPrice(snapPrice(quote - direction * (stopDistance > 0 ? stopDistance : distance), instrumentTickSize, pricePrecision));
    setTpPrice(snapPrice(quote + direction * (targetDistance > 0 ? targetDistance : distance * 2), instrumentTickSize, pricePrecision));
    openBorderTab("order_ticket");
  };

  const prepareDomOrder = (next: "long" | "short", type: "limit" | "stop", price: number) => {
    if (loadedSourceRef.current?.generation !== generationRef.current || !Number.isFinite(price) || price <= 0) return;
    const direction = next === "long" ? 1 : -1;
    const distance = Math.max(10 ** -pricePrecision, price * 0.003);
    setSide(next); setOrdType(type); setEntryPrice(price);
    setSlPrice(snapPrice(price - direction * distance, instrumentTickSize, pricePrecision));
    setTpPrice(snapPrice(price + direction * distance * 2, instrumentTickSize, pricePrecision));
    chartDraftScopeRef.current = chartOrderScope(ticketContext.current.accountId, source, symbol, timeframe, chartFileRef.current || "");
    setChartOrderDraft(true);
    setExecTab("order");
    openBorderTab("order_ticket");
  };

  const toggleIndicator = (name: string) => {
    const api = getChartApi();
    if (!api) return;
    const current = indicatorsRef.current;
    if (current.includes(name)) {
      const panes = api.getIndicatorByPaneId?.();
      if (panes instanceof Map) for (const [pane, entries] of panes) {
        if (entries instanceof Map && entries.has(name)) api.removeIndicator(pane, name);
      }
    } else {
      const main = ["EMA", "SMA"].includes(name);
      api.createIndicator?.(name, main, main ? { id: "candle_pane" } : undefined);
    }
    const next = current.includes(name) ? current.filter(n => n !== name) : [...current, name];
    indicatorsRef.current = next; setIndicators(next);
    try { localStorage.setItem("qrl_studio_indicators_v1", JSON.stringify(next)); } catch { /* storage unavailable */ }
  };

  const applyTicketBracket = (stopPoints: number, targetPoints: number) => {
    const ref = Number(ordType === "market" ? orderQuote : entryPrice);
    if (!candles.length || !Number.isFinite(ref) || ref <= 0) return;
    const direction = side === "long" ? 1 : -1;
    setEntryPrice(ref);
    setSlPrice(snapPrice(ref - direction * stopPoints, instrumentTickSize, pricePrecision));
    setTpPrice(snapPrice(ref + direction * targetPoints, instrumentTickSize, pricePrecision));
  };

  const handleRightClick = (ev: React.MouseEvent<HTMLDivElement>) => {
    ev.preventDefault();
    let price = Number(lastPrice);
    const api = getChartApi();
    const rect = ev.currentTarget.getBoundingClientRect();
    const y = ev.clientY - rect.top;
    if (api && typeof api.convertFromPixel === "function") {
      try {
        const res = api.convertFromPixel([{ y }], { paneId: "candle_pane" });
        const val = Array.isArray(res) ? res[0]?.value : res?.value;
        if (typeof val === "number" && Number.isFinite(val)) price = Number(val.toFixed(pricePrecision));
      } catch {
        // fallback
      }
    }
    setCtxMenu({ x: ev.clientX, y: ev.clientY, price });
  };

  const exportCsv = () => {
    const header = "trade_id,mode,side,entry_price,exit_price,qty,pnl_usd,r_multiple,exit_reason\n";
    const rows = trades
      .map((t) => `${t.trade_id},${t.mode},${t.side},${t.entry_price},${t.exit_price},${t.qty},${t.pnl_usd},${t.r_multiple},${t.exit_reason}`)
      .join("\n");
    const blob = new Blob([header + rows], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${symbol}_trades.csv`;
    a.click();
  };

  function openWatchlistIntent(ticker: string, src: string, kind: "trade" | "alert") {
    const change = ticker !== symbol || src !== source || Boolean(chartEndDate);
    watchlistIntent.current = { symbol: ticker, source: src, kind, generation: generationRef.current + (change ? 1 : 0) };
    if (change) void fetchChart({ symbol: ticker, source: src, latest: true,
      timeframe: src === "yfinance" && !["M1", "M5", "M15", "M30", "H1", "D1", "W1", "MN1"].includes(timeframe) ? "M15" : timeframe });
    setWatchlistIntentRevision(n => n + 1);
  }

  useEffect(() => {
    const intent = watchlistIntent.current;
    if (!intent || chartLoading) return;
    if (generationRef.current < intent.generation || symbol !== intent.symbol || source !== intent.source || chartError) {
      watchlistIntent.current = null; return;
    }
    if (loadedSourceRef.current?.generation !== generationRef.current || !candles.length) return;
    if (intent.kind === "trade" && !paperActive) {
      if (chartError || capabilities && !capabilities.paper_supported) watchlistIntent.current = null;
      return;
    }
    watchlistIntent.current = null;
    if (intent.kind === "trade") {
      chartDraftScopeRef.current = "";
      startOrderDraft(); openBorderTab("order_ticket");
    } else {
      setAlPrice(orderQuote); openBorderTab("alerts");
    }
  }, [watchlistIntentRevision, chartLoading, chartReady, symbol, source, chartError, paperActive, capabilities, orderQuote]);

  const renderWatchlist = () => (
    <WatchlistPanel
      activeSymbol={symbol}
      accountRevision={accountSwitchNonce}
      liveQuoteOverride={liveQuoteOverride}
      onSelectSymbol={(ticker, src) => void fetchChart({ symbol: ticker, source: src, latest: true })}
      onQuickTrade={(ticker, _last, src) => openWatchlistIntent(ticker, src, "trade")}
      onQuickAlert={(ticker, _last, src) => openWatchlistIntent(ticker, src, "alert")}
    />
  );

  const renderAlerts = () => (
    <div className="dock-pane-pad">
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
        <b>{studioText("Price Alerts (")}{alerts.length})</b>
        <span className="badge b-info">{symbol}</span>
      </div>
      <div className="form-grid">
        <select value={alCond} onChange={(e) => setAlCond(e.target.value)}>
          <option value="crosses_above">{studioText("Crosses Above")}</option>
          <option value="crosses_below">{studioText("Crosses Below")}</option>
          <option value="greater_than">&gt;=</option>
          <option value="less_than">&lt;=</option>
        </select>
        <input type="number" step="0.01" value={alPrice} onChange={(e) => setAlPrice(Number(e.target.value))} />
      </div>
      {["yfinance", "binance"].includes(source) ? <p className="muted">
        {studioText("Market alerts check closed bars while the terminal is open.")}
      </p> : <div className="form-grid">
        <select aria-label={studioText("Alert observation")} value={alertObservation} onChange={e => setAlertObservation(e.target.value as typeof alertObservation)}>
          <option value="close">{studioText("Bar close")}</option><option value="tick">{studioText("Tick")}</option>
        </select>
      </div>}
      <input value={alMsg} onChange={(e) => setAlMsg(e.target.value)} style={{ width: "100%", marginTop: 6 }} />
      <button
        className="btn btn-ok btn-sm"
        style={{ marginTop: 6, width: "100%" }}
        onClick={() =>
          apiPost("/api/alerts/rules", { symbol, condition: alCond, target_price: alPrice, message: alMsg,
            source: clockRef.current.sourceId, scope: ["yfinance", "binance"].includes(source) ? "live" : source === "demo" ? "demo" : "replay",
            observation: ["yfinance", "binance"].includes(source) ? "close" : alertObservation, timeframe,
            max_age_seconds: 7200,
            stream_id: source === "local_csv" ? chartFileRef.current || "" : "" }).then(
            () => {
              refreshAlerts();
              onToast(studioText("Alert @ {0}", [alPrice]), "ok");
            }
          ).catch((e: any) => onToast(e.message, "warn"))
        }
      >{studioText("Create Alert")}</button>
      <div className="scroll-box" style={{ marginTop: 8 }}>
        <table className="grid">
          <tbody>
            {alerts.map((a) => (
              <tr key={a.alert_id}>
                <td>{a.symbol} · {a.source}/{a.scope} · {a.condition} {a.target_price}</td>
                <td><span className={`badge ${a.active ? "b-ok" : "b-warn"}`}>{a.active ? studioText("ON") : studioText("HIT")}</span></td>
                <td><button className="btn btn-sec btn-sm" onClick={() =>
                  apiPost("/api/alerts/rules/mute", { alert_id: a.alert_id, muted: !a.muted }).then(refreshAlerts)
                }>{a.muted ? studioText("Unmute") : studioText("Mute")}</button></td>
                <td>
                  <button
                    className="btn btn-bad btn-sm"
                    onClick={() => apiPost("/api/alerts/rules/delete", { alert_id: a.alert_id }).then(refreshAlerts)}
                  >
                    &times;
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <b>{studioText("Notification center")}</b>
      {notifications.map(n => <div key={n.id} className="ctx-item">
        <button className="btn btn-sec btn-sm" onClick={() => {
          apiPost("/api/alerts/event-view", { id: n.id }).then(setAlertView)
            .catch(e => onToast(e.message, "warn"));
        }}>{n.message} · {n.source}/{n.scope}</button>
        <button className="btn btn-sec btn-sm" onClick={() =>
          apiPost("/api/alerts/notifications/hide", { id: n.id }).then(refreshNotifications)}>{studioText("Hide")}</button>
      </div>)}
    </div>
  );

  const renderNews = () => (
    <div className="dock-pane-pad">
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
        <b>{studioText("Economic Calendar")}</b>
        <span className="badge b-warn">{studioText("USD")}</span>
      </div>
      <div className="scroll-box">
        <table className="grid">
          <tbody>
            {newsEvents.slice(-30).reverse().map((ev, i) => (
              <tr key={i}>
                <td style={{ fontSize: 10.5, whiteSpace: "nowrap" }}>{ev.utc_time || ev.timestamp_utc || ev.date}</td>
                <td style={{ fontSize: 11 }}>{ev.summary || ev.event || ev.title}</td>
                <td><button className="btn btn-sec btn-sm" onClick={() =>
                  apiPost("/api/alerts/news/watch", { event_hash: ev.event_hash, symbol,
                    source: clockRef.current.sourceId, timeframe,
                    scope: clockRef.current.mode === "stream" ? "live" : clockRef.current.mode === "sim" ? "demo" : "replay",
                    stream_id: source === "local_csv" ? chartFileRef.current || "" : "" })
                    .then(() => onToast(studioText("Calendar event watched"), "ok"))
                    .catch(e => onToast(e.message, "warn"))}>{studioText("Watch")}</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );

  const renderOrderTicket = () => {
    const effEntry = ordType === "market" ? orderQuote : entryPrice;
    const riskDist = Math.abs(effEntry - slPrice);
    const pointValue = Number(capabilities?.point_value || account.paper_point_value || 1);
    const usd = (value: number) => value.toLocaleString(studioNumberLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    const rrText = riskDist > 0 ? `1:${(Math.abs(tpPrice - effEntry) / riskDist).toFixed(2)}` : "-";
    const prec = pricePrecision;
    const isLocked = Boolean(account?.lockout_active);
    const invalidTick = Boolean(instrumentTickSize && [effEntry, slPrice, tpPrice]
      .some(p => p > 0 && !isPriceOnTick(p, instrumentTickSize)));
    const handleSideSwitch = (nextSide: "long" | "short") => {
      if (nextSide === side) { if (!chartOrderDraft) startOrderDraft(); return; }
      setSide(nextSide);
      const refEntry = Number(ordType === "market" ? orderQuote : entryPrice || orderQuote);
      const direction = nextSide === "long" ? 1 : -1;
      const slDist = side === "long" ? refEntry - slPrice : slPrice - refEntry;
      const tpDist = side === "long" ? tpPrice - refEntry : refEntry - tpPrice;
      const distance = Math.max(10 ** -prec, refEntry * 0.003);
      setSlPrice(snapPrice(refEntry - direction * (slDist > 0 ? slDist : distance), instrumentTickSize, prec));
      setTpPrice(snapPrice(refEntry + direction * (tpDist > 0 ? tpDist : distance * 2), instrumentTickSize, prec));
      chartDraftScopeRef.current = chartOrderScope(ticketContext.current.accountId, source, symbol, timeframe, chartFileRef.current || "");
      setChartOrderDraft(true);
    };
    const posIsLong = openPos ? String(openPos.side).toLowerCase() === "long" : true;
    const posEntry = openPos ? Number(openPos.entry_price) : 0;
    const posQty = openPos ? Number(openPos.qty || 1) : 0;
    const posUnrealized = Number(account.unrealized_pnl_usd || 0);
    return (
      <div className="dock-pane-pad">
        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
          <div className="ticket-heading"><b>{symbol}</b><small>{studioText("Order Ticket")}</small></div>
          <div style={{ display: "flex", gap: 5, alignItems: "center" }}>
            <span className="badge b-info">R:R {rrText}</span>
            {chartOrderDraft ? <button className="btn btn-sec btn-sm" onClick={() => { chartDraftScopeRef.current = ""; setChartOrderDraft(false); }}>{studioText("Cancel")}</button> :
              <button className="btn btn-sec btn-sm" disabled={chartLoading || !candles.length} onClick={startOrderDraft}>{studioText("Preview on chart")}</button>}
          </div>
        </div>
        {serverQuote && <small className="paper-quote-label" title={new Date(serverQuote.time * 1000).toISOString()}>
          {studioText("Paper · confirmed close")} · {studioText(serverQuote.timeKind === "open" ? "Bar opened {0}" : "Bar closed {0}", [new Date(serverQuote.time * 1000).toISOString().slice(0, 16).replace("T", " ") + " UTC"])}
        </small>}
        {previewRef.current && <div className="position-sizing">
          <small>{studioText(account.account_id === "configured_policy" ? "Select a supported demo account" : capabilities?.paper_supported ? "Connecting the selected paper account" : "Paper trading is unavailable for this account and symbol")}</small>
          {capabilities?.demo_supported && account.account_id === "configured_policy" && onSwitchAccount &&
            <button className="btn btn-sec btn-sm" onClick={() => void onSwitchAccount("acc_100k")}>{studioText("Switch to $100K demo account")}</button>}
          {capabilities?.paper_supported && chartError && !chartEndDate && !recoveryWorkspace &&
            <button className="btn btn-sec btn-sm" onClick={() => void fetchChart({ paper: true })}>{studioText("Retry")}</button>}
        </div>}
        {isLocked && (
          <div className="acct-pill acct-locked" style={{ marginBottom: 6, width: "100%", justifyContent: "center" }}>
            {account.breach_type
              ? studioText("BREACHED: {0} — RESET", [String(account.breach_type).toUpperCase()])
              : studioText("LOCKED: {0}", [account.lockout_reason || "manual_lockout"])}
          </div>
        )}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5, marginBottom: 6 }}>
          <button className={`btn btn-sm ${side === "long" ? "btn-ok" : "btn-sec"}`} onClick={() => handleSideSwitch("long")}>{studioText("Buy / Long")}</button>
          <button className={`btn btn-sm ${side === "short" ? "btn-bad" : "btn-sec"}`} onClick={() => handleSideSwitch("short")}>{studioText("Sell / Short")}</button>
        </div>
        <div className="order-type-tabs">{(["market", "limit", "stop"] as const).map(t => <button key={t} className={ordType === t ? "selected" : ""} onClick={() => setOrdType(t)}>{studioText(t === "market" ? "Market" : t === "limit" ? "Limit" : "Stop")}</button>)}</div>
        <div className="ticket-fields">
          <div className="field"><label htmlFor="ticket-entry">{studioText("Entry")}</label><input id="ticket-entry" type="number" readOnly={ordType === "market"} step={10 ** -pricePrecision} value={ordType === "market" ? Number(orderQuote.toFixed(prec)) : entryPrice} onChange={(e) => setEntryPrice(Number(e.target.value))} /></div>
          <b className="ticket-exits-heading">{studioText("Exit")}</b>
          <BracketField id="ticket-target" label={studioText("Take Profit")} price={tpPrice} entry={effEntry}
            qty={qty} pointValue={pointValue} tick={capabilities?.tick_size ?? null} direction={side === "long" ? 1 : -1}
            precision={pricePrecision} onChange={setTpPrice} />
          <BracketField id="ticket-stop" label={studioText("Stop Loss")} price={slPrice} entry={effEntry}
            qty={qty} pointValue={pointValue} tick={capabilities?.tick_size ?? null} direction={side === "long" ? -1 : 1}
            precision={pricePrecision} allowUsd={!autoSize} onChange={setSlPrice} />
        </div>
        <div className="position-sizing">
          <b>{studioText("Position sizing")}</b>
          <div className="form-grid">
            <div className="field"><label htmlFor="ticket-sizing">{studioText("Sizing method")}</label>
              <select id="ticket-sizing" value={autoSize ? sizeMode : "units"} onChange={e => {
                const mode = e.target.value;
                setSizePreview(null);
                if (mode === "units") { setAutoSize(false); return; }
                setSizeMode(mode as typeof sizeMode); setSizeAmount(mode === "percent_risk" ? 1 : mode === "cash_risk" ? 1000 : 10000);
                setAutoSize(true);
              }}>
                <option value="units">{studioText("Qty")}</option>
                <option value="percent_risk">{studioText("Risk percent")}</option>
                <option value="cash_risk">{studioText("Risk in USD")}</option>
                <option value="notional">{studioText("Position value in USD")}</option>
              </select>
            </div>
            <div className="field"><label htmlFor="ticket-qty">{!autoSize ? studioText("Qty") : sizeMode === "percent_risk" ? "%" : studioText("USD")}</label>
              <input id="ticket-qty" type="number" min="0" step={!autoSize ? ticketContext.current.step ?? "any" : "any"}
                value={!autoSize ? qty : sizeAmount} onChange={e => {
                  if (!autoSize) setQty(Number(e.target.value));
                  else { setSizeAmount(Number(e.target.value)); setSizePreview(null); }
                }} /></div>
          </div>
          {autoSize && sizePreview && <small>{studioText("Risk {0} USD · Value {1} USD", [sizePreview.risk_usd, sizePreview.notional_usd])}</small>}
          <small>{studioText("Paper value per price unit: {0} USD", [capabilities?.point_value || account.paper_point_value || 1])}</small>
          {effEntry > 0 && qty > 0 && <small>{studioText("Risk {0} USD · Value {1} USD", [
            usd(riskDist * qty * pointValue), usd(effEntry * qty * pointValue),
          ])}</small>}
        </div>
        <small className="bracket-oco-note">{studioText("OCO · When one exit fills, the other is canceled.")}</small>
        {invalidTick && <small role="alert">{studioText("Price must match the instrument tick size")}</small>}
        <div style={{ display: "flex", gap: 4, marginTop: 7 }}>
          <button
            id="btn-place-order"
            className={`order-submit ${side === "long" ? "buy" : "sell"}`}
            style={{ flex: 1.4 }}
            disabled={isLocked || chartLoading || !candles.length || invalidTick || (autoSize && sizePreview?.inputKey !== sizingKey)}
            onClick={() => submitOrder({ price: effEntry })}
          >{studioText(side === "long" ? "Buy" : "Sell")} · {symbol}</button>
          <button
            id="btn-reverse-order"
            className="btn btn-sec btn-sm"
            disabled={!openPos || isLocked}
            onClick={() =>
              tradePost("/api/trade/reverse", { bar_idx: cursorIdx, price: Number(lastPrice) })
                .then((snap) => {
                  applyPaperSnapshot(snap);
                  onToast(studioText("Position reversed"), "ok");
                })
                .catch((e: any) => onToast(e.message, "warn"))
            }
          >{studioText("Rev")}</button>
          <button id="btn-flat-order" className="btn btn-bad btn-sm" disabled={!openPos} onClick={() => tradePost("/api/trade/manual", { action: "close", bar_idx: cursorIdx, exit_price: Number(lastPrice) }).then(applyPaperSnapshot).catch((e: any) => onToast(e.message, "warn"))}>{studioText("Flat")}</button>
          <button
            id="btn-cancel-all-orders"
            className="btn btn-sec btn-sm"
            disabled={!pendingOrders.length}
            onClick={() => tradePost("/api/trade/pending/cancel-all").then((snap) => { applyPaperSnapshot(snap); onToast(studioText("Cancelled all working orders"), "info"); }).catch((e: any) => onToast(e.message, "warn"))}
          >{studioText("Cxl All")}</button>
        </div>
        {openPos && (
          <div
            id="active-position-card"
            className="banner banner-ok"
            style={{ marginTop: 8, padding: "6px 8px", fontSize: 11.5 }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
              <span className={`badge ${posIsLong ? "b-ok" : "b-bad"}`}>
                {posIsLong ? studioText("LONG") : studioText("SHORT")} {posQty}
              </span>
              <b className={posUnrealized >= 0 ? "pos" : "neg"}>
                {posUnrealized >= 0 ? "+$" : "-$"}{Math.abs(posUnrealized).toFixed(2)}
              </b>
            </div>
            <div className="muted" style={{ fontFamily: "ui-monospace, monospace", fontSize: 10.5 }}>{studioText("Entry: ")}{posEntry.toFixed(prec)}{studioText(" · Last: ")}{Number(lastPrice).toFixed(prec)}
              <br />{studioText("SL: ")}{openPos.stop_price ? Number(openPos.stop_price).toFixed(prec) : "-"}{studioText(" · TP: ")}{openPos.target_price ? Number(openPos.target_price).toFixed(prec) : "-"}
            </div>
            <div style={{ display: "flex", gap: 4, marginTop: 5, alignItems: "center" }}>
              <input type="number" step="0.01" value={modSl} onChange={(e) => setModSl(Number(e.target.value))} title={studioText("Modify SL")} style={{ width: "36%", fontSize: 10.5, padding: "2px 4px" }} />
              <input type="number" step="0.01" value={modTp} onChange={(e) => setModTp(Number(e.target.value))} title={studioText("Modify TP")} style={{ width: "36%", fontSize: 10.5, padding: "2px 4px" }} />
              <button
                className="btn btn-sec btn-sm"
                style={{ flex: 1, fontSize: 10 }}
                onClick={() =>
                  tradePost("/api/trade/brackets", { stop_price: modSl, target_price: modTp })
                    .then((snap) => { applyPaperSnapshot(snap); onToast(studioText("Updated SL/TP"), "ok"); })
                    .catch((e: any) => onToast(e.message, "warn"))
                }
              >{studioText("Apply")}</button>
            </div>
            <div style={{ display: "flex", gap: 4, marginTop: 5 }}>
              <button className="btn btn-sec btn-sm" style={{ flex: 1 }} onClick={() => tradePost("/api/trade/breakeven").then(applyPaperSnapshot)}>{studioText("BE")}</button>
              <button className="btn btn-sec btn-sm" style={{ flex: 1 }} onClick={() => tradePost("/api/trade/partial-close", { fraction: 0.5, bar_idx: cursorIdx, exit_price: Number(lastPrice) }).then(applyPaperSnapshot)}>50%</button>
              <button className="btn btn-sec btn-sm" style={{ flex: 1 }} disabled={isLocked} onClick={() => tradePost("/api/trade/reverse", { bar_idx: cursorIdx, price: Number(lastPrice) }).then(applyPaperSnapshot).catch((e: any) => onToast(e.message, "warn"))}>{studioText("Rev")}</button>
              <button className="btn btn-bad btn-sm" style={{ flex: 1 }} onClick={() => tradePost("/api/trade/manual", { action: "close", bar_idx: cursorIdx, exit_price: Number(lastPrice) }).then(applyPaperSnapshot)}>{studioText("Flat")}</button>
            </div>
          </div>
        )}
        {pendingOrders.length > 0 && (
          <div style={{ marginTop: 6, display: "flex", flexDirection: "column", gap: 3 }}>
            {pendingOrders.map((p) => (
              <div
                key={p.order_id}
                className="muted"
                style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 10.5, background: "var(--panel)", padding: "3px 6px", borderRadius: 4, border: "1px solid var(--border)" }}
              >
                <span>
                  <b>{String(p.order_type).toUpperCase()}</b> {String(p.side).toUpperCase()} {p.qty} @ {Number(p.trigger_price).toFixed(prec)}
                </span>
                <button
                  className="btn btn-bad btn-sm"
                  style={{ padding: "0 5px", lineHeight: 1.3 }}
                  title={studioText("Cancel pending order")}
                  onClick={() =>
                    tradePost("/api/trade/pending/cancel", { order_id: p.order_id })
                      .then(applyPaperSnapshot)
                      .catch((e: any) => onToast(e.message, "warn"))
                  }
                >
                  &times;
                </button>
              </div>
            ))}
          </div>
        )}
        <details className="ticket-costs"><summary>{studioText("Costs")}</summary><div style={{ display: "flex", gap: 4, marginTop: 8 }}>
          <input type="number" placeholder={studioText("Comm")} value={commPerUnit} onChange={(e) => setCommPerUnit(Number(e.target.value))} style={{ width: "33%" }} />
          <input type="number" placeholder={studioText("Slip")} value={slippagePts} onChange={(e) => setSlippagePts(Number(e.target.value))} style={{ width: "33%" }} />
          <button className="btn btn-sec btn-sm" style={{ flex: 1 }} onClick={() => apiPost("/api/trade/cost-model", { commission_per_unit: commPerUnit, slippage_points: slippagePts }).then((snap) => { applyPaperSnapshot(snap); onToast(studioText("Cost model updated"), "ok"); })}>{studioText("Costs")}</button>
        </div></details>
      </div>
    );
  };

  const domModeControl = () => <label className="dom-order-mode">{studioText("Order type")}
    <select value={domOrderType} onChange={e => setDomOrderType(e.target.value as "limit" | "stop")}>
      <option value="limit">{studioText("Limit")}</option><option value="stop">{studioText("Stop")}</option>
    </select></label>;

  const domTimestamp = () => dom?.as_of ? <small className="muted">
    {new Date(Number(dom.as_of) * 1000).toISOString().slice(0, 19).replace("T", " ")} {studioText("UTC")}
  </small> : null;

  const renderDom = () => (
    <div className="dock-pane-pad" id="topstepx-dom-panel">
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
        <b>{studioText("QRL DOM")}</b>
        <span className="badge b-info">{dom ? studioText("Binance") : studioText("Market depth unavailable")}</span>
      </div>
      {domModeControl()}
      {domTimestamp()}
      {dom && (
        <>
          {(dom.asks || []).map((a: any, i: number) => (
            <button
              key={`a${i}`}
              className="dom-row dom-ask"
              aria-label={studioText("Prepare {0} {1} at {2}", [studioText(domOrderType === "limit" ? "Sell" : "Buy"), studioText(domOrderType === "limit" ? "Limit" : "Stop"), Number(a.price).toFixed(pricePrecision)])}
              onClick={(ev) => {
                const stop = ev.shiftKey || domOrderType === "stop";
                prepareDomOrder(stop ? "long" : "short", stop ? "stop" : "limit", a.price);
              }}
            >
              <span /><span>{Number(a.price).toFixed(pricePrecision)}</span><span style={{ textAlign: "right" }}>{a.size}</span>
            </button>
          ))}
          <div className="dom-mid" id="dom-mid-price">{studioText("MID ")}{Number(dom.mid_price).toFixed(pricePrecision)}</div>
          {(dom.bids || []).map((b: any, i: number) => (
            <button
              key={`b${i}`}
              className="dom-row dom-bid"
              aria-label={studioText("Prepare {0} {1} at {2}", [studioText(domOrderType === "limit" ? "Buy" : "Sell"), studioText(domOrderType === "limit" ? "Limit" : "Stop"), Number(b.price).toFixed(pricePrecision)])}
              onClick={(ev) => {
                const stop = ev.shiftKey || domOrderType === "stop";
                prepareDomOrder(stop ? "short" : "long", stop ? "stop" : "limit", b.price);
              }}
            >
              <span>{b.size}</span><span>{Number(b.price).toFixed(pricePrecision)}</span><span />
            </button>
          ))}
        </>
      )}
    </div>
  );

  const renderCopilot = () => (
    <div className="dock-pane-pad">
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
        <b>{studioText("Model Auto-Trade Copilot")}</b>
        <span className={`badge ${runnerStatus?.attached ? "b-ok" : "b-warn"}`}>
          {runnerStatus?.attached ? runnerStatus.mode.toUpperCase() : studioText("DETACHED")}
        </span>
      </div>
      <div className="form-grid" style={{ marginBottom: 6 }}>
        <div className="field"><label>{studioText("Mode")}</label>
          <select value={runnerMode} onChange={(e) => setRunnerMode(e.target.value as any)}>
            <option value="signal_only">{studioText("SIGNAL ONLY")}</option>
            <option value="paper_auto">{studioText("PAPER AUTO")}</option>
            <option value="live_shadow_locked">{studioText("LIVE SHADOW (LOCKED)")}</option>
          </select>
        </div>
        <div className="field"><label>{studioText("Strategy")}</label>
          <select value={runnerStrategy} onChange={(e) => setRunnerStrategy(e.target.value)}>
            <option value="ema_fvg">{studioText("EMA + FVG")}</option>
            <option value="breakout">{studioText("5-Bar Breakout")}</option>
            <option value="mean_reversion">{studioText("Bollinger MR")}</option>
          </select>
        </div>
      </div>
      <div style={{ display: "flex", gap: 5 }}>
        <button className="btn btn-ok btn-sm" style={{ flex: 1 }} onClick={() => apiPost("/api/model-trader/attach", { mode: runnerMode, source: "auto_strategy", strategy_name: runnerStrategy, symbol }).then((s) => { setRunnerStatus(s); onToast(studioText("Copilot attached ({0})", [runnerMode]), "ok"); })}>{studioText("Attach")}</button>
        <button className="btn btn-sec btn-sm" onClick={() => apiPost("/api/model-trader/detach").then(setRunnerStatus)}>{studioText("Detach")}</button>
      </div>
      {runnerStatus?.recent_decisions?.length > 0 && (
        <div className="muted" style={{ marginTop: 8, fontFamily: "monospace", fontSize: 10.5 }}>
          {runnerStatus.recent_decisions.slice(-5).reverse().map((d: any, i: number) => (
            <div key={i}>#{d.bar_idx} <b>{d.action.toUpperCase()}</b> ({d.execution_note})</div>
          ))}
        </div>
      )}
    </div>
  );

  const renderTester = () => (
    <div className="dock-pane-pad" id="strategy-tester-panel">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap", marginBottom: 8 }}>
        <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
          <b>{studioText("Strategy Tester")}</b>
          <select aria-label={studioText("Strategy")} value={testerStrategy} onChange={(e) => setTesterStrategy(e.target.value)} style={{ padding: "2px 6px", fontSize: 11 }}>
            <option value="custom">{strategyDraft?.name || studioText("Custom strategy")}</option>
            <option value="ema_fvg">{studioText("EMA + FVG")}</option>
            <option value="breakout">{studioText("5-Bar Breakout")}</option>
            <option value="mean_reversion">{studioText("Bollinger MR")}</option>
          </select>
          <button className="btn btn-sec btn-sm" onClick={() => addPanelToLayout("builder", "Strategy Builder")}>{studioText("Edit strategy")}</button>
          <button id="btn-run-tester-backtest" className="btn btn-ok btn-sm" onClick={runBacktest}>{studioText("Run Backtest")}</button>
        </div>
        {onOpenStats && (
          <button id="btn-open-full-stats" className="btn btn-sec btn-sm" onClick={onOpenStats}>{studioText("Open Full Stats →")}</button>
        )}
      </div>
      {!tearsheet ? <div className="strategy-empty">
        <b>{studioText("No backtest results yet")}</b>
        <p>{studioText("Edit a strategy, then run it on the chart data.")}</p>
      </div> : <><div className="kpi-strip">
        {[
          ["Final Eq", `$${Number(valuation.final_equity).toLocaleString(studioNumberLocale())}`, "neu"],
          ["Net PnL", `${valuation.net_pnl_usd >= 0 ? "+$" : "-$"}${Math.abs(valuation.net_pnl_usd).toFixed(2)}`, valuation.net_pnl_usd >= 0 ? "pos" : "neg"],
          ["Max DD", `-${valuation.max_drawdown_pct}%`, valuation.max_drawdown_pct > 5 ? "neg" : "neu"],
          ["Sharpe", valuation.sharpe_ratio, valuation.sharpe_ratio >= 1 ? "pos" : "neu"],
          ["Win Rate", `${valuation.win_rate_pct}%`, valuation.win_rate_pct >= 50 ? "pos" : "neu"],
          ["PF", valuation.profit_factor, valuation.profit_factor >= 1.2 ? "pos" : "neu"],
        ].map(([l, v, c]) => (
          <div key={String(l)} className="kpi-box"><div className="lbl">{l}</div><div className={`val ${c}`}>{v}</div></div>
        ))}
      </div>
      {(tearsheet || monteCarlo) && (
        <div className="banner banner-ok" style={{ display: "flex", flexWrap: "wrap", gap: 12, justifyContent: "space-between" }}>
          {tearsheet && <span>{studioText("Streak W/L: ")}<b>{tearsheet.max_consecutive_wins}/{tearsheet.max_consecutive_losses}</b>{studioText(" · Avg W/L: ")}<b>${tearsheet.avg_win_usd}/${tearsheet.avg_loss_usd}</b></span>}
          {monteCarlo && <span>{studioText("MC(200x) p5/p50/p95: ")}<b>${monteCarlo.equity_p5} / ${monteCarlo.equity_p50} / ${monteCarlo.equity_p95}</b>{studioText(" · Ruin: ")}<b>{monteCarlo.risk_of_ruin_pct}%</b></span>}
        </div>
      )}
      <canvas ref={eqCanvasRef} height={110} style={{ width: "100%", height: 110, display: "block" }} /></>}
    </div>
  );

  const renderLedger = () => {
    const prec = pricePrecision;
    const livePosIsLong = openPos ? String(openPos.side).toLowerCase() === "long" : true;
    const livePosUpnl = Number(account.unrealized_pnl_usd || 0);
    return (
      <div className="dock-pane-pad" id="topstepx-bottom-console">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6, gap: 6, flexWrap: "wrap" }}>
          <div className="dock-subtabs">
            <button id="tab-bottom-positions" className={`dock-subtab ${bottomTab === "positions" ? "active" : ""}`} onClick={() => setBottomTab("positions")}>{studioText("Positions (")}{openPos ? 1 : 0})
            </button>
            <button id="tab-bottom-orders" className={`dock-subtab ${bottomTab === "orders" ? "active" : ""}`} onClick={() => setBottomTab("orders")}>{studioText("Working Orders (")}{pendingOrders.length})
            </button>
            <button id="tab-bottom-history" className={`dock-subtab ${bottomTab === "history" ? "active" : ""}`} onClick={() => setBottomTab("history")}>{studioText("Trade History (")}{trades.length})
            </button>
            <button id="tab-bottom-account" className={`dock-subtab ${bottomTab === "account" ? "active" : ""}`} onClick={() => setBottomTab("account")}>{studioText("Account & Rules")}</button>
          </div>
          <div style={{ display: "flex", gap: 4 }}>
            {bottomTab === "orders" && pendingOrders.length > 0 && (
              <button className="btn btn-bad btn-sm" onClick={() => tradePost("/api/trade/pending/cancel-all").then(applyPaperSnapshot)}>{studioText("Cancel All")}</button>
            )}
            {bottomTab === "history" && (
              <button className="btn btn-sec btn-sm" onClick={exportCsv}>{studioText("Export CSV")}</button>
            )}
          </div>
        </div>

        {bottomTab === "positions" && (
          <div className="scroll-box" style={{ maxHeight: 165 }}>
            <table className="grid">
              <thead><tr><th>{studioText("Symbol")}</th><th>{studioText("Side")}</th><th>{studioText("Qty")}</th><th>{studioText("Entry")}</th><th>{studioText("Last")}</th><th>{studioText("UPnL")}</th><th>{studioText("SL")}</th><th>{studioText("TP")}</th><th>{studioText("Actions")}</th></tr></thead>
              <tbody>
                {openPos ? (
                  <tr>
                    <td><b>{symbol}</b></td>
                    <td><span className={`badge ${livePosIsLong ? "b-ok" : "b-bad"}`}>{livePosIsLong ? studioText("LONG") : studioText("SHORT")}</span></td>
                    <td>{openPos.qty}</td>
                    <td>{Number(openPos.entry_price).toFixed(prec)}</td>
                    <td>{Number(lastPrice).toFixed(prec)}</td>
                    <td className={livePosUpnl >= 0 ? "pos" : "neg"}>{livePosUpnl >= 0 ? "+$" : "-$"}{Math.abs(livePosUpnl).toFixed(2)}</td>
                    <td>{Number(openPos.stop_price).toFixed(prec)}</td>
                    <td>{Number(openPos.target_price).toFixed(prec)}</td>
                    <td style={{ whiteSpace: "nowrap" }}>
                      <button className="btn btn-sec btn-sm" style={{ marginRight: 3 }} onClick={() => tradePost("/api/trade/breakeven").then(applyPaperSnapshot)}>{studioText("BE")}</button>
                      <button className="btn btn-sec btn-sm" style={{ marginRight: 3 }} disabled={Boolean(account?.lockout_active)} onClick={() => tradePost("/api/trade/reverse", { bar_idx: cursorIdx, price: Number(lastPrice) }).then(applyPaperSnapshot)}>{studioText("Rev")}</button>
                      <button className="btn btn-bad btn-sm" onClick={() => tradePost("/api/trade/manual", { action: "close", bar_idx: cursorIdx, exit_price: Number(lastPrice) }).then(applyPaperSnapshot)}>{studioText("Close")}</button>
                    </td>
                  </tr>
                ) : (
                  <tr><td colSpan={9} className="muted" style={{ textAlign: "center", padding: 14 }}>{studioText("No open positions.")}</td></tr>
                )}
              </tbody>
            </table>
          </div>
        )}

        {bottomTab === "orders" && (
          <div className="scroll-box" style={{ maxHeight: 165 }}>
            <table className="grid">
              <thead><tr><th>{studioText("ID")}</th><th>{studioText("Type")}</th><th>{studioText("Side")}</th><th>{studioText("Trigger")}</th><th>{studioText("SL")}</th><th>{studioText("TP")}</th><th>{studioText("Qty")}</th><th>{studioText("Action")}</th></tr></thead>
              <tbody>
                {pendingOrders.length ? pendingOrders.map((p) => (
                  <tr key={p.order_id}>
                    <td>{p.order_id}</td>
                    <td><b>{String(p.order_type).toUpperCase()}</b></td>
                    <td><span className={`badge ${p.side === "long" ? "b-ok" : "b-bad"}`}>{String(p.side).toUpperCase()}</span></td>
                    <td>{Number(p.trigger_price).toFixed(prec)}</td>
                    <td>{Number(p.stop_price).toFixed(prec)}</td>
                    <td>{Number(p.target_price).toFixed(prec)}</td>
                    <td>{p.qty}</td>
                    <td>
                      <button className="btn btn-bad btn-sm" onClick={() => tradePost("/api/trade/pending/cancel", { order_id: p.order_id }).then(applyPaperSnapshot)}>{studioText("Cancel")}</button>
                    </td>
                  </tr>
                )) : (
                  <tr><td colSpan={8} className="muted" style={{ textAlign: "center", padding: 14 }}>{studioText("No working orders. Click Bid/Ask on DOM to queue Limit/Stop orders.")}</td></tr>
                )}
              </tbody>
            </table>
          </div>
        )}

        {bottomTab === "history" && (
          <>
            <div className="scroll-box virtual-table-scroll" style={{ maxHeight: 145 }}
              ref={historyScrollRef} tabIndex={0} aria-label={studioText("Paper trade history")}>
              <table className="grid" aria-rowcount={trades.length + 1}>
                <thead><tr><th>#</th><th>{studioText("Mode")}</th><th>{studioText("Side")}</th><th>{studioText("Entry")}</th><th>{studioText("Exit")}</th><th>{studioText("Qty")}</th><th>{studioText("PnL")}</th><th>R</th><th>{studioText("Reason")}</th></tr></thead>
                {trades.length ? (
                  <VirtualTableBody scrollRef={historyScrollRef} count={trades.length} columns={9}
                    resetKey={String(account?.account_id || "")} renderRow={(index) => {
                    const t = trades[trades.length - 1 - index];
                    return <tr key={t.trade_id} className="virtual-table-row" aria-rowindex={index + 2}>
                      <td>{t.trade_id}</td><td>{t.mode}</td>
                      <td><span className={`badge ${t.side === "long" ? "b-ok" : "b-bad"}`}>{t.side.toUpperCase()}</span></td>
                      <td>{t.entry_price}</td><td>{t.exit_price}</td><td>{t.qty}</td>
                      <td className={t.pnl_usd >= 0 ? "pos" : "neg"}>{t.pnl_usd}</td>
                      <td className={t.pnl_usd >= 0 ? "pos" : "neg"}>{t.r_multiple}R</td><td>{t.exit_reason}</td>
                    </tr>;
                  }} />
                ) : (
                  <tbody>
                    <tr><td colSpan={9} className="muted" style={{ textAlign: "center", padding: 14 }}>{studioText("No closed trades yet.")}</td></tr>
                  </tbody>
                )}
              </table>
            </div>
            <div style={{ display: "flex", gap: 6, marginTop: 6 }}>
              <input value={journalTags} onChange={(e) => setJournalTags(e.target.value)} style={{ width: 120 }} placeholder={studioText("Tags")} />
              <input value={journalNote} onChange={(e) => setJournalNote(e.target.value)} style={{ flex: 1 }} placeholder={studioText("Post-trade journal note (DuckDB)...")} />
              <button className="btn btn-sm" onClick={() => apiPost("/api/journal", { trade_id: trades[trades.length - 1]?.trade_id || 0, symbol, side, pnl_usd: trades[trades.length - 1]?.pnl_usd || 0, tags: journalTags, note: journalNote }).then(() => { setJournalNote(""); refreshJournal(); onToast(studioText("Journal saved"), "ok"); })}>{studioText("Save")}</button>
            </div>
          </>
        )}

        {bottomTab === "account" && (
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center", fontSize: 11.5 }}>
            <span className="acct-pill"><span className="acct-pill-lbl">{studioText("Name")}</span>{account.account_name}</span>
            <span className="acct-pill"><span className="acct-pill-lbl">{studioText("Start")}</span>${Number(account.initial_equity).toLocaleString(studioNumberLocale())}</span>
            <span className="acct-pill"><span className="acct-pill-lbl">{studioText("Balance")}</span>${Number(account.balance).toLocaleString(studioNumberLocale())}</span>
            <span className="acct-pill"><span className="acct-pill-lbl">{studioText("RPnL")}</span>${Number(account.realized_pnl_usd).toFixed(2)}</span>
            <span className="acct-pill"><span className="acct-pill-lbl">{studioText("DLL")}</span>${Number(account.dll_remaining_usd).toFixed(0)} / ${Number(account.daily_loss_limit_usd).toFixed(0)}</span>
            <span className="acct-pill"><span className="acct-pill-lbl">{studioText("MLL")}</span>${Number(account.mll_remaining_usd).toFixed(0)} / ${Number(account.trailing_max_dd_usd).toFixed(0)}</span>
            <span className="acct-pill"><span className="acct-pill-lbl">{studioText("Target")}</span>{account.target_progress_pct}{studioText("% of $")}{Number(account.profit_target_usd).toLocaleString(studioNumberLocale())}</span>
            <button className="btn btn-sec btn-sm" onClick={() => setShowAccountModal(true)}>{studioText("Configure / Reset")}</button>
          </div>
        )}
      </div>
    );
  };

  function fitChartRange(range: ChartRange) {
    const api = getChartApi(), bars = candlesRef.current;
    if (!api || !bars.length) return;
    const count = Math.max(2, barsInRange(bars, range));
    const width = api.getSize?.("candle_pane")?.width;
    if (width) api.setBarSpace(Math.max(1, Math.min(50, (width - 20) / count)));
    api.scrollToRealTime?.();
  }

  function selectChartRange(range: ChartRange) {
    const bars = candlesRef.current;
    if (!bars.length) return;
    setSelectedRange(range);
    const end = Number(bars[bars.length - 1].time) * 1000;
    const first = Number(bars[0].time) * 1000;
    const tolerance = source === "yfinance" ? (range === "1D" ? 0 : 2 * 86400000) : 0;
    if (source !== "local_csv" && (range === "All" || first > rangeStartMs(range, end) + tolerance)) {
      pendingRange.current = range;
      const nextTimeframe = rangeTimeframe(range, source);
      const canBind = paperActive && (!(openPos || pendingOrders.length) || nextTimeframe === timeframe);
      void fetchChart({ timeframe: nextTimeframe, limit: 2000, range,
        ...(canBind ? { paper: true } : {}), ...(chartEndDate ? { end_date: chartEndDate } : { latest: true }) });
    } else fitChartRange(range);
  }

  useEffect(() => {
    if (pendingRange.current) {
      fitChartRange(pendingRange.current);
      pendingRange.current = null;
    }
  }, [chartReady]);

  const renderPrimaryChart = () => (
    <div className="chart-pane-root" data-paper-active={paperActive} onContextMenu={handleRightClick}>
      <div className="chart-canvas-wrap" style={{ backgroundColor: chartSettings.backgroundColor }}>
        {inspectTrade && (
          <div className="trade-inspect-banner" id="trade-inspect-banner">
            <span>
              <b>{studioText("Trade Replay #")}{inspectTrade.trade_id}</b> ·{" "}
              <span className={`badge ${inspectTrade.side === "long" ? "b-ok" : "b-bad"}`}>
                {String(inspectTrade.side).toUpperCase()}
              </span>{" "}
              {Number(inspectTrade.entry_price).toFixed(pricePrecision)} →{" "}
              {Number(inspectTrade.exit_price).toFixed(pricePrecision)} ·{" "}
              <b className={Number(inspectTrade.pnl_usd) >= 0 ? "pos" : "neg"}>
                {Number(inspectTrade.pnl_usd) >= 0 ? "+$" : "-$"}{Math.abs(Number(inspectTrade.pnl_usd)).toFixed(2)}
              </b>{" "}
              ({inspectTrade.r_multiple}R · {inspectTrade.exit_reason})
            </span>
            <button
              id="btn-clear-trade-replay"
              className="btn btn-sec btn-sm"
              onClick={() => onClearInspectTrade?.()}
            >{studioText("Clear Replay")}</button>
          </div>
        )}
        {chartSettings.watermarkShow && chartSettings.watermarkText && (
          <div className="chart-watermark-layer" aria-hidden="true" style={{ opacity: chartSettings.watermarkOpacity }}>
            {chartSettings.watermarkText} · {symbol}
          </div>
        )}
        <div className="qrl-chart-status" style={{ display: "flex", flexWrap: "wrap", gap: 8, padding: "3px 90px 3px 8px", fontSize: 11, color: "var(--text)", fontVariantNumeric: "tabular-nums" }}>
          {chartSettings.showSymbol && <b>{symbol} · {timeframe}</b>}
          {chartSettings.showSource && <span>{source === "demo" ? studioText("Demo · synthetic") : source === "yfinance" ? "Yahoo" : source === "binance" ? "Binance" : studioText("Local historical data")}</span>}
          {chartSettings.showSymbol && <span>{priceUnit ? studioText(priceUnit) : studioText("Price unit unknown")}</span>}
          {statusValues(candles[cursorIdx], candles[cursorIdx - 1], chartSettings, pricePrecision).map(v => (
            <span key={v.label}><span className="muted">{v.label} </span>{v.value}</span>
          ))}
          {chartSettings.showSessionBreaks && !candles.some(c => c.session_id != null || c.session_open === true) && (
            <span className="muted">{studioText("Session calendar unavailable")}</span>
          )}
          {chartSettings.showExecutions && trades.some(t => !t.symbol) && (
            <span className="muted">{studioText("Execution symbol unavailable")}</span>
          )}
        </div>
        <div className="chart-sub-toolbar">
        <div style={{ display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap" }}>
          <button
            id="btn-toggle-buysell"
            className={`draw-chip ${chartSettings.showBuySellButtons ? "active" : ""}`}
            title={studioText("Show/Hide on-chart Buy/Sell buttons")}
            onClick={() =>
              commitChartSettings({ ...chartSettings, showBuySellButtons: !chartSettings.showBuySellButtons })
            }
          >{studioText("Buy/Sell")}</button>
          {chartSettings.showBuySellButtons && (
            <div className="floating-trade-pill" id="onchart-buysell-pill">
              <button className="floating-sell" disabled={chartLoading || !candles.length || Boolean(account?.lockout_active)} onClick={() => prepareChartOrder("short")}>{studioText("SELL ")}{candles.length && !chartLoading ? orderQuote.toFixed(pricePrecision) : "—"}
              </button>
              <input
                type="number"
                step={ticketContext.current.step ?? "any"}
                min={ticketContext.current.step ?? 0}
                value={qty}
                onChange={(e) => { setAutoSize(false); setQty(Number(e.target.value)); }}
                style={{ width: 42, padding: "2px 4px", fontSize: 11, textAlign: "center" }}
                title={studioText("Quick Qty")}
              />
              <button className="floating-buy" disabled={chartLoading || !candles.length || Boolean(account?.lockout_active)} onClick={() => prepareChartOrder("long")}>{studioText("BUY ")}{candles.length && !chartLoading ? orderQuote.toFixed(pricePrecision) : "—"}
              </button>
              {serverQuote && <small className="paper-quote-label" title={new Date(serverQuote.time * 1000).toISOString()}>{studioText("Paper · confirmed close")}</small>}
              {openPos && (
                <span className="inline-pos-actions">
                  <button className="draw-chip" title={studioText("Move SL to Breakeven")} onClick={() => tradePost("/api/trade/breakeven").then(applyPaperSnapshot)}>{studioText("BE")}</button>
                  <button className="draw-chip" disabled={Boolean(account?.lockout_active)} title={studioText("Reverse Position")} onClick={() => tradePost("/api/trade/reverse", { bar_idx: cursorIdx, price: Number(lastPrice) }).then(applyPaperSnapshot)}>{studioText("Rev")}</button>
                  <button className="draw-chip" title={studioText("Close Position")} onClick={() => tradePost("/api/trade/manual", { action: "close", bar_idx: cursorIdx, exit_price: Number(lastPrice) }).then(applyPaperSnapshot)}>{studioText("× Close")}</button>
                </span>
              )}
            </div>
          )}
        </div>


      </div>
        <div className="chart-workspace-body">
          <ChartDrawingTools active={activeTool} magnet={magnetActive} onSelect={selectDrawTool}
            onMagnet={() => { const next = !magnetPinned; setMagnetPinned(next); applyMagnetModeToAll(getChartApi(), next || ctrlHeld); }}
            onUndo={undoLastDrawing} onClear={() => {
              const api = getChartApi();
              for (const id of overlayStackRef.current) { try { api?.removeOverlay?.(id); } catch { /* missing overlay */ } }
              overlayStackRef.current = []; persistDrawings(symbol, []);
              syncOrderOverlays(openPosRef.current, pendingOrdersRef.current, Number(lastPrice));
            }} />
          <div id="kline-pro-host" ref={hostRef} className="kline-host" />
          <ChartPriceCountdown host={hostRef} chart={() => getChartApi()} price={Number(lastPrice)}
            barOpen={chartClock.barOpen} timeframe={timeframe}
            active={chartSettings.showCountdown && source === "binance" && !chartEndDate && liveOn && chartClock.state === "running"} />
        </div>
        {chartOrderDraft && !recoveryWorkspace && candles.length > 0 && <ChartOrderDraft
          host={hostRef} chart={() => getChartApi()} revision={chartReady + layoutRevision} precision={pricePrecision}
          side={side} qty={qty} pointValue={Number(capabilities?.point_value || account.paper_point_value || 0)} locale={studioNumberLocale()}
          levels={[
            { key: "entry", price: Number(ordType === "market" ? orderQuote : entryPrice), label: `${studioText(side === "long" ? "Buy" : "Sell")} ${qty} · ${symbol}`, color: "#4085ff",
              movable: ordType !== "market", onChange: value => setEntryPrice(snapPrice(value, instrumentTickSize, pricePrecision)) },
            { key: "stop", price: slPrice, label: studioText("Stop Loss"), color: "#f59e0b", movable: true,
              onChange: value => { const entry = Number(ordType === "market" ? orderQuote : entryPrice); if (side === "long" ? value < entry : value > entry) setSlPrice(snapPrice(value, instrumentTickSize, pricePrecision)); } },
            { key: "target", price: tpPrice, label: studioText("Take Profit"), color: "#26a69a", movable: true,
              onChange: value => { const entry = Number(ordType === "market" ? orderQuote : entryPrice); if (side === "long" ? value > entry : value < entry) setTpPrice(snapPrice(value, instrumentTickSize, pricePrecision)); } },
          ]} />}
      </div>
      <div className="chart-bottom-bar">
        {chartSettings.showCountdown && (
          <div className="chart-countdown-badge" id="chart-countdown-badge" title={studioText("Countdown to bar close · timeframe · tick cadence")} data-ticks={ticksReceived} data-tf={timeframe}>
            <span className={liveOn ? "dot-ok" : "dot-warn"} />
            <span id="chart-countdown-tf">{timeframe}</span>
            <span className="chart-countdown-sep">·</span>
            <span id="chart-countdown-price">{Number(lastPrice).toFixed(pricePrecision)}</span>
            <span className="chart-countdown-sep">·</span>
            <span id="chart-countdown-timer">{source === "yfinance" && chartClock.barOpen !== null
              ? studioText("Bar opened {0}", [new Date(chartClock.barOpen).toISOString().slice(5, 16).replace("T", " ") + " UTC"])
              : chartClock.closed ? studioText("Closed") : remainingSeconds(chartClock) === null ? studioText("Bar time unavailable") : fmtCountdown(remainingSeconds(chartClock)!)}</span>
            <span className="chart-countdown-sep">·</span>
            <span id="chart-tick-rate">{chartClock.state === "stale" ? studioText("Source stale") : chartClock.state === "running" ? chartClock.mode === "sim" ? studioText("{0}ms · demo", [tickRateMs]) : source === "yfinance" ? studioText("Yahoo · delayed data") : studioText("Source running") : chartClock.mode === "stream" ? studioText("Viewing history") : studioText("Paused")}</span>
          </div>
        )}
        <div className="chart-range-buttons" aria-label={studioText("Chart range")}>
          {chartRanges.map(range =>
            <button key={range} aria-pressed={selectedRange === range} className={selectedRange === range ? "selected" : ""}
              disabled={chartLoading || !candles.length} onClick={() => selectChartRange(range)}>{range}</button>)}
          <button aria-label={studioText("Go to date")} title={studioText("Go to date")} disabled={source === "demo"}
            onClick={() => setDateRequest(n => n + 1)}>▦</button>
        </div>
        <div className="chart-bottom-actions">
          <button onClick={() => toggleProduct("tester", "Strategy Tester")}>{studioText("Strategy Tester")}</button>
          <button onClick={() => toggleProduct("builder", "Strategy Builder")}>{studioText("Strategy Builder")}</button>
          <span id="chart-live-clock">{clockText} {chartSettings.timezone.split("/").pop()}</span>
        </div>
      </div>
    </div>
  );

  const flattenAll = async () => {
    try {
      if (pendingOrdersRef.current.length > 0) {
        const snap = await tradePost("/api/trade/pending/cancel-all");
        applyPaperSnapshot(snap);
      }
      if (openPosRef.current) {
        const snap = await tradePost("/api/trade/manual", {
          action: "close",
          bar_idx: cursorIdx,
          exit_price: Number(lastPrice),
        });
        applyPaperSnapshot(snap);
      }
      onToast(studioText("Flattened all positions & orders"), "ok");
    } catch (e: any) {
      onToast(e.message, "warn");
    }
  };

  const renderExecDeck = () => {
    const isLocked = Boolean(account?.lockout_active);
    const prec = pricePrecision;
    const asks = dom?.asks || [];
    const bids = dom?.bids || [];
    const bestBid = bids.length ? Number(bids[0].price) : 0;
    const bestAsk = asks.length ? Number(asks[asks.length - 1].price) : 0;
    const maxVol = Math.max(1, ...asks.map((a: any) => Number(a.size || 0)), ...bids.map((b: any) => Number(b.size || 0)));
    const myQtyAt = (price: number, ordSide: "long" | "short") =>
      pendingOrders
        .filter((o) => o.side === ordSide && samePriceTick(Number(o.trigger_price), price, capabilities?.tick_size))
        .reduce((acc, o) => acc + Number(o.qty || 0), 0);

    const posIsLong = openPos ? String(openPos.side).toLowerCase() === "long" : true;
    const posUpnl = Number(account.unrealized_pnl_usd || 0);

    return (
      <div className="exec-deck" id="pro-exec-deck">
        <div className="exec-tabs">
          {(["order", "dom", "scalp"] as const).map((k) => (
            <button
              key={k}
              id={`exec-tab-${k}`}
              className={`exec-tab ${execTab === k ? "active" : ""}`}
              onClick={() => setExecTab(k)}
            >
              {k === "scalp" ? studioText("Scalp") : k === "dom" ? studioText("DOM") : studioText("Order")}
            </button>
          ))}
        </div>

        <div className="exec-body">
          {execTab === "dom" && (
            <>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "2px 4px 6px" }}>
                <b style={{ fontSize: 12 }}>{symbol}</b>
                <span className="badge b-info" style={{ fontSize: 9 }}>{dom ? studioText("Binance") : studioText("Market depth unavailable")}</span>
              </div>
              {domModeControl()}
              {domTimestamp()}
              <div className="pro-dom-head">
                <span>{studioText("My Bid")}</span>
                <span>{studioText("Bid")}</span>
                <span>{studioText("Price")}</span>
                <span>{studioText("Ask")}</span>
                <span>{studioText("My Ask")}</span>
              </div>
              {asks.map((a: any, i: number) => {
                const sz = Number(a.size || 0);
                const myAsk = myQtyAt(Number(a.price), "short");
                return (
                  <button
                    key={`pa${i}`}
                    className="pro-dom-row"
                    aria-label={studioText("Prepare {0} {1} at {2}", [studioText(domOrderType === "limit" ? "Sell" : "Buy"), studioText(domOrderType === "limit" ? "Limit" : "Stop"), Number(a.price).toFixed(prec)])}
                    style={{
                      background: `linear-gradient(to left, rgba(217,56,72,${0.08 + (sz / maxVol) * 0.2}) ${(sz / maxVol) * 65}%, transparent ${(sz / maxVol) * 65}%)`,
                    }}
                    onClick={(ev) => { const stop = ev.shiftKey || domOrderType === "stop"; prepareDomOrder(stop ? "long" : "short", stop ? "stop" : "limit", Number(a.price)); }}
                  >
                    <span />
                    <span />
                    <span className="pro-dom-price">{Number(a.price).toFixed(prec)}</span>
                    <span className="pro-dom-ask-qty">{sz}</span>
                    <span className="pro-dom-my">{myAsk > 0 ? myAsk : ""}</span>
                  </button>
                );
              })}
              <div className="pro-dom-mid" id="dom-mid-price">
                {dom ? Number(dom.mid_price).toFixed(prec) : "—"}
              </div>
              {bids.map((b: any, i: number) => {
                const sz = Number(b.size || 0);
                const myBid = myQtyAt(Number(b.price), "long");
                return (
                  <button
                    key={`pb${i}`}
                    className="pro-dom-row"
                    aria-label={studioText("Prepare {0} {1} at {2}", [studioText(domOrderType === "limit" ? "Buy" : "Sell"), studioText(domOrderType === "limit" ? "Limit" : "Stop"), Number(b.price).toFixed(prec)])}
                    style={{
                      background: `linear-gradient(to right, rgba(20,158,131,${0.08 + (sz / maxVol) * 0.2}) ${(sz / maxVol) * 65}%, transparent ${(sz / maxVol) * 65}%)`,
                    }}
                    onClick={(ev) => { const stop = ev.shiftKey || domOrderType === "stop"; prepareDomOrder(stop ? "short" : "long", stop ? "stop" : "limit", Number(b.price)); }}
                  >
                    <span className="pro-dom-my">{myBid > 0 ? myBid : ""}</span>
                    <span className="pro-dom-bid-qty">{sz}</span>
                    <span className="pro-dom-price">{Number(b.price).toFixed(prec)}</span>
                    <span />
                    <span />
                  </button>
                );
              })}
            </>
          )}

          {execTab === "scalp" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div>
                <div className="muted" style={{ fontSize: 10, marginBottom: 4 }}>{studioText("QUICK BRACKET (PTS)")}</div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 4 }}>
                  <button id="btn-bracket-10-20" className="exec-btn-sec" onClick={() => applyTicketBracket(10, 20)}>10 / 20</button>
                  <button id="btn-bracket-25-50" className="exec-btn-sec" onClick={() => applyTicketBracket(25, 50)}>25 / 50</button>
                  <button id="btn-bracket-50-100" className="exec-btn-sec" onClick={() => applyTicketBracket(50, 100)}>50 / 100</button>
                </div>
              </div>
              {openPos ? (
                <div id="active-position-card" className="card" style={{ padding: 9 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                    <span className={`badge ${posIsLong ? "b-ok" : "b-bad"}`}>
                      {posIsLong ? studioText("LONG") : studioText("SHORT")} {openPos.qty}
                    </span>
                    <b className={posUpnl >= 0 ? "pos" : "neg"}>
                      {posUpnl >= 0 ? "+$" : "-$"}{Math.abs(posUpnl).toFixed(2)}
                    </b>
                  </div>
                  <div className="muted" style={{ fontFamily: "ui-monospace, monospace", fontSize: 10.5, marginBottom: 6 }}>
                    E: {Number(openPos.entry_price).toFixed(prec)} · L: {Number(lastPrice).toFixed(prec)}
                    <br />{studioText("SL: ")}{Number(openPos.stop_price).toFixed(prec)}{studioText(" · TP: ")}{Number(openPos.target_price).toFixed(prec)}
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
                    <button className="exec-btn-sec" onClick={() => tradePost("/api/trade/breakeven").then(applyPaperSnapshot)}>{studioText("Breakeven")}</button>
                    <button className="exec-btn-sec" onClick={() => tradePost("/api/trade/partial-close", { fraction: 0.5, bar_idx: cursorIdx, exit_price: Number(lastPrice) }).then(applyPaperSnapshot)}>{studioText("Scale 50%")}</button>
                  </div>
                </div>
              ) : (
                <div className="muted" style={{ textAlign: "center", padding: 18, fontSize: 11.5 }}>{studioText("No active position. Use ")}<b>{studioText("Buy / Sell")}</b>{studioText(" below or click DOM.")}</div>
              )}
              {pendingOrders.length > 0 && (
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <div className="muted" style={{ fontSize: 10 }}>{studioText("WORKING ORDERS (")}{pendingOrders.length})</div>
                  {pendingOrders.map((p) => (
                    <div key={p.order_id} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 10.5, background: "var(--panel)", padding: "4px 6px", borderRadius: 5, border: "1px solid var(--border)" }}>
                      <span><b>{String(p.order_type).toUpperCase()}</b> {String(p.side).toUpperCase()} {p.qty} @ {Number(p.trigger_price).toFixed(prec)}</span>
                      <button className="btn btn-bad btn-sm" style={{ padding: "0 5px" }} onClick={() => tradePost("/api/trade/pending/cancel", { order_id: p.order_id }).then(applyPaperSnapshot)}>&times;</button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {execTab === "order" && renderOrderTicket()}
        </div>


      </div>
    );
  };

  const factory = (node: TabNode) => {
    const comp = node.getComponent();
    if (comp === "workspace_empty") return <div className="workspace-empty">
      <span>{studioText("Select a panel from the dock")}</span>
    </div>;
    if (comp === "chart") return renderPrimaryChart();
    if (comp === "exec_deck") return renderExecDeck();
    if (comp === "chart2") return <ExtraChartPane initialSymbol={symbol} initialTimeframe="H1"
      initialSource={source} initialGroup="A" initialFile={chartFileRef.current}
      session={chartSession} account={ticketContext.current.accountId} chartId={node.getId()}
      groupLinks={groupLinks} onLink={publishLink} theme={theme} language={platformSettings?.language ?? "en"} />;
    if (comp === "chart_extra") {
      const cfg = (node.getConfig() || {}) as any;
      return (
        <ExtraChartPane
          initialSymbol={cfg.symbol || symbol}
          initialTimeframe={cfg.timeframe || "H1"}
          initialSource={cfg.source || source}
          initialGroup={cfg.group || "A"}
          initialFile={cfg.file_path || chartFileRef.current}
          session={chartSession} account={ticketContext.current.accountId} chartId={node.getId()}
          groupLinks={groupLinks}
          onLink={publishLink}
          language={platformSettings?.language ?? "en"}
          theme={theme}
        />
      );
    }
    if (comp === "object_tree") return <div className="dock-pane-pad" data-revision={drawingRevision}>
      <b>{studioText("Object Tree")}</b><p>{symbol} · {timeframe} · {source}</p>
      {savedDrawingsRef.current.map((d, i) => <div key={i} className="ctx-item">
        <span>{d.name}</span><button className="btn btn-sec btn-sm" onClick={() => {
          const id = overlayStackRef.current[i];
          if (id) getChartApi()?.removeOverlay?.(id);
          overlayStackRef.current.splice(i, 1);
          captureDrawingsFromChart(symbol);
        }}>{studioText("Remove")}</button>
      </div>)}
      <b>{studioText("Templates")}</b>
      {templates.map(t => <div key={t.name} className="ctx-item"><span>{t.name}</span>
        <button className="btn btn-sec btn-sm" onClick={() => {
          const v = t.payload || {};
          if (v.chartSettings) commitChartSettings({ ...DEFAULT_CHART_SETTINGS, ...v.chartSettings });
          if (v.preset) switchPreset(v.preset);
          void fetchChart({ symbol: v.symbol, timeframe: v.timeframe, source: v.source });
        }}>{studioText("Apply")}</button></div>)}
      <button className="btn btn-sec btn-sm" onClick={undoLastDrawing}>{studioText("Undo")}</button>
      <button className="btn btn-sec btn-sm" onClick={redoLastDrawing}>{studioText("Redo")}</button>
    </div>;
    if (comp === "data_window") {
      const bar = candles[cursorIdx];
      return <div className="dock-pane-pad"><b>{studioText("Data Window")}</b><p>{symbol} · {timeframe} · {source}</p>
        {bar ? <><p>{new Date(Number(bar.time) * 1000).toISOString()}</p>
          {["open", "high", "low", "close", "volume"].map(k => <div key={k}>{k}: {String(bar[k] ?? "unknown")}</div>)}</> : <p>{studioText("No candle loaded")}</p>}
      </div>;
    }
    if (comp === "watchlist") return renderWatchlist();
    if (comp === "order_ticket") return renderOrderTicket();
    if (comp === "dom") return renderDom();
    if (comp === "copilot") return renderCopilot();
    if (comp === "alerts") return renderAlerts();
    if (comp === "news") return renderNews();
    if (comp === "disk_browser") {
      return (
        <DiskBrowserPanel
          onLoadCsvToChart={(filePath, symName) =>
            fetchChart({ source: "local_csv", symbol: symName, file_path: filePath })
          }
          onToast={onToast}
        />
      );
    }
    if (comp === "tester") return renderTester();
    if (comp === "builder") return <div className="dock-pane-pad"><StrategyBuilderTab
      features={features} candles={candles.slice(0, cursorIdx + 1)} onSpecChange={setStrategyDraft}
      onPlotStrategy={d => {
        applyStrategyResult(d); setTesterStrategy("custom");
        addPanelToLayout("tester", "Strategy Tester");
      }} onToast={onToast} /></div>;
    if (comp === "copy_trader") {
      return (
        <CopyTraderPanel
          symbol={symbol}
          accountId={ticketContext.current.accountId}
          hasPosition={Boolean(openPos)}
          onCopyStatusChanged={onCopyStatusChanged}
          onToast={onToast}
        />
      );
    }
    if (comp === "script_editor") {
      return (
        <ScriptEditorPanel
          onScriptResult={(res) => {
            if (Array.isArray(res.trades)) setTrades(res.trades);
            if (Array.isArray(res.equity_curve)) setEquityCurve(res.equity_curve);
            if (res.valuation) setValuation(res.valuation);
            if (res.tearsheet) setTearsheet(res.tearsheet);
            const firstPlot = (res.plots || [])[0];
            if (firstPlot && Array.isArray(firstPlot.timestamps)) {
              const map: Record<number, number | null> = {};
              firstPlot.timestamps.forEach((t: number, i: number) => {
                map[t] = firstPlot.values[i];
              });
              customSeriesRef.current = map;
              const api = getChartApi();
              if (api && typeof api.createIndicator === "function") {
                const isMain = firstPlot.pane === "main";
                api.createIndicator(
                  "QRL_MODEL",
                  isMain,
                  isMain ? { id: "candle_pane" } : { id: "qrl_model_pane", height: 110 }
                );
              }
            }
          }}
          onToast={onToast}
        />
      );
    }
    if (comp === "ledger") return renderLedger();
    return <div className="dock-pane-pad">{studioText("Unknown panel: ")}{comp}</div>;
  };

  useEffect(() => {
    if (accountSwitchNonce <= 0) return;
    let active = true;
    const rearm = paperActive;
    const switchGeneration = ++generationRef.current;
    ++widgetGenerationRef.current;
    setExecutionFeed(null);
    previewRef.current = true;
    paperFeedStaleRef.current = true;
    setPaperActive(false);
    chartDraftScopeRef.current = "";
    setChartOrderDraft(false);
    ticketContext.current.accountId = "";
    ticketRequests.current.clear();
    setQty(1); setSlPrice(0); setTpPrice(0); setOrdType("market"); setSide("long");
    apiGet("/api/trade/account")
      .then((snap) => {
        if (!active) return;
        applyPaperSnapshot(snap);
        void apiGet("/api/studio/chart-selection").then(async data => {
          if (!active) return;
          const selected = data.selection;
          if (recoveryWorkspace) return;
          if (data.has_exposure && selected) {
            void fetchChart({ ...selected, file_path: selected.file_path || undefined,
              ...(selected.source === "demo" ? { restore: true } : { paper: true, restoreOnFailure: true }), latest: true });
            return;
          }
          const cap = await apiGet<{ paper_supported: boolean }>(
            `/api/studio/instrument-capabilities?symbol=${encodeURIComponent(symbol)}&source=${encodeURIComponent(source)}`);
          if (!active || switchGeneration !== generationRef.current) return;
          void fetchChart({ ...(rearm && cap.paper_supported && !chartEndDate ? { paper: true } : {}),
            ...(chartEndDate ? { end_date: chartEndDate } : { latest: true }) });
        }).catch(() => {});
        drawingScopeRef.current = drawingScope(chartSession, ticketContext.current.accountId, source, symbol, timeframe, chartFileRef.current || "");
        for (const id of overlayStackRef.current) getChartApi()?.removeOverlay?.(id);
        overlayStackRef.current = [];
        savedDrawingsRef.current = [];
        restoreDrawingsToChart(symbol);
      })
      .catch(() => {});
    return () => { active = false; };
  }, [accountSwitchNonce]);

  useEffect(() => {
    if (!pendingStrategyResult) return;
    if (Array.isArray(pendingStrategyResult.trades)) setTrades(pendingStrategyResult.trades);
    if (Array.isArray(pendingStrategyResult.equity_curve)) setEquityCurve(pendingStrategyResult.equity_curve);
    if (pendingStrategyResult.valuation) setValuation(pendingStrategyResult.valuation);
    if (pendingStrategyResult.tearsheet) setTearsheet(pendingStrategyResult.tearsheet);
    onToast(studioText("Plotted custom strategy \"{0}\" ({1} trades)", [pendingStrategyResult.name || "Custom", (pendingStrategyResult.trades || []).length]), "ok");
    onClearPendingStrategyResult?.();
  }, [pendingStrategyResult]);

  const mask = (s: string) => (privacyMode ? "••••" : s);

  return (
    <div className="term-root" onMouseDown={() => { setCtxMenu(null); setShowAddMenu(false); }}>
      <style>{`
        @media (max-width: 900px) {
          .term-root #topstepx-account-bar { flex-wrap: wrap; overflow: visible; justify-content: flex-start; }
          .term-root #topstepx-account-bar .acct-bar-group { flex-wrap: wrap; flex-shrink: 1; }
          .term-root .chart-sub-toolbar { justify-content: flex-start; }
          .term-root .floating-trade-pill, .term-root .floating-draw-bar { flex-wrap: wrap; }
          .term-root .tv-settings-body { grid-template-columns: 125px minmax(0, 1fr); min-height: 0; }
          .term-root .tv-settings-content { padding: 10px; }
        }
      `}</style>

      {/* Single Slim QRL Studio Account & Workspace Bar */}
      {(() => {
        const isLong = openPos ? String(openPos.side).toLowerCase() === "long" : true;
        const pv = Number(openPos?.point_value || account.paper_point_value || 1);
        const liveUpnl = openPos && (!account.instrument_symbol || account.instrument_symbol === symbol)
          ? (isLong ? Number(lastPrice) - Number(openPos.entry_price) : Number(openPos.entry_price) - Number(lastPrice)) * Number(openPos.qty || 1) * pv
          : Number(account.unrealized_pnl_usd || 0);
        const liveEq = Number(account.balance || 0) + liveUpnl;
        const rpnl = Number(account.realized_pnl_usd || 0);
        const dailyPnl = liveEq - Number(account.initial_equity || liveEq);
        const dllLeft = Math.max(0, Number(account.daily_loss_limit_usd || 0) + Math.min(0, dailyPnl));
        const peak = Math.max(Number(account.peak_equity || liveEq), liveEq);
        const mllLeft = Math.max(0, Number(account.trailing_max_dd_usd || 0) - Math.max(0, peak - liveEq));
        const tgtPct =
          Number(account.profit_target_usd || 0) > 0
            ? Math.max(0, Math.min(100, (dailyPnl / Number(account.profit_target_usd)) * 100)).toFixed(1)
            : "0.0";
        const locked = Boolean(account.lockout_active);
        const breached = Boolean(account.breach_type);
        return (
          <div className="acct-bar" id="topstepx-account-bar">
            <div className="acct-bar-group">
              <span className="acct-pill" id="acct-balance"><span className="acct-pill-lbl">{studioText("Bal")}</span>{mask(`$${Number(account.balance || 0).toLocaleString(studioNumberLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`)}</span>
              <span className="acct-pill" id="acct-equity"><span className="acct-pill-lbl">{studioText("Eq")}</span>{mask(`$${liveEq.toLocaleString(studioNumberLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`)}</span>
              <span className={`acct-pill ${rpnl >= 0 ? "pos" : "neg"}`}><span className="acct-pill-lbl">{studioText("RPnL")}</span>{mask(`${rpnl >= 0 ? "+$" : "-$"}${Math.abs(rpnl).toFixed(2)}`)}</span>
              <span className={`acct-pill ${liveUpnl >= 0 ? "pos" : "neg"}`}><span className="acct-pill-lbl">{studioText("UPnL")}</span>{mask(`${liveUpnl >= 0 ? "+$" : "-$"}${Math.abs(liveUpnl).toFixed(2)}`)}</span>
              <span className="acct-pill" id="acct-dll"><span className="acct-pill-lbl">{studioText("DLL")}</span>{mask(`$${dllLeft.toFixed(0)}`)}</span>
              <span className="acct-pill" id="acct-mll"><span className="acct-pill-lbl">{studioText("MLL")}</span>{mask(`$${mllLeft.toFixed(0)}`)}</span>
              <span className="acct-pill" id="acct-target"><span className="acct-pill-lbl">{studioText("Target")}</span>{tgtPct}%</span>
            </div>

            <div className="acct-bar-group" style={{ position: "relative" }}>
              <span className="badge b-info" title={studioText("Data feed source")}>
                {source === "yfinance" ? studioText("Yahoo") : source === "binance" ? "Binance" :
                  source === "demo" ? studioText("Synthetic data") : studioText("Local historical data")}
              </span>
              <button
                className={`btn btn-sm ${showReplayBar ? "" : "btn-sec"}`}
                id="btn-toggle-replay"
                onClick={openReplayBar}
                title={studioText("Bar Replay")}
              >{studioText("Replay")}</button>
              <select
                value={preset}
                title={studioText("Workspace layout preset")}
                onChange={(e) => switchPreset(e.target.value as LayoutPresetKey)}
                style={{ padding: "2px 5px", fontSize: 10.5 }}
              >
                {preset === "custom" && <option value="custom" disabled>{studioText("Custom")}</option>}
                <option value="topstepx">{studioText("QRL Pro")}</option>
                <option value="focus">{studioText("Focus")}</option>
                <option value="strategy">{studioText("Strategy")}</option>
                <option value="multichart">{studioText("2-Chart")}</option>
                <option value="quad">{studioText("4-Chart")}</option>
              </select>
              <button className="btn btn-sec btn-sm" title={studioText("Primary chart group")}
                onClick={() => {
                  const next = nextChartGroup(primaryGroup);
                  if (next !== "none" && !groupLinks[next]) publishLink(next, { symbol, source, file_path: chartFileRef.current });
                  setPrimaryGroup(next);
                }}>{studioText("Group ")}{primaryGroup}</button>
              <button className="btn btn-sec btn-sm" id="btn-new-chart" onClick={addNewChartTab} title={studioText("New linked chart")}>{studioText("+ Chart")}</button>
              <button className="btn btn-sec btn-sm" onClick={(e) => { e.stopPropagation(); setShowAddMenu((v) => !v); }}>{studioText("+ Panel")}</button>
              {showAddMenu && (
                <div className="ctx-menu" style={{ top: 28, right: 0 }} onMouseDown={(e) => e.stopPropagation()}>
                  {PANEL_CATALOG.map((p) => (
                    <div key={p.component} className="ctx-item" onClick={() => addPanelToLayout(p.component, p.name)}>
                      <span>{studioText(p.name)}</span>
                    </div>
                  ))}
                  <div className="ctx-item" onClick={openDataPicker}><span>{studioText("Open local data")}</span></div>
                </div>
              )}
              <button
                id="btn-account-lockout"
                className={`btn btn-sm ${locked ? "btn-bad" : "btn-sec"}`}
                onClick={() => {
                  if (breached) {
                    setShowAccountModal(true);
                    return;
                  }
                  apiPost("/api/trade/account/lockout", { locked: !locked, reason: "manual_lockout" })
                    .then((snap) => {
                      applyPaperSnapshot(snap);
                      onToast(!locked ? studioText("Account locked") : studioText("Account unlocked"), !locked ? "warn" : "ok");
                    })
                    .catch((err: any) => onToast(err.message, "warn"));
                }}
              >
                {breached ? studioText("BREACHED") : locked ? studioText("LOCKED") : studioText("Lockout")}
              </button>
              <button
                id="btn-account-modal"
                className="btn btn-sec btn-sm"
                onClick={() => (onOpenSettings ? onOpenSettings() : setShowAccountModal(true))}
                title={studioText("Open Risk & Account Rules in Settings")}
              >{studioText("Rules")}</button>
              <button className="btn btn-sec btn-sm" id="btn-chart-settings" onClick={() => setShowSettings(true)} title={studioText("Chart Settings (Ctrl+,)")}>⚙</button>
              <button className="btn btn-sec btn-sm" onClick={() => setShowShortcuts(true)} title={studioText("Keyboard Shortcuts (?)")}>?</button>
            </div>
          </div>
        );
      })()}

      <div className="studio-chart-tools">
        <ChartNavigation symbol={symbol} source={source} timeframe={timeframe} date={chartEndDate} dateRequest={dateRequest}
          onSymbol={(ticker, src) => void fetchChart({ symbol: ticker, source: src, latest: true,
            timeframe: src === "yfinance" && !["M1", "M5", "M15", "M30", "H1", "D1", "W1", "MN1"].includes(timeframe) ? "M15" : timeframe })}
          onInterval={tf => { if (tf !== timeframe) void fetchChart({ timeframe: tf }); }}
          onDate={date => void fetchChart(date ? { end_date: date } : { latest: true })} />
        <div className="studio-chart-tools-group">
          <select aria-label={studioText("Bar count")} value={limit}
            onChange={e => void fetchChart({ limit: Number(e.target.value) })}>
            {[250, 500, 1000, 2000, limit].filter((v, i, a) => a.indexOf(v) === i).sort((a, b) => a-b)
              .map(v => <option key={v} value={v}>{v} {studioText("bars")}</option>)}
          </select>
        </div>
        <div className="studio-chart-tools-group">
          <button className="btn btn-sec btn-sm chart-indicators-button" aria-expanded={indicatorMenu} onClick={() => setIndicatorMenu(true)}>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true"><path d="M3 19h18M5 15l4-5 4 3 6-9M5 5v3m14 8v3" /></svg>
            {studioText("Indicators")}</button>
          {indicatorMenu && <IndicatorPicker selected={indicators} onToggle={toggleIndicator} onClose={() => setIndicatorMenu(false)}
            onStrategy={() => { setIndicatorMenu(false); addPanelToLayout("builder", "Strategy Builder"); }} />}
          <button className="btn btn-sec btn-sm" onClick={() => { setAlPrice(Number(lastPrice)); openBorderTab("alerts"); }}>{studioText("Alert")}</button>
          {source === "binance" && !chartEndDate && !showReplayBar && !recoveryWorkspace &&
            <button className="btn btn-sec btn-sm" title={studioText("Pause or resume the chart clock")}
              disabled={chartLoading || !candles.length} onClick={toggleLiveTick}>
              {studioText(liveOn ? "Pause" : "Play")}
            </button>}
          {previewRef.current && capabilities?.demo_supported && account.account_id === "configured_policy" && onSwitchAccount &&
            <button className="btn btn-sec btn-sm" onClick={() => void onSwitchAccount("acc_100k")}>{studioText("Switch to $100K demo account")}</button>}
          {(openPos || pendingOrders.length > 0) && account.instrument_symbol && (!paperActive || account.instrument_symbol !== symbol) &&
            <button className="btn btn-sec btn-sm" onClick={() => {
              apiGet("/api/studio/chart-selection").then(d => {
                if (d.selection) void fetchChart({ ...d.selection, file_path: d.selection.file_path || undefined,
                  ...(d.selection.source === "demo" ? { restore: true } : { paper: true, restoreOnFailure: true }), latest: true });
              }).catch((e: any) => onToast(e.message, "warn"));
            }}>{studioText("Return to the open position chart")}</button>}
        </div>
        {chartError && <button className="btn btn-sec btn-sm" onClick={() => void fetchChart(paperActive ? { paper: true } : undefined)}>{studioText("Retry")}</button>}
        <span className="studio-source-status" role="status">{chartLoading ? studioText("Loading market data") : chartError || (paperActive && ["yfinance", "binance"].includes(source) ? studioText("Paper uses closed bars while the terminal is open") : chartEndDate ? studioText("Historical date") :
          source === "yfinance" ? studioText("Yahoo · delayed data") : source === "binance" ? studioText("Binance market data") :
          source === "demo" ? studioText("Synthetic data") : studioText("Local historical data"))}</span>
      </div>
      {showDataPicker && <div className="tv-modal-backdrop"><div className="tv-modal">
        <h3>{studioText("Open data")}</h3>
        <p>{studioText("Select a local candle file")}</p>
        <select aria-label={studioText("Select a local candle file")} defaultValue="" onChange={e => {
          const path = e.target.value;
          if (!path) return;
          const stem = path.split("/").pop()?.replace(/\.csv$/i, "") || "LOCAL";
          const parts = stem.split("_");
          const tf = parts.find(p => Object.hasOwn(TF_TO_PERIOD, p.toUpperCase()))?.toUpperCase() || timeframe;
          setShowDataPicker(false);
          void fetchChart({ source: "local_csv", symbol: parts[0], timeframe: tf, file_path: path, latest: true });
        }}>
          <option value="">{studioText("Select a local candle file")}</option>
          {dataFiles.map(p => <option key={p} value={p}>{p}</option>)}
        </select>
        <button className="btn btn-sec" onClick={() => setShowDataPicker(false)}>{studioText("Close")}</button>
      </div></div>}

      {showReplayBar && (
        <div className="acct-bar" id="replay-strip" style={{ justifyContent: "center", gap: 8 }}>
          <span>{studioText("Replay")}</span>
          <button className={`btn btn-sm ${selectingReplayBar ? "" : "btn-sec"}`} onClick={() => {
            stopWriters(); setSelectingReplayBar(v => !v);
          }}>{studioText("Select bar")}</button>
          <button className="btn btn-sm" onClick={toggleReplay}>{replaying ? studioText("Pause") : studioText("Play")}</button>
          <button className="btn btn-sec btn-sm" onClick={replayStep}>{studioText("Step")}</button>
          <select aria-label={studioText("Replay speed")} value={replaySpeed} onChange={e => {
            stopWriters(); setReplaySpeed(Number(e.target.value));
          }}>
            {[1, 2, 5, 10].map(n => <option key={n} value={n}>{n}×</option>)}
          </select>
            <input
            type="range"
            min={1}
            max={Math.max(1, candles.length)}
            value={cursorIdx + 1}
            onChange={(e) => {
              const idx = Number(e.target.value) - 1;
              seekReplay(idx);
            }}
            style={{ width: 220 }}
          />
          <span className="muted" style={{ fontFamily: "ui-monospace, monospace", fontSize: 11 }}>{studioText("Bar ")}{cursorIdx + 1}/{candles.length}
          </span>
          <button className="btn btn-sec btn-sm" aria-label={studioText("Close")} onClick={openReplayBar}>&times;</button>
        </div>
      )}

      {/* Full-Bleed Native FlexLayout Workspace with Resizable/Draggable Right & Bottom Borders */}
      <div className="dock-shell">
        <div className="dock-main">
          <Layout
            model={model}
            factory={node => {
              const content = factory(node);
              if (node.getComponent() === "workspace_empty") return content;
              if (["chart", "chart2", "chart_extra"].includes(node.getComponent() || "")) return <div className="chart-window">
                <PanelWindowControls {...panelWindowActions(node)} />{content}
              </div>;
              return <div className="studio-docked-panel"><DockPanelHeader name={node.getName()} execution={node.getComponent() === "exec_deck" || node.getComponent() === "order_ticket"}
                onPlace={place => placePanel(node.getId(), place)} onDrag={active => setDragPanelId(active ? node.getId() : null)}
                windowControls={panelWindowActions(node)} /><div className="studio-docked-content">{content}</div></div>;
            }}
            onRenderTab={(node, values) => { values.content = studioText(node.getName()); }}
            onModelChange={(m) => {
              setPreset("custom");
              setLayoutRevision(n => n + 1);
              try {
                sessionStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(m.toJson()));
              } catch {
                // ignore storage errors
              }
              requestAnimationFrame(() => {
                getChartApi(kpRef.current)?.resize?.();
                getChartApi(kp2Ref.current)?.resize?.();
                drawEquity(equityCurve);
                window.dispatchEvent(new Event("resize"));
              });
            }}
          />
        </div>
        <StudioProductRail onOpen={toggleProduct} active={visibleProducts} />
        {dragPanelId && <div className="dock-drop-layer" onDragOver={e => { e.preventDefault(); e.dataTransfer.dropEffect = "move"; }}
          onDrop={e => { e.preventDefault(); placePanel(dragPanelId, "float"); setDragPanelId(null); }}>
          {(["left", "right", "top", "bottom"] as const).map(place => <div key={place} data-placement={place}
            className={`dock-drop-target ${place}`} onDragOver={e => { e.preventDefault(); e.stopPropagation(); }}
            onDrop={e => { e.preventDefault(); e.stopPropagation(); placePanel(dragPanelId, place); setDragPanelId(null); }}>
            {studioText(place === "left" ? "Dock left" : place === "right" ? "Dock right" : place === "top" ? "Dock top" : "Dock bottom")}
          </div>)}
          <div className="dock-drop-float">{studioText("Float panel")}</div>
        </div>}
      </div>

      {alertView && <div className="tv-modal-backdrop"><div className="tv-modal">
        <h3>{studioText("Alert event")}</h3>
        <p>{alertView.notification.symbol} · {alertView.notification.source} · {alertView.notification.timeframe}</p>
        <p>{alertView.notification.event_time} · {alertView.resolution}</p>
        <svg viewBox="0 0 400 120" style={{ width: "100%" }}>
          {(() => {
            const bars = alertView.candles || [];
            const lo = Math.min(...bars.map((b: any) => Number(b.low)));
            const hi = Math.max(...bars.map((b: any) => Number(b.high)));
            const y = (v: number) => 110 - 100 * (v - lo) / (hi - lo || 1);
            const w = 390 / Math.max(1, bars.length);
            return bars.map((b: any, i: number) => <g key={b.time} stroke={b.close >= b.open ? "#26a69a" : "#ef5350"}>
              <line x1={5 + i*w} x2={5 + i*w} y1={y(b.high)} y2={y(b.low)} />
              <line x1={5 + i*w} x2={5 + i*w} y1={y(b.open)} y2={y(b.close)} strokeWidth={Math.max(1, w*0.65)} />
            </g>);
          })()}
        </svg>
        <button onClick={() => setAlertView(null)}>{studioText("Close")}</button>
      </div></div>}
      {inspectTrade && <div className="tv-modal-backdrop">
        <div className="tv-modal">
          <h3>{studioText("Historical trade ")}{inspectTrade.trade_id}</h3>
          {historicalError && <p>{studioText(historicalError)}</p>}
          {historicalView && <>
            <p>{historicalView.identity.symbol} · {historicalView.identity.actual_source} · {historicalView.identity.timeframe}
              {" · "}{historicalView.resolution} · {new Date(historicalView.as_of * 1000).toISOString()}</p>
            <svg viewBox="0 0 400 120" style={{ width: "100%" }}>
              {(() => {
                const bars = historicalView.candles || [];
                const lo = Math.min(...bars.map((b: any) => Number(b.low)));
                const hi = Math.max(...bars.map((b: any) => Number(b.high)));
                const y = (v: number) => 110 - 100 * (v - lo) / (hi - lo || 1);
                const w = 390 / Math.max(1, bars.length);
                return bars.map((b: any, i: number) => <g key={b.time} stroke={b.close >= b.open ? "#26a69a" : "#ef5350"}>
                  <line x1={5 + i*w} x2={5 + i*w} y1={y(b.high)} y2={y(b.low)} />
                  <line x1={5 + i*w} x2={5 + i*w} y1={y(b.open)} y2={y(b.close)} strokeWidth={Math.max(1, w*0.65)} />
                </g>);
              })()}
            </svg>
            <button onClick={() => setHistoricalExit(false)}>{studioText("Entry")}</button>
            <button onClick={() => setHistoricalExit(true)}>{studioText("Exit")}</button>
            <textarea placeholder={studioText("Trade review note")} value={historicalNote} onChange={e => setHistoricalNote(e.target.value)} />
            <button onClick={() => apiPost("/api/journal", { trade_id: inspectTrade.trade_id,
              decision_id: inspectTrade.decision_id, symbol: historicalView.identity.symbol,
              side: inspectTrade.side, pnl_usd: inspectTrade.pnl_usd, note: historicalNote })
              .then(() => { setHistoricalNote(""); onToast(studioText("Trade note saved"), "ok"); })
              .catch(e => onToast(e.message, "warn"))}>{studioText("Save note")}</button>
          </>}
          <button onClick={() => { setHistoricalExit(false); onClearInspectTrade?.(); }}>{studioText("Close")}</button>
        </div>
      </div>}
      {ctxMenu && (
        <ChartContextMenu
          x={ctxMenu.x}
          y={ctxMenu.y}
          symbol={symbol}
          price={ctxMenu.price}
          qty={qty}
          onClose={() => setCtxMenu(null)}
          onResetView={() => pushBars(candles, cursorIdx)}
          onCopyPrice={() => { navigator.clipboard?.writeText(String(ctxMenu.price)); onToast(studioText("Copied {0}", [ctxMenu.price]), "ok"); }}
          onAddAlert={() => { setAlPrice(ctxMenu.price); openBorderTab("alerts"); }}
          onBuyLimit={() => submitOrder({ side: "long", type: "limit", price: ctxMenu.price })}
          onSellStop={() => submitOrder({ side: "short", type: "stop", price: ctxMenu.price })}
          onAddOrder={() => { setEntryPrice(ctxMenu.price); openBorderTab("order_ticket"); }}
          onOpenObjectTree={() => addPanelToLayout("object_tree", "Object Tree")}
          onSaveTemplate={() => apiPost("/api/templates", { name: tplName, payload: { preset: preset === "custom" ? undefined : preset, symbol, timeframe, source, theme } }).then(() => { refreshTemplates(); onToast(studioText("Saved template \"{0}\"", [tplName]), "ok"); })}
          onRemoveDrawings={() => { getChartApi()?.removeOverlay?.(); overlayStackRef.current = []; persistDrawings(symbol, []); }}
          onRemoveIndicators={() => getChartApi()?.removeIndicator?.()}
          onOpenSettings={() => setShowSettings(true)}
        />
      )}

      {showSettings && (
        <ChartSettingsModal
          settings={savedChartSettings}
          savedTemplates={templates}
          onPreview={setChartSettings}
          onApply={commitChartSettings}
          onSaveTemplate={(name, next) =>
            apiPost("/api/templates", {
              name,
              payload: { preset: preset === "custom" ? undefined : preset, symbol, timeframe, source, theme, chartSettings: next },
            }).then(() => {
              refreshTemplates();
              onToast(studioText("Saved chart template \"{0}\"", [name]), "ok");
            })
          }
          onClose={() => setShowSettings(false)}
        />
      )}

      {showAccountModal && (
        <div className="tv-modal-backdrop" onClick={() => setShowAccountModal(false)}>
          <div className="tv-modal" id="account-settings-modal" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
              <b>{studioText("QRL Demo Account & Risk Rules")}</b>
              <button className="btn btn-sec btn-sm" onClick={() => setShowAccountModal(false)}>&times;</button>
            </div>
            <div className="form-grid">
              <div className="field" style={{ gridColumn: "1 / -1" }}>
                <label>{studioText("Account Name")}</label>
                <input value={acctForm.account_name} onChange={(e) => setAcctForm({ ...acctForm, account_name: e.target.value })} />
              </div>
              <div className="field">
                <label>{studioText("Starting Balance ($)")}</label>
                <input type="number" value={acctForm.initial_equity} onChange={(e) => setAcctForm({ ...acctForm, initial_equity: Number(e.target.value) })} />
              </div>
              <div className="field">
                <label>{studioText("Daily Loss Limit ($)")}</label>
                <input type="number" value={acctForm.daily_loss_limit_usd} onChange={(e) => setAcctForm({ ...acctForm, daily_loss_limit_usd: Number(e.target.value) })} />
              </div>
              <div className="field">
                <label>{studioText("Trailing Max DD ($)")}</label>
                <input type="number" value={acctForm.trailing_max_dd_usd} onChange={(e) => setAcctForm({ ...acctForm, trailing_max_dd_usd: Number(e.target.value) })} />
              </div>
              <div className="field">
                <label>{studioText("Profit Target ($)")}</label>
                <input type="number" value={acctForm.profit_target_usd} onChange={(e) => setAcctForm({ ...acctForm, profit_target_usd: Number(e.target.value) })} />
              </div>
              <label style={{ gridColumn: "1 / -1", display: "flex", alignItems: "center", gap: 6, fontSize: 11.5, marginTop: 4, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={acctForm.lock_on_profit_target}
                  onChange={(e) => setAcctForm({ ...acctForm, lock_on_profit_target: e.target.checked })}
                />
                <span>{studioText("Auto-lock account when Profit Target is reached (QRL discipline rule)")}</span>
              </label>
            </div>
            <div style={{ display: "flex", gap: 6, marginTop: 12, justifyContent: "flex-end" }}>
              <button
                className="btn btn-bad btn-sm"
                onClick={() =>
                  apiPost("/api/trade/account/configure", {
                    account_preset: "custom",
                    ...acctForm,
                    reset_session: true,
                  })
                    .then((snap) => {
                      applyPaperSnapshot(snap);
                      setShowAccountModal(false);
                      onToast(studioText("Demo account reset"), "ok");
                    })
                    .catch((err: any) => onToast(err.message, "warn"))
                }
              >{studioText("Reset Demo Account")}</button>
              <button
                className="btn btn-ok btn-sm"
                onClick={() =>
                  apiPost("/api/trade/account/configure", {
                    account_preset: "custom",
                    ...acctForm,
                    reset_session: false,
                  })
                    .then((snap) => {
                      applyPaperSnapshot(snap);
                      setShowAccountModal(false);
                      onToast(studioText("Account rules updated"), "ok");
                    })
                    .catch((err: any) => onToast(err.message, "warn"))
                }
              >{studioText("Save Rules")}</button>
            </div>
          </div>
        </div>
      )}

      {showShortcuts && <ShortcutsModal onClose={() => setShowShortcuts(false)} />}
    </div>
  );
};
