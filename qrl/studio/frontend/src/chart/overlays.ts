import * as klinecharts from "klinecharts";

export type PositionFillCallback = (
  side: "long" | "short",
  entry: number,
  sl: number,
  tp: number
) => void;

let _registered = false;
let _onPositionFill: PositionFillCallback | null = null;

export function setPositionFillCallback(cb: PositionFillCallback | null): void {
  _onPositionFill = cb;
}

export function registerQrlChartExtensions(
  getCustomSeries: () => Record<number, number | null>
): void {
  if (_registered) return;
  _registered = true;

  klinecharts.registerIndicator({
    name: "QRL_VWAP",
    shortName: "VWAP",
    series: klinecharts.IndicatorSeries.Price,
    figures: [{ key: "vwap", title: "VWAP: ", type: "line" }],
    calc: (dataList: any[]) => {
      let cpv = 0;
      let cv = 0;
      return dataList.map((k) => {
        const typ = (k.high + k.low + k.close) / 3;
        const v = k.volume > 0 ? k.volume : 1;
        cpv += typ * v;
        cv += v;
        return { vwap: cpv / cv };
      });
    },
  });

  klinecharts.registerIndicator({
    name: "QRL_MODEL",
    shortName: "MODEL",
    figures: [{ key: "val", title: "VAL: ", type: "line" }],
    calc: (dataList: any[]) => {
      const series = getCustomSeries();
      return dataList.map((k) => {
        const key = Math.floor(k.timestamp / 1000);
        const v = series[key];
        return { val: v != null ? Number(v) : undefined };
      });
    },
  });

  klinecharts.registerOverlay({
    name: "qrlContentMarker",
    totalStep: 1,
    lock: true,
    needDefaultPointFigure: false,
    needDefaultXAxisFigure: false,
    needDefaultYAxisFigure: false,
    createPointFigures: ({ coordinates, bounding, overlay }) => {
      if (!coordinates.length) return [];
      const { x, y } = coordinates[0];
      const data = (overlay.extendData || {}) as { kind?: string; label?: string };
      const color = data.kind === "execution" ? "#22c55e" : data.kind === "news" ? "#f59e0b" : "#64748b";
      if (data.kind === "execution") {
        return [
          { type: "circle", attrs: { x, y, r: 4 }, styles: { style: "fill", color } },
          { type: "text", attrs: { x: x + 5, y: y - 5, text: data.label || "Execution" }, styles: { color, size: 10 } },
        ];
      }
      return [
        { type: "line", attrs: { coordinates: [{ x, y: 0 }, { x, y: bounding.height }] },
          styles: { color, style: "dashed", dashedValue: [3, 4], size: 1 } },
        { type: "text", attrs: { x: x + 3, y: 14, text: data.kind === "news" ? "News" : "Session" },
          styles: { color, size: 10 } },
      ];
    },
  });

  // 1. Rectangle / Supply-Demand / Order Block Zone (2 clicks, draggable handles + Δpts/% label)
  klinecharts.registerOverlay({
    name: "qrlRect",
    totalStep: 3,
    needDefaultPointFigure: true,
    needDefaultXAxisFigure: true,
    needDefaultYAxisFigure: true,
    createPointFigures: ({ coordinates, overlay }) => {
      if (coordinates.length < 2) return [];
      const x1 = Math.min(coordinates[0].x, coordinates[1].x);
      const x2 = Math.max(coordinates[0].x, coordinates[1].x);
      const y1 = Math.min(coordinates[0].y, coordinates[1].y);
      const y2 = Math.max(coordinates[0].y, coordinates[1].y);
      const midY = (y1 + y2) / 2;
      const p0 = Number(overlay.points[0]?.value ?? 0);
      const p1 = Number(overlay.points[1]?.value ?? 0);
      const delta = Math.abs(p1 - p0);
      const pct = p0 !== 0 ? (delta / Math.abs(p0)) * 100 : 0;
      return [
        {
          type: "rect",
          attrs: {
            x: x1,
            y: y1,
            width: Math.max(4, x2 - x1),
            height: Math.max(2, y2 - y1),
          },
          styles: {
            style: "stroke_fill",
            color: "rgba(41, 98, 255, 0.14)",
            borderColor: "#2962ff",
            borderSize: 1.5,
          },
        },
        {
          type: "line",
          attrs: {
            coordinates: [
              { x: x1, y: midY },
              { x: x2, y: midY },
            ],
          },
          styles: {
            style: "dashed",
            color: "rgba(41, 98, 255, 0.65)",
            size: 1,
          },
        },
        {
          type: "text",
          attrs: {
            x: x2 - 4,
            y: y1 - 4,
            text: `Δ ${delta.toFixed(2)} (${pct.toFixed(2)}%)`,
            align: "right",
            baseline: "bottom",
          },
          styles: {
            color: "#e2e8f0",
            size: 10,
            backgroundColor: "rgba(41, 98, 255, 0.85)",
            paddingLeft: 4,
            paddingRight: 4,
            paddingTop: 2,
            paddingBottom: 2,
            borderRadius: 3,
          },
        },
      ];
    },
  });

  // 2. TradingView-grade 3-Point Long / Short R:R Position Tool (Entry, Target, Stop)
  (["long", "short"] as const).forEach((side) => {
    const isLong = side === "long";
    const fillOrder = (overlay: any) => {
      if (!_onPositionFill || overlay.points.length < 2) return;
      const entry = Number(overlay.points[0]?.value ?? 0);
      const target = Number(overlay.points[1]?.value ?? entry);
      const riskDefault = Math.max(Math.abs(target - entry) * 0.5, entry * 0.002);
      const stop =
        overlay.points.length >= 3
          ? Number(overlay.points[2]?.value ?? entry)
          : isLong
            ? entry - riskDefault
            : entry + riskDefault;
      _onPositionFill(
        side,
        Number(entry.toFixed(2)),
        Number(stop.toFixed(2)),
        Number(target.toFixed(2))
      );
    };

    klinecharts.registerOverlay({
      name: isLong ? "qrlLongPos" : "qrlShortPos",
      totalStep: 4,
      needDefaultPointFigure: true,
      needDefaultXAxisFigure: true,
      needDefaultYAxisFigure: true,
      createPointFigures: ({ coordinates, overlay }) => {
        if (coordinates.length < 2) return [];
        const entryCoord = coordinates[0];
        const targetCoord = coordinates[1];
        const stopCoord = coordinates[2];

        const xs = coordinates.map((c) => c.x);
        const x1 = Math.min(...xs);
        const x2 = Math.max(x1 + 96, ...xs);
        const w = x2 - x1;

        const entryPrice = Number(overlay.points[0]?.value ?? 0);
        const targetPrice = Number(overlay.points[1]?.value ?? entryPrice);
        const fallbackStopY = entryCoord.y + (entryCoord.y - targetCoord.y) * 0.5;
        const stopY = stopCoord ? stopCoord.y : fallbackStopY;
        const fallbackRisk = Math.max(Math.abs(targetPrice - entryPrice) * 0.5, 0.01);
        const stopPrice =
          overlay.points.length >= 3
            ? Number(overlay.points[2]?.value ?? entryPrice)
            : isLong
              ? entryPrice - fallbackRisk
              : entryPrice + fallbackRisk;

        const rewardDist = Math.abs(targetPrice - entryPrice);
        const riskDist = Math.abs(entryPrice - stopPrice);
        const rewardPct = entryPrice !== 0 ? (rewardDist / Math.abs(entryPrice)) * 100 : 0;
        const riskPct = entryPrice !== 0 ? (riskDist / Math.abs(entryPrice)) * 100 : 0;
        const rr = riskDist > 0 ? rewardDist / riskDist : 0;

        const tpTop = Math.min(entryCoord.y, targetCoord.y);
        const tpHeight = Math.max(2, Math.abs(targetCoord.y - entryCoord.y));
        const slTop = Math.min(entryCoord.y, stopY);
        const slHeight = Math.max(2, Math.abs(stopY - entryCoord.y));

        return [
          // Profit zone (green)
          {
            type: "rect",
            attrs: { x: x1, y: tpTop, width: w, height: tpHeight },
            styles: {
              style: "stroke_fill",
              color: "rgba(38, 166, 154, 0.22)",
              borderColor: "#26a69a",
              borderSize: 1,
            },
          },
          // Risk zone (red)
          {
            type: "rect",
            attrs: { x: x1, y: slTop, width: w, height: slHeight },
            styles: {
              style: "stroke_fill",
              color: "rgba(239, 83, 80, 0.22)",
              borderColor: "#ef5350",
              borderSize: 1,
            },
          },
          // Entry line
          {
            type: "line",
            attrs: {
              coordinates: [
                { x: x1, y: entryCoord.y },
                { x: x2, y: entryCoord.y },
              ],
            },
            styles: { style: "solid", color: "#f8fafc", size: 1.5 },
          },
          // Target label pill
          {
            type: "text",
            attrs: {
              x: x1 + w / 2,
              y: tpTop + 4,
              text: `Target: ${targetPrice.toFixed(2)} (+${rewardDist.toFixed(2)} / ${rewardPct.toFixed(2)}%)`,
              align: "center",
              baseline: "top",
            },
            styles: {
              color: "#ecfdf5",
              size: 10.5,
              backgroundColor: "rgba(15, 118, 110, 0.92)",
              paddingLeft: 5,
              paddingRight: 5,
              paddingTop: 2,
              paddingBottom: 2,
              borderRadius: 3,
            },
          },
          // Center R:R badge
          {
            type: "text",
            attrs: {
              x: x1 + w / 2,
              y: entryCoord.y,
              text: `${isLong ? "LONG" : "SHORT"} · R:R 1:${rr.toFixed(2)}`,
              align: "center",
              baseline: "middle",
            },
            styles: {
              color: "#ffffff",
              size: 10.5,
              backgroundColor: "rgba(15, 23, 42, 0.9)",
              paddingLeft: 6,
              paddingRight: 6,
              paddingTop: 2,
              paddingBottom: 2,
              borderRadius: 4,
            },
          },
          // Stop label pill
          {
            type: "text",
            attrs: {
              x: x1 + w / 2,
              y: slTop + slHeight - 4,
              text: `Stop: ${stopPrice.toFixed(2)} (-${riskDist.toFixed(2)} / ${riskPct.toFixed(2)}%)`,
              align: "center",
              baseline: "bottom",
            },
            styles: {
              color: "#fef2f2",
              size: 10.5,
              backgroundColor: "rgba(185, 28, 28, 0.92)",
              paddingLeft: 5,
              paddingRight: 5,
              paddingTop: 2,
              paddingBottom: 2,
              borderRadius: 3,
            },
          },
        ];
      },
      onDrawEnd: ({ overlay }) => {
        fillOrder(overlay);
        return true;
      },
      onPressedMoveEnd: ({ overlay }) => {
        fillOrder(overlay);
        return true;
      },
    });
  });

  // 3. Ruler / Price Range Measurement Tool
  klinecharts.registerOverlay({
    name: "qrlRuler",
    totalStep: 3,
    needDefaultPointFigure: true,
    createPointFigures: ({ coordinates, overlay }) => {
      if (coordinates.length < 2) return [];
      const x1 = Math.min(coordinates[0].x, coordinates[1].x);
      const x2 = Math.max(coordinates[0].x, coordinates[1].x);
      const y1 = Math.min(coordinates[0].y, coordinates[1].y);
      const y2 = Math.max(coordinates[0].y, coordinates[1].y);
      const p0 = Number(overlay.points[0]?.value ?? 0);
      const p1 = Number(overlay.points[1]?.value ?? 0);
      const diff = p1 - p0;
      const pct = p0 !== 0 ? (diff / p0) * 100 : 0;
      const bars = Math.abs(
        Number(overlay.points[1]?.dataIndex ?? 0) - Number(overlay.points[0]?.dataIndex ?? 0)
      );
      const bull = diff >= 0;
      const text = `${bull ? "+" : ""}${diff.toFixed(2)} (${bull ? "+" : ""}${pct.toFixed(2)}%) · ${bars} bars`;
      return [
        {
          type: "rect",
          attrs: { x: x1, y: y1, width: Math.max(6, x2 - x1), height: Math.max(4, y2 - y1) },
          styles: {
            style: "stroke_fill",
            color: bull ? "rgba(38,166,154,0.18)" : "rgba(239,83,80,0.18)",
            borderColor: bull ? "#26a69a" : "#ef5350",
            borderSize: 1,
          },
        },
        {
          type: "text",
          attrs: { x: (x1 + x2) / 2, y: y1 - 8, text, align: "center" },
          styles: {
            color: "#f8fafc",
            size: 11,
            backgroundColor: bull ? "#26a69a" : "#ef5350",
            paddingLeft: 6,
            paddingRight: 6,
            paddingTop: 2,
            paddingBottom: 2,
            borderRadius: 4,
          },
        },
      ];
    },
  });

  // 4. Full-width horizontal order / position line (Entry locked; SL/TP/Pending draggable)
  klinecharts.registerOverlay({
    name: "qrlOrderLine",
    totalStep: 2,
    lock: false,
    needDefaultPointFigure: false,
    needDefaultXAxisFigure: false,
    needDefaultYAxisFigure: true,
    createPointFigures: ({ coordinates, bounding, overlay }) => {
      if (!coordinates.length) return [];
      const y = coordinates[0].y;
      const ext = (overlay.extendData || {}) as {
        color?: string;
        label?: string;
        prefix?: string;
        precision?: number;
        dashed?: boolean;
        draggable?: boolean;
        entryPrice?: number;
        isLong?: boolean;
        qty?: number;
        tickSize?: number;
        pointValue?: number;
        pnlDisplayMode?: "money_ticks" | "money" | "ticks" | "points" | "percent";
      };
      const color = ext.color || "#26a69a";
      const dashed = Boolean(ext.dashed);
      const draggable = Boolean(ext.draggable);
      const liveVal = Number(overlay.points?.[0]?.value ?? 0);
      const prec = typeof ext.precision === "number" ? ext.precision : 2;
      let deltaSuffix = "";
      if (
        typeof ext.entryPrice === "number" &&
        ext.entryPrice > 0 &&
        Number.isFinite(liveVal)
      ) {
        const isLong = ext.isLong !== false;
        const signedPts = isLong ? liveVal - ext.entryPrice : ext.entryPrice - liveVal;
        const qty = Number(ext.qty || 1);
        const pointVal = Number(ext.pointValue || 1);
        const tickSz = Number(ext.tickSize);
        const pnlUsd = signedPts * qty * pointVal;
        const ticks = tickSz > 0 ? Math.round(signedPts / tickSz) : null;
        const pct = (signedPts / ext.entryPrice) * 100;
        const moneyTxt = `${pnlUsd >= 0 ? "+$" : "-$"}${Math.abs(pnlUsd).toFixed(2)}`;
        const ticksTxt = ticks === null ? "—" : `${ticks >= 0 ? "+" : ""}${ticks}t`;
        const ptsTxt = `${signedPts >= 0 ? "+" : ""}${signedPts.toFixed(prec)} pts`;
        const pctTxt = `${pct >= 0 ? "+" : ""}${pct.toFixed(2)}%`;
        const mode = ext.pnlDisplayMode || "money_ticks";
        if (mode === "money") deltaSuffix = ` · ${moneyTxt}`;
        else if (mode === "ticks") deltaSuffix = ` · ${ticksTxt}`;
        else if (mode === "points") deltaSuffix = ` · ${ptsTxt}`;
        else if (mode === "percent") deltaSuffix = ` · ${pctTxt}`;
        else deltaSuffix = ` · ${moneyTxt} (${ticksTxt})`;
      }
      const label = draggable
        ? `:: ${ext.prefix || ""} ${Number.isFinite(liveVal) ? liveVal.toFixed(prec) : ""}${deltaSuffix}`.trim()
        : ext.label || "";
      const figs: any[] = [
        {
          type: "line",
          attrs: {
            coordinates: [
              { x: 0, y },
              { x: bounding.width, y },
            ],
          },
          styles: {
            style: dashed ? "dashed" : "solid",
            dashedValue: [5, 4],
            color,
            size: dashed ? 1.4 : 1.8,
          },
        },
      ];
      if (label) {
        figs.push({
          type: "text",
          attrs: {
            x: Math.max(8, bounding.width - 8),
            y: y - 4,
            text: label,
            align: "right",
            baseline: "bottom",
          },
          styles: {
            color: "#ffffff",
            size: 10.5,
            backgroundColor: color,
            paddingLeft: 6,
            paddingRight: 6,
            paddingTop: 2,
            paddingBottom: 2,
            borderRadius: 3,
          },
        });
      }
      return figs;
    },
  });

  // 5. FTMO-style Trade Replay Trajectory (Entry -> Exit line, zone & PnL/R badges)
  klinecharts.registerOverlay({
    name: "qrlTradeReplay",
    totalStep: 3,
    lock: true,
    needDefaultPointFigure: false,
    needDefaultXAxisFigure: false,
    needDefaultYAxisFigure: false,
    createPointFigures: ({ coordinates, overlay }) => {
      if (coordinates.length < 2) return [];
      const c0 = coordinates[0];
      const c1 = coordinates[1];
      const ext = (overlay.extendData || {}) as {
        side?: string;
        pnl_usd?: number;
        r_multiple?: number;
        exit_reason?: string;
        trade_id?: number;
        precision?: number;
      };
      const isWin = Number(ext.pnl_usd ?? 0) >= 0;
      const color = isWin ? "#26a69a" : "#ef5350";
      const fill = isWin ? "rgba(38,166,154,0.12)" : "rgba(239,83,80,0.12)";
      const prec = typeof ext.precision === "number" ? ext.precision : 2;
      const ePrice = Number(overlay.points?.[0]?.value ?? 0);
      const xPrice = Number(overlay.points?.[1]?.value ?? 0);
      const pnlSign = Number(ext.pnl_usd ?? 0) >= 0 ? "+$" : "-$";
      const rVal = Number(ext.r_multiple ?? 0);
      const xMin = Math.min(c0.x, c1.x);
      const yMin = Math.min(c0.y, c1.y);
      return [
        {
          type: "rect",
          attrs: {
            x: xMin,
            y: yMin,
            width: Math.max(4, Math.abs(c1.x - c0.x)),
            height: Math.max(4, Math.abs(c1.y - c0.y)),
          },
          styles: { style: "stroke_fill", color: fill, borderColor: color, borderSize: 1 },
        },
        {
          type: "line",
          attrs: { coordinates: [c0, c1] },
          styles: { style: "dashed", dashedValue: [6, 4], color, size: 2 },
        },
        {
          type: "circle",
          attrs: { x: c0.x, y: c0.y, r: 5 },
          styles: { style: "fill", color: "#38bdf8" },
        },
        {
          type: "circle",
          attrs: { x: c1.x, y: c1.y, r: 5 },
          styles: { style: "fill", color },
        },
        {
          type: "text",
          attrs: {
            x: c0.x,
            y: c0.y - 10,
            text: `${String(ext.side || "").toUpperCase()} IN @ ${ePrice.toFixed(prec)}`,
            align: "center",
            baseline: "bottom",
          },
          styles: {
            color: "#ffffff",
            size: 10,
            backgroundColor: "#0284c7",
            paddingLeft: 5,
            paddingRight: 5,
            paddingTop: 2,
            paddingBottom: 2,
            borderRadius: 3,
          },
        },
        {
          type: "text",
          attrs: {
            x: c1.x,
            y: c1.y + 10,
            text: `OUT @ ${xPrice.toFixed(prec)} · ${pnlSign}${Math.abs(Number(ext.pnl_usd ?? 0)).toFixed(0)} (${rVal >= 0 ? "+" : ""}${rVal.toFixed(1)}R)`,
            align: "center",
            baseline: "top",
          },
          styles: {
            color: "#ffffff",
            size: 10,
            backgroundColor: color,
            paddingLeft: 5,
            paddingRight: 5,
            paddingTop: 2,
            paddingBottom: 2,
            borderRadius: 3,
          },
        },
      ];
    },
  });
}

export function startOverlayWithMagnet(
  chartApi: any,
  overlayName: string,
  magnetActive: boolean
): string | null {
  if (!chartApi || typeof chartApi.createOverlay !== "function") return null;
  const mode = magnetActive ? "strong_magnet" : "normal";
  return chartApi.createOverlay({ name: overlayName, mode }) || null;
}

export function applyMagnetModeToAll(chartApi: any, magnetActive: boolean): void {
  if (!chartApi || typeof chartApi.overrideOverlay !== "function") return;
  try {
    chartApi.overrideOverlay({ mode: magnetActive ? "strong_magnet" : "normal" });
  } catch {
    // Ignore when no overlays are active
  }
}
