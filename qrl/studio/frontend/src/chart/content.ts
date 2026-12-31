import { studioNumberLocale, studioText } from "../i18n.ts";
interface ContentFlags {
  showOhlc: boolean;
  showBarChange: boolean;
  showVolume: boolean;
  showExecutions: boolean;
  showNewsMarkers: boolean;
  showSessionBreaks: boolean;
}

export function statusValues(bar: any, previous: any, flags: ContentFlags, precision: number): { label: string; value: string }[] {
  if (!bar) return [];
  const values: { label: string; value: string }[] = [];
  if (flags.showOhlc) {
    for (const [label, key] of [["O", "open"], ["H", "high"], ["L", "low"], ["C", "close"]]) {
      if (bar[key] != null && Number.isFinite(Number(bar[key]))) values.push({ label, value: Number(bar[key]).toFixed(precision) });
    }
  }
  const base = Number(previous?.close);
  const close = Number(bar.close);
  if (flags.showBarChange && Number.isFinite(base) && base !== 0 && Number.isFinite(close)) {
    const delta = close - base;
    const sign = delta >= 0 ? "+" : "";
    values.push({ label: "Δ", value: `${sign}${delta.toFixed(precision)} (${sign}${(delta / base * 100).toFixed(2)}%)` });
  }
  if (flags.showVolume && bar.volume != null && Number.isFinite(Number(bar.volume))) {
    values.push({ label: studioText("Vol"), value: Number(bar.volume).toLocaleString(studioNumberLocale(), { maximumFractionDigits: 2 }) });
  }
  return values;
}

export interface ChartMarker {
  kind: "execution" | "news" | "session";
  timestamp: number;
  price?: number;
  label: string;
}

export function chartMarkers(bars: any[], trades: any[], news: any[], symbol: string, flags: ContentFlags, lastIndex: number): ChartMarker[] {
  const visible = bars.slice(0, lastIndex + 1);
  if (!visible.length) return [];
  const indexAt = (time: number) => visible.findIndex((bar) => {
    const open = Number(bar.time);
    const close = bar.close_time == null ? open : Number(bar.close_time);
    return time >= open && (close === open ? time === open : time < close);
  });
  const result: ChartMarker[] = [];
  if (flags.showExecutions) {
    for (const trade of trades) {
      if (typeof trade.symbol !== "string" || trade.symbol.toUpperCase() !== symbol.toUpperCase()) continue;
      for (const [label, timeKey, priceKey] of [["Entry", "entry_time", "entry_price"], ["Exit", "exit_time", "exit_price"]]) {
        const time = Number(trade[timeKey]);
        const price = Number(trade[priceKey]);
        if (time > 0 && price > 0 && Number.isFinite(time) && Number.isFinite(price) && indexAt(time) >= 0) {
          result.push({ kind: "execution", timestamp: time * 1000, price, label: `${studioText(label)} ${trade.side || ""}`.trim() });
        }
      }
    }
  }
  if (flags.showNewsMarkers) {
    for (const event of news) {
      const ms = Date.parse(event.utc_time);
      if (Number.isFinite(ms) && indexAt(ms / 1000) >= 0) {
        result.push({ kind: "news", timestamp: ms, label: String(event.summary || event.category || studioText("News")) });
      }
    }
  }
  if (flags.showSessionBreaks) {
    for (let i = 1; i < visible.length; i++) {
      const before = visible[i - 1].session_id;
      const after = visible[i].session_id;
      if (visible[i].session_open === true || before != null && after != null && before !== after) {
        result.push({ kind: "session", timestamp: Number(visible[i].time) * 1000, label: studioText("Session open") });
      }
    }
  }
  return result;
}
