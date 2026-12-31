export type ChartMode = "sim" | "stream" | "replay";
export type ChartState = "paused" | "running" | "stale";

export interface ChartClock {
  sourceId: string;
  generation: number;
  symbol: string;
  timeframe: string;
  mode: ChartMode;
  state: ChartState;
  sequence: number;
  barOpen: number | null;
  barClose: number | null;
  asOf: number | null;
  closed: boolean;
}

export interface ClockEvent {
  generation: number;
  sequence: number;
  barOpen: number | null;
  barClose: number | null;
  asOf: number | null;
  closed?: boolean;
}

export function createChartClock(identity: Pick<ChartClock, "sourceId" | "generation" | "symbol" | "timeframe" | "mode">): ChartClock {
  return { ...identity, state: "paused", sequence: -1, barOpen: null, barClose: null, asOf: null, closed: false };
}

export function updateChartClock(clock: ChartClock, event: ClockEvent): ChartClock {
  if (event.generation !== clock.generation || event.sequence <= clock.sequence) return clock;
  if (event.asOf !== null && !Number.isFinite(event.asOf)) return clock;
  if (event.barOpen !== null && !Number.isFinite(event.barOpen)) return clock;
  if (event.barClose !== null && !Number.isFinite(event.barClose)) return clock;
  if (event.barOpen !== null && event.barClose !== null && event.barClose <= event.barOpen) return clock;
  if (event.asOf !== null && event.barOpen !== null && event.asOf < event.barOpen) return clock;
  if (event.asOf !== null && event.barClose !== null && event.asOf > event.barClose) return clock;
  if (clock.asOf !== null && event.asOf !== null && event.asOf < clock.asOf) return clock;
  return { ...clock, ...event, closed: Boolean(event.closed) };
}

export function remainingSeconds(clock: ChartClock): number | null {
  if (clock.closed) return 0;
  if (clock.barClose === null || clock.asOf === null) return null;
  return Math.ceil(Math.max(0, clock.barClose - clock.asOf) / 1000);
}

// A boundary is confirmed by a source event. Elapsed time alone cannot create a candle.
export function advanceSimulation(clock: ChartClock, elapsedMs: number): ChartClock {
  if (clock.mode !== "sim" || clock.state !== "running" || clock.closed ||
      clock.asOf === null || clock.barClose === null || !Number.isFinite(elapsedMs) || elapsedMs <= 0) return clock;
  return { ...clock, asOf: Math.min(clock.barClose, clock.asOf + elapsedMs) };
}

// Demo uses a continuous UTC calendar. Real feeds must supply their own close.
export function syntheticBarClose(open: number, timeframe: string): number | null {
  const seconds: Record<string, number> = {
    S1: 1, S5: 5, S15: 15, S30: 30, M1: 60, M3: 180, M5: 300, M15: 900,
    M30: 1800, H1: 3600, H2: 7200, H4: 14400, D1: 86400, W1: 604800,
  };
  const date = new Date(open);
  if (!Number.isFinite(date.getTime())) return null;
  if (timeframe === "MN1") return Date.UTC(date.getUTCFullYear(), date.getUTCMonth() + 1, 1);
  if (timeframe === "Y1") return Date.UTC(date.getUTCFullYear() + 1, 0, 1);
  return seconds[timeframe] ? open + seconds[timeframe] * 1000 : null;
}

// Binance time-based candles use UTC boundaries, with weeks starting Monday.
export function utcStreamBounds(asOf: number, timeframe: string): { open: number; close: number } | null {
  const date = new Date(asOf);
  if (!Number.isFinite(date.getTime())) return null;
  let open: number;
  if (timeframe === "MN1" || timeframe === "Y1") {
    open = Date.UTC(date.getUTCFullYear(), timeframe === "Y1" ? 0 : date.getUTCMonth(), 1);
  } else if (timeframe === "W1") {
    open = Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate() - (date.getUTCDay() + 6) % 7);
  } else {
    const duration = syntheticBarClose(0, timeframe);
    if (duration === null || duration <= 0) return null;
    open = Math.floor(asOf / duration) * duration;
  }
  const close = syntheticBarClose(open, timeframe);
  return close === null ? null : { open, close };
}
