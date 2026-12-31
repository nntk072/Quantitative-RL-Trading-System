export type TicketSide = "long" | "short";
export type TicketType = "market" | "limit" | "stop";

/** An order draft belongs to one account and exact chart selection. */
export function chartOrderScope(account: string, source: string, symbol: string, timeframe: string, file = ""): string {
  return JSON.stringify([account, source, symbol, timeframe, file]);
}

/** Gross projected P&L in the paper account's USD contract units. */
export function draftPricePnl(side: TicketSide, entry: number, price: number, qty: number, pointValue: number): number | null {
  if (![entry, price, qty, pointValue].every(v => Number.isFinite(v) && v > 0)) return null;
  return (price - entry) * (side === "long" ? 1 : -1) * qty * pointValue;
}

/** Clip a projected price region to the visible candle pane. */
export function draftBand(a: number, b: number, height: number): { top: number; height: number } | null {
  if (![a, b, height].every(Number.isFinite) || height <= 0) return null;
  const top = Math.max(0, Math.min(height, Math.min(a, b)));
  const bottom = Math.max(0, Math.min(height, Math.max(a, b)));
  return bottom > top ? { top, height: bottom - top } : null;
}

export function paperOrderTicket(input: {
  side: TicketSide; type: TicketType; price: number; quote: number; qty: number;
  step: number | null; stop: number; target: number; reference: number; referenceSide: TicketSide;
  adaptBracket: boolean;
}) {
  const { side, type, price, quote, qty, step } = input;
  if (![price, quote, qty, step].every((v) => typeof v === "number" && Number.isFinite(v) && v > 0)) {
    throw new Error("A current quote and valid quantity are required");
  }
  if (Math.abs(qty / step! - Math.round(qty / step!)) > 1e-8) throw new Error("Quantity must follow the configured step");
  let stop = input.stop, target = input.target;
  if (input.adaptBracket) {
    const sign = input.referenceSide === "long" ? 1 : -1;
    const stopDistance = (input.reference - stop) * sign;
    const targetDistance = (target - input.reference) * sign;
    const direction = side === "long" ? 1 : -1;
    stop = Number((price - direction * stopDistance).toFixed(4));
    target = Number((price + direction * targetDistance).toFixed(4));
  }
  if (![stop, target].every((v) => Number.isFinite(v) && v > 0) ||
      !(side === "long" ? stop < price && price < target : target < price && price < stop)) {
    throw new Error("Set a valid stop and target for this side");
  }
  return { action: type === "market" ? "open" : "pending", side, order_type: type,
    entry_price: price, stop_price: stop, target_price: target, qty };
}

/** Decimal places needed to represent a published price increment. */
export function tickPrecision(tick: number | null | undefined): number {
  if (!tick || !Number.isFinite(tick) || tick <= 0) return 0;
  return Math.min(12, (tick.toFixed(12).replace(/0+$/, "").split(".")[1] || "").length);
}

/** Match a working order to one depth level using the instrument's price increment. */
export function samePriceTick(a: number, b: number, tick: number | null | undefined): boolean {
  if (![a, b].every(Number.isFinite)) return false;
  return tick && Number.isFinite(tick) && tick > 0
    ? Math.round(a / tick) === Math.round(b / tick)
    : a === b;
}

/** Whether a price follows a known instrument increment. */
export function isPriceOnTick(price: number, tick: number | null | undefined): boolean {
  if (!Number.isFinite(price) || price <= 0) return false;
  if (!tick || !Number.isFinite(tick) || tick <= 0) return true;
  const steps = price / tick;
  return Math.abs(steps - Math.round(steps)) < 1e-7;
}

/** Snap chart-generated prices to the nearest known increment. */
export function snapPrice(price: number, tick: number | null | undefined, precision: number): number {
  const snapped = tick && tick > 0 ? Math.round(price / tick) * tick : price;
  return Number(snapped.toFixed(precision));
}

export type BracketUnit = "price" | "points" | "ticks" | "usd";

/** Convert a protective price to its distance in the selected display unit. */
export function bracketAmount(unit: BracketUnit, price: number, entry: number, qty: number,
  pointValue: number, tick: number | null, direction: number): number | null {
  if (![price, entry].every(v => Number.isFinite(v) && v > 0)) return null;
  if (unit === "price") return price;
  const distance = (price - entry) * direction;
  if (distance < 0) return null;
  if (unit === "points") return distance;
  if (unit === "ticks") return tick && tick > 0 ? distance / tick : null;
  return qty > 0 && pointValue > 0 ? distance * qty * pointValue : null;
}

/** Convert a user-entered bracket distance to a chart price. */
export function bracketPrice(unit: BracketUnit, amount: number, entry: number, qty: number,
  pointValue: number, tick: number | null, direction: number): number | null {
  if (![amount, entry].every(v => Number.isFinite(v) && v > 0)) return null;
  if (unit === "price") return amount;
  if (unit === "ticks" && (!tick || tick <= 0)) return null;
  if (unit === "usd" && !(qty > 0 && pointValue > 0)) return null;
  const distance = unit === "ticks" ? amount * tick! : unit === "usd" ? amount / (qty * pointValue) : amount;
  let price = entry + direction * distance;
  if (tick && tick > 0) {
    // Round toward the entry so a cash risk limit is never increased by rounding.
    const ticks = price / tick;
    price = (direction > 0 ? Math.floor(ticks + 1e-9) : Math.ceil(ticks - 1e-9)) * tick;
  }
  return price > 0 && (price - entry) * direction > 0 ? Number(price.toPrecision(14)) : null;
}
