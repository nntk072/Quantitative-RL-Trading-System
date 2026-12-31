import React, { useEffect, useRef, useState } from "react";
import { bracketAmount, bracketPrice, type BracketUnit } from "../chart/ticket";
import { studioNumberLocale, studioText } from "../i18n";

/** Edit a linked exit in price, points, ticks or account currency. */
export function BracketField({ id, label, price, entry, qty, pointValue, tick, direction, precision, allowUsd = true, onChange }: {
  id: string; label: string; price: number; entry: number; qty: number; pointValue: number;
  tick: number | null; direction: number; precision: number; allowUsd?: boolean; onChange: (price: number) => void;
}) {
  const [unit, setUnit] = useState<BracketUnit>("price");
  const [editing, setEditing] = useState<string | null>(null);
  const last = useRef({ entry, qty, pointValue, tick, unit, direction, amount: null as number | null });
  const changeRef = useRef(onChange); changeRef.current = onChange;
  useEffect(() => {
    if (!allowUsd && unit === "usd") { setEditing(null); setUnit("price"); }
  }, [allowUsd, unit]);
  useEffect(() => {
    const old = last.current;
    const contextChanged = old.entry !== entry || old.qty !== qty || old.pointValue !== pointValue || old.tick !== tick || old.direction !== direction;
    if (contextChanged && old.unit === unit && unit !== "price" && old.amount !== null) {
      const next = bracketPrice(unit, old.amount, entry, qty, pointValue, tick, direction);
      if (next !== null && Math.abs(next - price) > 10 ** -precision / 2) {
        last.current = { entry, qty, pointValue, tick, unit, direction, amount: old.amount };
        changeRef.current(Number(next.toFixed(precision))); return;
      }
    }
    last.current = { entry, qty, pointValue, tick, unit, direction,
      amount: bracketAmount(unit, price, entry, qty, pointValue, tick, direction) };
  }, [unit, price, entry, qty, pointValue, tick, direction, precision]);
  const amount = bracketAmount(unit, price, entry, qty, pointValue, tick, direction);
  const display = amount === null ? "" : String(Number(amount.toFixed(unit === "price" ? precision : 4)));
  return <div className="field bracket-field">
    <label htmlFor={id}>{label}</label>
    <div><input id={id} type="number" step="any" value={editing ?? display}
      onFocus={() => setEditing(display)} onBlur={() => setEditing(null)}
      onChange={e => {
        const value = e.target.value; setEditing(value);
        const next = bracketPrice(unit, Number(value), entry, qty, pointValue, tick, direction);
        if (next !== null) changeRef.current(Number(next.toFixed(precision)));
      }} />
      <select aria-label={label + " · " + studioText("Unit")} value={unit} onChange={e => { setEditing(null); setUnit(e.target.value as BracketUnit); }}>
        <option value="price">{studioText("Price")}</option><option value="points">{studioText("Points")}</option>
        <option value="ticks" disabled={!tick}>{studioText("Ticks")}</option><option value="usd" disabled={!allowUsd}>{studioText("USD")}</option>
      </select>
    </div>
    {!allowUsd && <small>{studioText("USD stop distance requires quantity sizing.")}</small>}
    {unit !== "price" && <small>{studioText("Price")} {price.toLocaleString(studioNumberLocale(), { maximumFractionDigits: precision })}</small>}
  </div>;
}
