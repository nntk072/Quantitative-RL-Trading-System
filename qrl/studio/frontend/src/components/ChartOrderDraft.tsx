import React, { useEffect, useRef, useState } from "react";
import { draftBand, draftPricePnl, type TicketSide } from "../chart/ticket";

type Level = { key: string; price: number; label: string; color: string; movable?: boolean; onChange?: (price: number) => void };
type Geometry = { left: number; top: number; width: number; height: number; levels: { key: string; y: number }[] };

/** Place order draft controls over the candle pane and commit changes on release. */
export function ChartOrderDraft({ host, chart, levels, revision, precision, side, qty, pointValue, locale }: {
  host: React.RefObject<HTMLDivElement>; chart: () => any; levels: Level[]; revision: number; precision: number;
  side: TicketSide; qty: number; pointValue: number; locale: string;
}) {
  const layer = useRef<HTMLDivElement>(null);
  const [geometry, setGeometry] = useState<Geometry | null>(null);
  const [drag, setDrag] = useState<{ key: string; price: number; y: number } | null>(null);
  const dragRef = useRef<typeof drag>(null);
  const measure = () => {
    const canvas = host.current?.querySelector("canvas");
    const box = layer.current?.getBoundingClientRect();
    const api = chart();
    if (!canvas || !box || !api?.convertToPixel) return;
    const rect = canvas.getBoundingClientRect();
    const positions = levels.flatMap(level => {
      const p = api.convertToPixel([{ value: level.price }], { paneId: "candle_pane" })?.[0];
      return p && Number.isFinite(p.y) ? [{ key: level.key, y: Number(p.y) }] : [];
    });
    const next = { left: rect.left - box.left, top: rect.top - box.top, width: rect.width, height: rect.height, levels: positions };
    setGeometry(old => JSON.stringify(old) === JSON.stringify(next) ? old : next);
  };
  const measureRef = useRef(measure);
  measureRef.current = measure;
  useEffect(() => {
    let frame = 0;
    const schedule = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(() => measureRef.current()); };
    const observer = new ResizeObserver(schedule);
    if (host.current) observer.observe(host.current);
    const el = host.current;
    el?.addEventListener("wheel", schedule, { passive: true });
    el?.addEventListener("pointermove", schedule, { passive: true });
    schedule();
    return () => { observer.disconnect(); cancelAnimationFrame(frame); el?.removeEventListener("wheel", schedule); el?.removeEventListener("pointermove", schedule); };
  }, [host, revision]);
  useEffect(() => { const frame = requestAnimationFrame(measure); return () => cancelAnimationFrame(frame); }, [levels, revision]);
  const move = (e: React.PointerEvent<HTMLButtonElement>, key: string) => {
    if (!geometry || !dragRef.current || dragRef.current.key !== key) return;
    const box = layer.current!.getBoundingClientRect();
    const y = Math.max(0, Math.min(geometry.height - 1, e.clientY - box.top - geometry.top));
    const p = chart()?.convertFromPixel([{ y }], { paneId: "candle_pane" })?.[0];
    if (!p || !Number.isFinite(p.value) || p.value <= 0) return;
    const next = { key, price: Number(Number(p.value).toFixed(precision)), y };
    dragRef.current = next; setDrag(next);
  };
  return <div ref={layer} className="chart-order-draft-layer">
    {geometry && (() => {
      const entryY = geometry.levels.find(p => p.key === "entry")?.y;
      if (entryY === undefined) return null;
      return levels.filter(level => level.key === "stop" || level.key === "target").map(level => {
        const y = drag?.key === level.key ? drag.y : geometry.levels.find(p => p.key === level.key)?.y;
        const band = y === undefined ? null : draftBand(entryY, y, geometry.height);
        return band && <div key={level.key} aria-hidden="true" className={`chart-order-draft-band ${level.key}`}
          style={{ left: geometry.left, top: geometry.top + band.top, width: geometry.width, height: band.height }} />;
      });
    })()}
    {geometry && levels.map(level => {
      const rawY = drag?.key === level.key ? drag.y : geometry.levels.find(p => p.key === level.key)?.y;
      if (rawY === undefined || geometry.height < 24) return null;
      const y = Math.max(12, Math.min(geometry.height - 12, rawY));
      const clipped = rawY < 12 ? "↑" : rawY > geometry.height - 12 ? "↓" : "";
      const value = drag?.key === level.key ? drag.price : level.price;
      const entry = levels.find(p => p.key === "entry")?.price ?? 0;
      const pnl = level.key === "entry" ? null : draftPricePnl(side, entry, value, qty, pointValue);
      const amount = pnl === null ? "" : ` · ${pnl >= 0 ? "+" : "−"}${Math.abs(pnl).toLocaleString(locale, { maximumFractionDigits: 2, minimumFractionDigits: 2 })} USD`;
      return <div key={level.key} className="chart-order-draft-line" style={{ left: geometry.left, top: geometry.top + y, width: geometry.width, borderColor: clipped ? "transparent" : level.color }}>
        {level.movable ? <button style={{ background: level.color }} aria-label={level.label}
          onPointerDown={e => { e.preventDefault(); e.currentTarget.setPointerCapture(e.pointerId);
            const next = { key: level.key, price: level.price, y }; dragRef.current = next; setDrag(next); }}
          onPointerMove={e => move(e, level.key)}
          onPointerUp={e => { const result = dragRef.current; dragRef.current = null; setDrag(null);
            if (result?.key === level.key) level.onChange?.(result.price);
            if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId); }}
          onPointerCancel={() => { dragRef.current = null; setDrag(null); }}>
          {clipped} {level.label} · {value.toFixed(precision)}{amount}
        </button> : <span style={{ background: level.color }}>{clipped} {level.label} · {value.toFixed(precision)}</span>}
      </div>;
    })}
  </div>;
}
