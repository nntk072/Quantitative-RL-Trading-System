import React, { useEffect, useRef, useState } from "react";
import { utcStreamBounds } from "../chart/clock";

/** Place the remaining time beneath the current price on the chart scale. */
export function ChartPriceCountdown({ host, chart, price, barOpen, timeframe, active }: {
  host: React.RefObject<HTMLDivElement>; chart: () => any; price: number;
  barOpen: number | null; timeframe: string; active: boolean;
}) {
  const [now, setNow] = useState(Date.now);
  const [top, setTop] = useState<number | null>(null);
  const chartRef = useRef(chart);
  chartRef.current = chart;
  useEffect(() => {
    if (!active) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [active]);
  useEffect(() => {
    if (!active || !host.current) { setTop(null); return; }
    let frame = 0;
    const measure = () => {
      const el = host.current, canvas = el?.querySelector("canvas");
      const p = chartRef.current()?.convertToPixel?.([{ value: price }], { paneId: "candle_pane" })?.[0];
      if (!el || !canvas || !p || !Number.isFinite(p.y)) { setTop(null); return; }
      const y = canvas.getBoundingClientRect().top - el.getBoundingClientRect().top + Number(p.y) + 10;
      setTop(y >= 0 && y + 18 < el.clientHeight ? y : null);
    };
    const schedule = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(measure); };
    const el = host.current;
    const observer = new ResizeObserver(schedule);
    observer.observe(el);
    el.addEventListener("wheel", schedule, { passive: true });
    el.addEventListener("pointermove", schedule, { passive: true });
    schedule();
    return () => { observer.disconnect(); cancelAnimationFrame(frame); el.removeEventListener("wheel", schedule); el.removeEventListener("pointermove", schedule); };
  }, [host, price, active, now]);
  const bounds = utcStreamBounds(now, timeframe);
  if (!active || top === null || !bounds || barOpen !== bounds.open) return null;
  const seconds = Math.max(0, Math.ceil((bounds.close - now) / 1000));
  const text = seconds >= 3600
    ? `${Math.floor(seconds / 3600)}:${String(Math.floor(seconds / 60) % 60).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`
    : `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  return <span className="chart-axis-countdown" style={{ top }} aria-label={text}>{text}</span>;
}
