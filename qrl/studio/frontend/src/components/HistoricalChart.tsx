import { chartLocale } from "../chart/chartLocales";
import type { StudioLanguage } from "../i18n";
import { studioText } from "../i18n";
import React, { useEffect, useRef, useState } from "react";
import * as klinecharts from "klinecharts";
import { apiPost } from "../api";

export type HistoricalSelection = { run: string; position_id: string };

export function HistoricalChart({ selection, theme, language, onClose }: {
  selection: HistoricalSelection;
  theme: "dark" | "light";
  language: StudioLanguage;
  onClose: () => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const chart = useRef<klinecharts.Chart | null>(null);
  const [evidence, setEvidence] = useState<any>(null);
  const [error, setError] = useState("");
  const [playing, setPlaying] = useState(false);
  const [busy, setBusy] = useState(false);
  const request = useRef(0);

  useEffect(() => {
    let active = true;
    setEvidence(null);
    setError("");
    setPlaying(false);
    apiPost<any>("/api/results/replay", selection).then(result => {
      if (!active) return;
      setEvidence(result);
    }).catch(e => { if (active) setError(e.message); });
    return () => { active = false; request.current++; };
  }, [selection.run, selection.position_id]);

  const seek = async (step: number) => {
    const identity = ++request.current;
    setBusy(true);
    try {
      const result = await apiPost<any>("/api/results/replay", { ...selection, replay_step: step });
      if (identity === request.current) { setEvidence(result); setError(""); }
    } catch (e: any) {
      if (identity === request.current) { setError(e.message); setPlaying(false); }
    } finally {
      if (identity === request.current) setBusy(false);
    }
  };

  useEffect(() => {
    const element = host.current;
    if (!element) return;
    const instance = klinecharts.init(element, { styles: theme, timezone: "UTC", locale: chartLocale(language) });
    chart.current = instance;
    return () => {
      if (instance) klinecharts.dispose(instance);
      chart.current = null;
    };
  }, [theme]);

  useEffect(() => { chart.current?.setLocale(chartLocale(language)); }, [language]);

  useEffect(() => {
    if (!evidence || !chart.current) return;
    chart.current.applyNewData(evidence.candles.map((bar: any) => ({
      timestamp: Number(bar.time) * 1000,
      open: Number(bar.open), high: Number(bar.high), low: Number(bar.low),
      close: Number(bar.close), volume: Number(bar.volume || 0),
    })));
  }, [evidence, theme]);

  useEffect(() => {
    const instance = chart.current;
    if (!instance) return;
    instance.removeOverlay({ groupId: "recorded-position" });
    for (const [key, color] of [
      ["entry_price", "#4389df"], ["sl_price", "#d65353"], ["tp_price", "#26976c"],
      ["exit_price", "#8d69cf"],
    ]) {
      const value = evidence?.position?.[key];
      if (typeof value !== "number" || !Number.isFinite(value)) continue;
      instance.createOverlay({
        name: "horizontalStraightLine", groupId: "recorded-position", lock: true,
        points: [{ value }], styles: { line: { color } },
      });
    }
  }, [evidence, theme]);

  useEffect(() => {
    if (!playing || !evidence || busy) return;
    if (!evidence.can_step) { setPlaying(false); return; }
    const timer = window.setTimeout(() => { void seek(evidence.replay_step + 1); }, 500);
    return () => window.clearTimeout(timer);
  }, [playing, evidence, busy]);

  return <section className="card" aria-label={studioText("Historical chart workspace")}>
    <button onClick={onClose}>{studioText("Return to active chart")}</button>
    <h2>{studioText("Historical chart")}</h2>
    {error && <p role="alert">{studioText(error)}</p>}
    {evidence && <p>{evidence.symbol} · {evidence.timeframe} · {evidence.resolution} · {evidence.run}</p>}
    <div ref={host} aria-label={studioText("Recorded price chart")} style={{ width: "100%", height: 420 }} />
    {evidence && <>
      <button disabled={busy || !evidence.replay_step} onClick={() => {
        setPlaying(false); void seek(0);
      }}>{studioText("Return to decision")}</button>
      <button disabled={busy || !evidence.can_step} onClick={() => {
        setPlaying(false); void seek(evidence.replay_step + 1);
      }}>{studioText("Next recorded bar")}</button>
      <button disabled={!playing && !evidence.can_step} onClick={() => setPlaying(!playing)}>
        {playing ? studioText("Pause replay") : studioText("Play replay")}
      </button>
      <p>{evidence.replay_as_of}</p>
      <h3>{studioText("Recorded position levels")}</h3>
      <pre className="log-box">{JSON.stringify(evidence.position, null, 2)}</pre>
      <p>{studioText("Archived spread · ")}{(() => {
        const tick = evidence.ticks?.at(-1);
        return tick && Number.isFinite(tick.ask) && Number.isFinite(tick.bid)
          ? String(tick.ask - tick.bid) : "Unavailable";
      })()}</p>
      <h3>{studioText("Decision context")}</h3>
      <pre className="log-box">{JSON.stringify({
        decision: evidence.decision_id, as_of: evidence.as_of, features: evidence.features,
        mask: evidence.mask, action: evidence.action, reason: evidence.reason,
        ...evidence.decision_context,
      }, null, 2)}</pre>
    </>}
  </section>;
}
