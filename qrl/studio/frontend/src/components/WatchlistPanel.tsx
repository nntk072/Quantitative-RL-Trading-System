import { studioNumberLocale } from "../i18n";
import { studioText } from "../i18n";
import React, { useEffect, useMemo, useState } from "react";
import { apiGet } from "../api";

export interface WatchlistQuote {
  ticker: string;
  name: string;
  exchange: string;
  market: string;
  source: string;
  group: string;
  price_precision: number;
  last: number | null;
  prev_close: number | null;
  change: number | null;
  change_pct: number | null;
  day_high: number | null;
  day_low: number | null;
  volume: number | null;
  sparkline: number[];
  is_synthetic_demo?: boolean;
  paper_supported?: boolean;
  actual_source: string | null;
  status: "unavailable" | "demo" | "historical" | "stream";
  as_of?: number | null;
}

interface Props {
  activeSymbol: string;
  accountRevision?: number;
  liveQuoteOverride?: { ticker: string; last: number; high?: number; low?: number; volume?: number } | null;
  onSelectSymbol: (ticker: string, source: string) => void;
  onQuickTrade: (ticker: string, last: number, source: string) => void;
  onQuickAlert: (ticker: string, last: number, source: string) => void;
}

const STORAGE_KEY = "qrl_studio_watchlist_symbols_v1";
const GROUP_ORDER = ["INDICES & FUTURES", "CRYPTO 24/7", "STOCKS & FX"];

function fmtPrice(v: number | null, precision = 2): string {
  if (v === null || !Number.isFinite(v)) return "—";
  return v.toLocaleString(studioNumberLocale(), {
    minimumFractionDigits: Math.min(precision, 8),
    maximumFractionDigits: Math.min(precision, 8),
  });
}

function fmtVol(v: number | null): string {
  if (v === null || !Number.isFinite(v) || v <= 0) return "—";
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(1)}K`;
  return v.toFixed(0);
}

const Sparkline: React.FC<{ data: number[]; positive: boolean }> = ({ data, positive }) => {
  const pts = data.length >= 2 ? data : [1, 1];
  const min = Math.min(...pts);
  const max = Math.max(...pts);
  const span = max - min || 1;
  const w = 50;
  const h = 18;
  const poly = pts
    .map((v, i) => {
      const x = (i / (pts.length - 1)) * w;
      const y = h - 2 - ((v - min) / span) * (h - 4);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  const color = positive ? "#26a69a" : "#ef5350";
  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} className="wl-spark">
      <polyline fill="none" stroke={color} strokeWidth="1.4" strokeLinejoin="round" points={poly} />
    </svg>
  );
};

export const WatchlistPanel: React.FC<Props> = ({
  activeSymbol,
  accountRevision,
  liveQuoteOverride,
  onSelectSymbol,
  onQuickTrade,
  onQuickAlert,
}) => {
  const [quotes, setQuotes] = useState<WatchlistQuote[]>([]);
  const [customTickers, setCustomTickers] = useState<string[] | null>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed) && parsed.length > 0) {
          return parsed.map(String).map(s => s.toUpperCase() === "US100.CASH" ? "^NDX" : s);
        }
      }
    } catch {
      // ignore storage errors
    }
    return null;
  });
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});
  const [query, setQuery] = useState("");
  const [searchResults, setSearchResults] = useState<any[]>([]);
  const [adding, setAdding] = useState(false);
  const [quoteState, setQuoteState] = useState<"loading" | "ready" | "error">("loading");
  const [addError, setAddError] = useState("");

  const loadQuotes = (tickers: string[] | null) => {
    setQuoteState("loading");
    const qs = tickers && tickers.length ? `&symbols=${encodeURIComponent(tickers.join(","))}` : "";
    apiGet<{ quotes: WatchlistQuote[] }>(`/api/watchlist/quotes?refresh=1${qs}`)
      .then((d) => { setQuotes(d.quotes || []); setQuoteState("ready"); })
      .catch(() => setQuoteState("error"));
  };

  useEffect(() => {
    loadQuotes(customTickers);
    const timer = window.setInterval(() => { if (!document.hidden) loadQuotes(customTickers); }, 60000);
    return () => window.clearInterval(timer);
  }, [customTickers, accountRevision]);

  useEffect(() => {
    if (!adding) return;
    const t = window.setTimeout(() => {
      apiGet(`/api/symbols/search?q=${encodeURIComponent(query)}`)
        .then((d) => setSearchResults((d.symbols || []).filter((s: any) => ["yfinance", "binance"].includes(s.source))))
        .catch(() => setSearchResults([]));
    }, 120);
    return () => window.clearTimeout(t);
  }, [query, adding]);

  const mergedQuotes = useMemo(() => {
    if (!liveQuoteOverride) return quotes;
    return quotes.map((q) => {
      if (q.ticker.toUpperCase() !== liveQuoteOverride.ticker.toUpperCase()) return q;
      const last = Number(liveQuoteOverride.last);
      const change = q.prev_close === null ? null : Number((last - q.prev_close).toFixed(q.price_precision));
      const change_pct = q.prev_close ? Number((((last - q.prev_close) / q.prev_close) * 100).toFixed(2)) : null;
      const day_high = Math.max(q.day_high ?? last, Number(liveQuoteOverride.high ?? last));
      const day_low = Math.min(q.day_low ?? last, Number(liveQuoteOverride.low ?? last));
      const spark = [...q.sparkline.slice(-19), last];
      return {
        ...q,
        actual_source: q.source,
        status: "stream" as const,
        last,
        change,
        change_pct,
        day_high,
        day_low,
        volume: liveQuoteOverride.volume ?? q.volume,
        sparkline: spark,
      };
    });
  }, [quotes, liveQuoteOverride]);

  const persistList = (nextTickers: string[]) => {
    setCustomTickers(nextTickers);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(nextTickers));
    } catch {
      // ignore
    }
    loadQuotes(nextTickers);
  };

  const addSymbol = async (ticker: string, source: string) => {
    setAddError("");
    try {
      const d = await apiGet<{ quotes: WatchlistQuote[] }>(`/api/watchlist/quotes?refresh=1&symbols=${encodeURIComponent(ticker)}`);
      if (!d.quotes?.some(q => q.ticker === ticker && q.actual_source === source && q.last !== null && !q.is_synthetic_demo)) {
        setAddError(studioText("No verified quote available from this source"));
        return;
      }
    } catch { setAddError(studioText("Source refresh failed")); return; }
    const base = customTickers ?? quotes.map((q) => q.ticker);
    if (!base.some((s) => s.toUpperCase() === ticker.toUpperCase())) {
      persistList([...base, ticker]);
    }
    setAdding(false);
    setQuery("");
  };

  const removeSymbol = (ticker: string, ev: React.MouseEvent) => {
    ev.stopPropagation();
    const base = customTickers ?? quotes.map((q) => q.ticker);
    const next = base.filter((s) => s.toUpperCase() !== ticker.toUpperCase());
    if (next.length > 0) persistList(next);
  };

  const grouped = useMemo(() => {
    const map: Record<string, WatchlistQuote[]> = {};
    for (const q of mergedQuotes.filter(q => q.actual_source === q.source && q.last !== null && !q.is_synthetic_demo)) {
      const g = q.group || "STOCKS & FX";
      if (!map[g]) map[g] = [];
      map[g].push(q);
    }
    return GROUP_ORDER.filter((g) => map[g]?.length).map((g) => [g, map[g]] as [string, WatchlistQuote[]]);
  }, [mergedQuotes]);

  const verifiedQuotes = mergedQuotes.filter(q => q.actual_source === q.source && q.last !== null && !q.is_synthetic_demo);
  const detail =
    verifiedQuotes.find((q) => q.ticker.toUpperCase() === activeSymbol.toUpperCase()) || verifiedQuotes[0] || null;
  const rangePct = (() => {
    if (!detail || detail.last === null || detail.day_high === null || detail.day_low === null) return 50;
    const span = detail.day_high - detail.day_low;
    if (span <= 0) return 50;
    return Math.max(0, Math.min(100, ((detail.last - detail.day_low) / span) * 100));
  })();

  return (
    <div className="wl-root">
      <div className="wl-header">
        <span className="wl-title">{studioText("Watchlist")}</span>
        <div className="wl-actions">
          <button
            className={`btn btn-sm ${adding ? "" : "btn-sec"}`}
            onClick={() => setAdding((v) => !v)}
            title={studioText("Add symbol to watchlist")}
          >
            {adding ? studioText("Close") : "+"}
          </button>
          <button
            className="btn btn-sec btn-sm"
            onClick={() => loadQuotes(customTickers)}
            title={studioText("Refresh quotes")}
          >
            ↻
          </button>
        </div>
      </div>

      {adding && (
        <div className="wl-search-wrap">
          <input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={studioText("Search ticker (NQ, BTC, AAPL...)")}
            className="wl-search-input"
          />
          <div className="wl-search-results">
            {searchResults.slice(0, 8).map((s) => (
              <button key={s.ticker} className="wl-search-item" onClick={() => void addSymbol(s.ticker, s.source)}>
                <span>
                  <b>{s.ticker}</b> <span className="muted">{s.name}</span>
                </span>
                <span className="badge b-info">{String(s.exchange || s.source).toUpperCase()}</span>
              </button>
            ))}
            {addError && <p role="status">{addError}</p>}
          </div>
        </div>
      )}

      <div className="wl-cols-head">
        <span>{studioText("Symbol")}</span>
        <span className="wl-num">{studioText("Last")}</span>
        <span className="wl-num">{studioText("Chg")}</span>
        <span className="wl-num">{studioText("Chg%")}</span>
        <span className="wl-num">20b</span>
      </div>

      <div className="wl-list">
        {quoteState === "error" && <p role="status">{studioText("Source refresh failed")}</p>}
        {!grouped.length && quoteState !== "error" && <p role="status">{studioText(quoteState === "loading" ? "Loading market data" : "No verified quote available from this source")}</p>}
        {grouped.map(([group, items]) => {
          const isCollapsed = Boolean(collapsed[group]);
          return (
            <div key={group} className="wl-group">
              <div
                className="wl-group-head"
                onClick={() => setCollapsed((prev) => ({ ...prev, [group]: !prev[group] }))}
              >
                <span>{isCollapsed ? "▸" : "▾"} {group}</span>
                <span className="muted">{items.length}</span>
              </div>
              {!isCollapsed &&
                items.map((q) => {
                  const pos = q.change !== null && q.change >= 0;
                  const active = q.ticker.toUpperCase() === activeSymbol.toUpperCase();
                  return (
                    <div
                      key={q.ticker}
                      className={`wl-row ${active ? "active" : ""}`}
                      onClick={() => { if (["yfinance", "binance", "local_csv", "demo"].includes(q.source)) onSelectSymbol(q.ticker, q.source); }}
                      title={`${q.name} · ${q.actual_source || q.source} · ${q.as_of ? new Date(q.as_of * 1000).toISOString() : studioText("Unavailable")}`}
                    >
                      <span className="wl-sym">
                        <button className="wl-select-symbol" onClick={ev => { ev.stopPropagation(); onSelectSymbol(q.ticker, q.source); }}>{q.ticker}</button>
                        <small className="wl-source">{q.source === "yfinance" ? studioText("Yahoo") : q.source === "binance" ? "Binance" : q.source}</small>
                        <button
                          className="wl-rm"
                          onClick={(ev) => removeSymbol(q.ticker, ev)}
                          title={studioText("Remove {0}", [q.ticker])}
                        >
                          ×
                        </button>
                      </span>
                      <span className="wl-num wl-last">{fmtPrice(q.last, q.price_precision)}</span>
                      <span className={`wl-num ${q.change === null ? "muted" : pos ? "pos" : "neg"}`}>
                        {pos ? "+" : ""}
                        {fmtPrice(q.change, q.price_precision)}
                      </span>
                      <span className={`wl-num ${q.change === null ? "muted" : pos ? "pos" : "neg"}`}>
                        {pos ? "+" : ""}
                        {q.change_pct === null ? "—" : `${q.change_pct.toFixed(2)}%`}
                      </span>
                      <span className="wl-spark-cell">
                        {q.sparkline.length >= 2 && <Sparkline data={q.sparkline} positive={pos} />}
                      </span>
                    </div>
                  );
                })}
            </div>
          );
        })}
      </div>

      {detail && (
        <div className="wl-detail">
          <div className="wl-detail-top">
            <div>
              <div className="wl-detail-sym">
                {detail.ticker} <span className="badge b-info">{detail.exchange}</span>
              </div>
              <div className="muted wl-detail-name">{detail.name}</div>
              <div className="muted wl-detail-name">
                {detail.source === "yfinance" ? studioText("Yahoo") : detail.source === "binance" ? "Binance" : detail.source}
                {detail.as_of ? ` · ${new Date(detail.as_of * 1000).toISOString().slice(0, 16).replace("T", " ")} UTC` : ""}
              </div>
            </div>
            <div className={`wl-detail-price ${detail.change === null ? "muted" : detail.change >= 0 ? "pos" : "neg"}`}>
              {detail.last === null ? studioText("Unavailable") : fmtPrice(detail.last, detail.price_precision)}
            </div>
          </div>

          {detail.last !== null && <div className="wl-range-wrap">
            <div className="wl-range-labels">
              <span>L {fmtPrice(detail.day_low, detail.price_precision)}</span>
              <span className="muted">{studioText("Vol ")}{fmtVol(detail.volume)}</span>
              <span>H {fmtPrice(detail.day_high, detail.price_precision)}</span>
            </div>
            <div className="wl-range-track">
              <div className="wl-range-dot" style={{ left: `${rangePct}%` }} />
            </div>
          </div>}

          <div className="wl-detail-btns">
            <button
              className="btn btn-ok btn-sm"
              style={{ flex: 1 }}
              disabled={detail.last === null || !detail.paper_supported}
              onClick={() => { if (detail.last !== null) onQuickTrade(detail.ticker, detail.last, detail.source); }}
            >{studioText("Trade")}</button>
            <button
              className="btn btn-sec btn-sm"
              style={{ flex: 1 }}
              disabled={detail.last === null}
              onClick={() => { if (detail.last !== null) onQuickAlert(detail.ticker, detail.last, detail.source); }}
            >{studioText("Alert")}</button>
          </div>
        </div>
      )}
    </div>
  );
};
