export type JsonRecord = Record<string, any>;

const SESSION_TOKEN_KEY = "qrl_studio_session_token_v1";
let _authToken = "";
try {
  localStorage.removeItem(SESSION_TOKEN_KEY);
} catch {
  // Storage may be unavailable.
}
let _reportingError = false;

export function setAuthToken(token: string): void {
  _authToken = token.trim();
}

function studioUrl(url: string): string {
  const parsed = new URL(url, window.location.origin);
  if (parsed.origin !== window.location.origin || parsed.username || parsed.password) {
    throw new Error("Invalid Studio request");
  }
  return parsed.href;
}

function requestError(status: number, data: any): Error {
  const message = typeof data?.error === "string" ? data.error : "";
  if (/^[a-zA-Z0-9_ .,-]{1,120}$/.test(message) && !/token|password|credential|secret|bearer/i.test(message)) {
    return new Error(message);
  }
  return new Error(`HTTP ${status}`);
}

export function getAuthHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra || {}) };
  if (_authToken) {
    headers["Authorization"] = `Bearer ${_authToken}`;
  }
  return headers;
}

export async function apiGet<T = JsonRecord>(url: string, headers?: Record<string, string>): Promise<T> {
  const r = await fetch(studioUrl(url), { headers: getAuthHeaders(headers), redirect: "error" }).catch(() => {
    throw new Error("Studio connection failed");
  });
  const text = await r.text();
  let data: any = text;
  try {
    data = JSON.parse(text);
  } catch {
    // Plain text / SSE response
  }
  if (!r.ok) {
    throw requestError(r.status, data);
  }
  return data as T;
}

export async function apiPost<T = JsonRecord>(url: string, body?: unknown, headers?: Record<string, string>, keepalive = false): Promise<T> {
  const r = await fetch(studioUrl(url), {
    method: "POST",
    redirect: "error",
    keepalive,
    headers: getAuthHeaders({ "Content-Type": "application/json", ...headers }),
    body: body !== undefined ? JSON.stringify(body) : "{}",
  }).catch(() => {
    throw new Error("Studio connection failed");
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    throw requestError(r.status, data);
  }
  return data as T;
}

export function reportClientEvent(kind: string, _message: string, _stack = ""): void {
  if (_reportingError) return;
  _reportingError = true;
  fetch("/api/debug/client-events", {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      kind,
      message: "Client error",
    }),
  })
    .catch(() => {})
    .finally(() => {
      _reportingError = false;
    });
}

export function installTelemetryHooks(): void {
  window.addEventListener("error", (ev) => {
    reportClientEvent("window_error", ev.message || "script error", ev.error?.stack || "");
  });
  window.addEventListener("unhandledrejection", (ev) => {
    const reason = ev.reason;
    reportClientEvent(
      "unhandled_rejection",
      reason?.message || String(reason),
      reason?.stack || ""
    );
  });
}

export function playAlertChime(): void {
  try {
    const Ctx = window.AudioContext || (window as any).webkitAudioContext;
    if (!Ctx) return;
    const ctx = new Ctx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.value = 680;
    gain.gain.value = 0.05;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    setTimeout(() => {
      osc.stop();
      ctx.close();
    }, 180);
  } catch {
    // Ignore autoplay restrictions in headless environments
  }
}
