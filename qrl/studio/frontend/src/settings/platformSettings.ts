import type { StudioLanguage } from "../i18n";

export interface PlatformSounds {
  enabled: boolean;
  onFill: boolean;
  onTp: boolean;
  onSl: boolean;
  onReject: boolean;
  onLockout: boolean;
}

export interface PlatformHotkeys {
  buyMarket: string;
  sellMarket: string;
  joinBid: string;
  joinAsk: string;
  flattenAll: string;
  cancelAll: string;
  reverse: string;
  moveToBe: string;
}

export interface PlatformSettings {
  language: StudioLanguage;
  privacyMode: boolean;
  confirmMarket: boolean;
  confirmFlatten: boolean;
  confirmReverse: boolean;
  confirmCancelAll: boolean;
  oneClickTrading: boolean;
  defaultSlTicks: number;
  defaultTpTicks: number;
  defaultBeTicks: number;
  defaultTrailTicks: number;
  sounds: PlatformSounds;
  hotkeys: PlatformHotkeys;
  compactMode: boolean;
  timezone: string;
}

export const DEFAULT_PLATFORM_SETTINGS: PlatformSettings = {
  language: "en",
  privacyMode: false,
  confirmMarket: false,
  confirmFlatten: true,
  confirmReverse: false,
  confirmCancelAll: false,
  oneClickTrading: true,
  defaultSlTicks: 40,
  defaultTpTicks: 80,
  defaultBeTicks: 0,
  defaultTrailTicks: 0,
  sounds: {
    enabled: true,
    onFill: true,
    onTp: true,
    onSl: true,
    onReject: true,
    onLockout: true,
  },
  hotkeys: {
    buyMarket: "Shift+B",
    sellMarket: "Shift+S",
    joinBid: "Alt+B",
    joinAsk: "Alt+A",
    flattenAll: "Shift+F",
    cancelAll: "Shift+C",
    reverse: "Shift+R",
    moveToBe: "Alt+E",
  },
  compactMode: false,
  timezone: "UTC",
};

export const PLATFORM_SETTINGS_STORAGE_KEY = "qrl_studio_platform_settings_v1";

export function migratePlatformSettings(input: unknown): PlatformSettings {
  if (!input || typeof input !== "object" || Array.isArray(input)) throw new Error("Invalid settings");
  const document = input as Record<string, unknown>;
  if ("schema" in document && !["qrl-studio-settings-v0", "qrl-studio-settings-v1"].includes(document.schema as string))
    throw new Error("Unsupported settings version");
  const source = ("settings" in document ? document.settings : document) as Record<string, unknown>;
  if (!source || typeof source !== "object" || Array.isArray(source)) throw new Error("Invalid settings");
  const copy = <T extends object>(defaults: T, values: Record<string, unknown>): T => {
    const result = { ...defaults } as Record<string, unknown>;
    for (const [key, fallback] of Object.entries(defaults)) {
      const value = values[key];
      if (value === undefined) continue;
      if (typeof fallback === "object") {
        if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid settings");
        result[key] = copy(fallback, value as Record<string, unknown>);
      } else {
        if (typeof value !== typeof fallback || (typeof value === "number" && (!Number.isFinite(value) || value < 0)))
          throw new Error("Invalid settings");
        result[key] = value;
      }
    }
    return result as T;
  };
  if (source.language !== undefined && source.language !== "en" && source.language !== "vi")
    throw new Error("Invalid settings");
  return copy(DEFAULT_PLATFORM_SETTINGS, source);
}

export function loadPlatformSettings(): PlatformSettings {
  try {
    const raw = localStorage.getItem(PLATFORM_SETTINGS_STORAGE_KEY);
    if (!raw) return DEFAULT_PLATFORM_SETTINGS;
    return migratePlatformSettings(JSON.parse(raw));
  } catch {
    return DEFAULT_PLATFORM_SETTINGS;
  }
}

export function savePlatformSettings(next: PlatformSettings): void {
  try {
    localStorage.setItem(PLATFORM_SETTINGS_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // ignore storage quota errors
  }
}

export function maskMoney(formatted: string, privacy: boolean): string {
  return privacy ? "••••" : formatted;
}

export type StudioSoundKind = "fill" | "tp" | "sl" | "reject" | "lockout";

export function playStudioSound(kind: StudioSoundKind, settings?: PlatformSettings): void {
  const s = settings || loadPlatformSettings();
  if (!s.sounds.enabled) return;
  if (kind === "fill" && !s.sounds.onFill) return;
  if (kind === "tp" && !s.sounds.onTp) return;
  if (kind === "sl" && !s.sounds.onSl) return;
  if (kind === "reject" && !s.sounds.onReject) return;
  if (kind === "lockout" && !s.sounds.onLockout) return;

  try {
    const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);
    const freqMap: Record<StudioSoundKind, number[]> = {
      fill: [660, 880],
      tp: [523, 659, 784],
      sl: [320, 220],
      reject: [180, 150],
      lockout: [240, 200, 160],
    };
    const freqs = freqMap[kind];
    osc.type = kind === "tp" || kind === "fill" ? "sine" : "triangle";
    gain.gain.setValueAtTime(0.06, ctx.currentTime);
    freqs.forEach((f, idx) => {
      osc.frequency.setValueAtTime(f, ctx.currentTime + idx * 0.08);
    });
    gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + freqs.length * 0.08 + 0.08);
    osc.start(ctx.currentTime);
    osc.stop(ctx.currentTime + freqs.length * 0.08 + 0.1);
  } catch {
    // ignore autoplay restriction errors
  }
}
