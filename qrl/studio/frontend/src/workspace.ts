import { useEffect, useState } from "react";

export const WORKSPACE_TABS = ["terminal", "stats", "overview", "builder", "train", "compute", "data", "files", "ops", "settings"] as const;
export type WorkspaceTab = typeof WORKSPACE_TABS[number];

export function workspaceTab(value: string | null): WorkspaceTab {
  if (value === "builder") return "terminal";
  return WORKSPACE_TABS.includes(value as WorkspaceTab) ? value as WorkspaceTab : "terminal";
}

export function readWorkspaceTab(): WorkspaceTab {
  try {
    const linked = new URLSearchParams(location.search).get("tab");
    return workspaceTab(linked ?? sessionStorage.getItem("qrl_studio_tab_v2"));
  } catch { return "terminal"; }
}

export function draftStorageKey(account: string, key: string): string {
  return `qrl_studio_workspace_v2:${encodeURIComponent(account)}:${key}`;
}

export function hasDraft(account: string, key: string): boolean {
  try { return sessionStorage.getItem(draftStorageKey(account, key)) !== null; } catch { return false; }
}

export function readDraft<T>(account: string, key: string, fallback: T): T {
  try {
    const raw = sessionStorage.getItem(draftStorageKey(account, key));
    if (!raw) return fallback;
    const value = JSON.parse(raw);
    if (value === null || typeof value !== typeof fallback || Array.isArray(value) !== Array.isArray(fallback)) return fallback;
    if (typeof value === "number" && !Number.isFinite(value)) return fallback;
    return value as T;
  } catch { return fallback; }
}

export function useDraftState<T>(account: string, key: string, fallback: T) {
  const [value, setValue] = useState<T>(() => readDraft(account, key, fallback));
  useEffect(() => {
    try { sessionStorage.setItem(draftStorageKey(account, key), JSON.stringify(value)); } catch { /* storage unavailable */ }
  }, [account, key, value]);
  return [value, setValue] as const;
}

export function canPoll(visible: boolean, documentVisible: boolean): boolean {
  return visible && documentVisible;
}
