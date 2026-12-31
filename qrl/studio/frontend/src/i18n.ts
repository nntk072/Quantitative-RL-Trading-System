import { englishMessages, type MessageKey } from "./locales/en.ts";
import { vietnameseMessages } from "./locales/vi.ts";

export interface StudioMessage {
  key: MessageKey;
  values?: readonly unknown[];
}

export type StudioLanguage = "en" | "vi";

const english = new Set<string>(englishMessages);
let currentLanguage: StudioLanguage = "en";

export function setStudioLocale(language: StudioLanguage): void {
  currentLanguage = language;
}

export function studioNumberLocale(): string {
  return currentLanguage === "vi" ? "vi-VN" : "en-US";
}

export function studioText(message: string, values: readonly unknown[] = []): string {
  const text = currentLanguage === "vi" && english.has(message)
    ? vietnameseMessages[message as MessageKey]
    : message;
  return text.replace(/\{(\d+)\}/g, (match, index: string) =>
    Number(index) < values.length ? String(values[Number(index)]) : match);
}
