import test from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_PLATFORM_SETTINGS, loadPlatformSettings, migratePlatformSettings, savePlatformSettings,
} from "../src/settings/platformSettings.ts";

test("legacy and current settings migrate nested values without changing defaults", () => {
  const legacy = migratePlatformSettings({
    schema: "qrl-studio-settings-v0",
    settings: { privacyMode: true, sounds: { onFill: false }, hotkeys: { buyMarket: "Alt+B" } },
  });
  assert.equal(legacy.privacyMode, true);
  assert.equal(legacy.sounds.onFill, false);
  assert.equal(legacy.sounds.onSl, DEFAULT_PLATFORM_SETTINGS.sounds.onSl);
  assert.equal(legacy.hotkeys.buyMarket, "Alt+B");
  assert.equal(DEFAULT_PLATFORM_SETTINGS.sounds.onFill, true);
  assert.deepEqual(migratePlatformSettings({ schema: "qrl-studio-settings-v1", settings: legacy }), legacy);
  assert.deepEqual(migratePlatformSettings(legacy), legacy);
});

test("invalid settings and versions are rejected without overwriting stored values", () => {
  for (const value of [null, [], { schema: 0 }, { schema: null }, { schema: "future" },
    { settings: null }, { settings: [] }, { sounds: null }, { defaultSlTicks: -1 },
    { defaultTpTicks: Infinity }, { privacyMode: "true" }]) {
    assert.throws(() => migratePlatformSettings(value));
  }
  const store = new Map<string, string>();
  Object.defineProperty(globalThis, "localStorage", { configurable: true, value: {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => store.set(key, value),
  } });
  savePlatformSettings({ ...DEFAULT_PLATFORM_SETTINGS, privacyMode: true });
  assert.equal(loadPlatformSettings().privacyMode, true);
  const key = "qrl_studio_platform_settings_v1";
  store.set(key, "{");
  assert.deepEqual(loadPlatformSettings(), DEFAULT_PLATFORM_SETTINGS);
  assert.equal(store.get(key), "{");
});
