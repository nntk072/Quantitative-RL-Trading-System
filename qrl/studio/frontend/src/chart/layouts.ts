import type { IJsonBorderNode, IJsonModel } from "flexlayout-react";

export type LayoutPresetKey = "topstepx" | "focus" | "scalper" | "strategy" | "multichart" | "quad";

export const PANEL_CATALOG: { component: string; name: string }[] = [
  { component: "chart", name: "Chart (Primary)" },
  { component: "chart2", name: "Chart 2 (H1 MTF)" },
  { component: "chart_extra", name: "Extra Chart (Independent)" },
  { component: "exec_deck", name: "Pro Execution Deck (Scalp/DOM/Order)" },
  { component: "watchlist", name: "Watchlist" },
  { component: "order_ticket", name: "Order Ticket" },
  { component: "dom", name: "QRL DOM" },
  { component: "copilot", name: "Model Copilot" },
  { component: "alerts", name: "Alerts" },
  { component: "news", name: "News" },
  { component: "disk_browser", name: "Files & Disk" },
  { component: "tester", name: "Strategy Tester" },
  { component: "builder", name: "Strategy Builder" },
  { component: "script_editor", name: "Script Editor" },
  { component: "copy_trader", name: "Copy Trader" },
  { component: "ledger", name: "Trade Ledger & Journal" },
  { component: "object_tree", name: "Object Tree" },
  { component: "data_window", name: "Data Window" },
];

function buildBorders(rightSelected = -1, bottomSelected = -1): IJsonBorderNode[] {
  return [
    {
      type: "border",
      location: "right",
      size: 356,
      minSize: 270,
      selected: rightSelected,
      children: [
        { type: "tab", id: "b-watchlist", name: "Watchlist", component: "watchlist", enableClose: false },
        { type: "tab", id: "b-copilot", name: "AI Copilot", component: "copilot", enableClose: false },
        { type: "tab", id: "b-alerts", name: "Alerts", component: "alerts", enableClose: false },
        { type: "tab", id: "b-news", name: "News", component: "news", enableClose: false },
        { type: "tab", id: "b-execution", name: "Execution", component: "exec_deck", enableClose: false },
      ],
    },
    {
      type: "border",
      location: "bottom",
      size: 235,
      minSize: 135,
      selected: bottomSelected,
      children: [
        { type: "tab", id: "b-tester", name: "Strategy Tester", component: "tester", enableClose: false },
        { type: "tab", id: "b-builder", name: "Strategy Builder", component: "builder", enableClose: false },
        { type: "tab", id: "b-script", name: "Script Editor", component: "script_editor", enableClose: false },
        { type: "tab", id: "b-copy", name: "Copy Trader", component: "copy_trader", enableClose: false },
        { type: "tab", id: "b-ledger", name: "Trade Ledger & Journal", component: "ledger", enableClose: false },
      ],
    },
    { type: "border", location: "left", size: 320, minSize: 240, selected: -1, children: [] },
    { type: "border", location: "top", size: 240, minSize: 135, selected: -1, children: [] },
  ];
}

export function buildLayoutPreset(key: LayoutPresetKey): IJsonModel {
  if (key === "quad") {
    const pane = (component: string, name: string, config?: { timeframe: string; group: string }) => ({
      type: "tabset" as const, weight: 50,
      children: [{ type: "tab" as const, component, name, enableClose: false, config }],
    });
    return {
      global: { tabEnableFloat: false },
      borders: buildBorders(),
      layout: { type: "row", weight: 100, children: [
        { type: "row", weight: 50, children: [pane("chart", "Chart 1"), pane("chart2", "Chart 2")] },
        { type: "row", weight: 50, children: [
          pane("chart_extra", "Chart 3", { timeframe: "H4", group: "B" }),
          pane("chart_extra", "Chart 4", { timeframe: "D1", group: "B" }),
        ] },
      ] },
    };
  }
  if (key === "topstepx" || key === "scalper") {
    return {
      global: { tabEnableFloat: false },
      borders: buildBorders(0, -1),
      layout: {
        type: "row",
        weight: 100,
        children: [
          {
            type: "tabset",
            weight: 100,
            children: [{ type: "tab", name: "Chart", component: "chart", enableClose: false }],
          },
        ],
      },
    };
  }

  if (key === "strategy") {
    return {
      global: { tabEnableFloat: false, rootOrientationVertical: true },
      borders: buildBorders(0, -1).slice(0, 1),
      layout: {
        type: "row",
        weight: 100,
        children: [
          {
            type: "tabset",
            weight: 60,
            children: [{ type: "tab", name: "Chart", component: "chart", enableClose: false }],
          },
          {
            type: "tabset",
            weight: 40,
            children: [
              { type: "tab", name: "Strategy Tester", component: "tester" },
              { type: "tab", name: "Strategy Builder", component: "builder" },
              { type: "tab", name: "Script Editor", component: "script_editor" },
              { type: "tab", name: "Copy Trader", component: "copy_trader" },
              { type: "tab", name: "Trade Ledger & Journal", component: "ledger" },
            ],
          },
        ],
      },
    };
  }

  if (key === "multichart") {
    return {
      global: { tabEnableFloat: false },
      borders: buildBorders(-1, -1),
      layout: {
        type: "row",
        weight: 100,
        children: [
          {
            type: "tabset",
            weight: 50,
            children: [{ type: "tab", name: "Chart M15", component: "chart", enableClose: false }],
          },
          {
            type: "tabset",
            weight: 50,
            children: [{ type: "tab", name: "Chart H1 MTF", component: "chart2" }],
          },
        ],
      },
    };
  }

  return {
    global: { tabEnableFloat: false },
    borders: buildBorders(-1, -1),
    layout: {
      type: "row",
      weight: 100,
      children: [
        {
          type: "tabset",
          weight: 100,
          children: [{ type: "tab", name: "Chart", component: "chart", enableClose: false }],
        },
      ],
    },
  };
}
