export type ChartGroup = "A" | "B" | "C" | "none";
export type ChartLink = { symbol: string; source: string; file_path?: string };
export type ChartLinks = Partial<Record<Exclude<ChartGroup, "none">, ChartLink>>;

export function updateChartLink(links: ChartLinks, group: ChartGroup, next: ChartLink): ChartLinks {
  if (group === "none") return links;
  const old = links[group];
  if (old?.symbol === next.symbol && old.source === next.source && old.file_path === next.file_path) return links;
  return { ...links, [group]: next };
}

export function nextChartGroup(group: ChartGroup): ChartGroup {
  const groups: ChartGroup[] = ["A", "B", "C", "none"];
  return groups[(groups.indexOf(group) + 1) % groups.length];
}

export function drawingScope(session: string, account: string, source: string, symbol: string, timeframe: string, filePath = ""): string {
  return ["STUDIO", "V2", session, account || "unbound", source, symbol, timeframe, filePath]
    .map(part => encodeURIComponent(part.trim().toUpperCase())).join("|");
}
