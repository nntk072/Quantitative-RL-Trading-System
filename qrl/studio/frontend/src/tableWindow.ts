/** Calculate the rows needed for a fixed-height, scrollable table. */
export function tableWindow(count: number, scrollTop: number, viewport: number, rowHeight: number, overscan = 5) {
  if (count < 0 || rowHeight <= 0 || viewport < 0 || overscan < 0) throw new RangeError("Invalid table dimensions");
  const first = Math.min(count, Math.max(0, Math.floor(scrollTop / rowHeight)));
  const start = Math.max(0, first - overscan);
  const end = Math.min(count, Math.max(start, first + Math.ceil(viewport / rowHeight) + overscan));
  return { start, end, before: start * rowHeight, after: (count - end) * rowHeight };
}
