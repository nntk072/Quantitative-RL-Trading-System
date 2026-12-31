import { useEffect, useState, type ReactElement, type RefObject } from "react";
import { tableWindow } from "../tableWindow";

const ROW_HEIGHT = 36;
const VIRTUAL_THRESHOLD = 40;

interface Props {
  scrollRef: RefObject<HTMLDivElement>;
  count: number;
  columns: number;
  resetKey: string;
  enabled?: boolean;
  renderRow: (index: number) => ReactElement;
}

/** Render a bounded window of fixed-height rows inside a scrollable table. */
export function VirtualTableBody({ scrollRef, count, columns, resetKey, enabled = true, renderRow }: Props) {
  const virtual = enabled && count > VIRTUAL_THRESHOLD;
  const [dimensions, setDimensions] = useState({ top: 0, height: 240 });
  useEffect(() => {
    const scroll = scrollRef.current;
    if (!scroll) return;
    scroll.scrollTop = 0;
    const update = () => {
      const header = scroll.querySelector("thead")?.getBoundingClientRect().height || 0;
      const next = { top: scroll.scrollTop, height: Math.max(0, scroll.clientHeight - header) };
      setDimensions(previous => previous.top === next.top && previous.height === next.height ? previous : next);
    };
    update();
    scroll.addEventListener("scroll", update, { passive: true });
    const observer = new ResizeObserver(update);
    observer.observe(scroll);
    return () => { scroll.removeEventListener("scroll", update); observer.disconnect(); };
  }, [scrollRef, resetKey]);
  const window = virtual
    ? tableWindow(count, dimensions.top, dimensions.height, ROW_HEIGHT)
    : { start: 0, end: count, before: 0, after: 0 };
  const spacer = (height: number) => height > 0 && (
    <tr aria-hidden="true">
      <td colSpan={columns} style={{ height, padding: 0, border: 0, lineHeight: 0 }} />
    </tr>
  );
  return (
    <tbody>
      {spacer(window.before)}
      {Array.from({ length: window.end - window.start }, (_, offset) => renderRow(window.start + offset))}
      {spacer(window.after)}
    </tbody>
  );
}
