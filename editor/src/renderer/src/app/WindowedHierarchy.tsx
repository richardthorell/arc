import { useLayoutEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';

// Match the fixed hierarchy row size; only the visible rows and a small margin
// participate in React reconciliation and Chromium layout for large scenes.
const rowHeight = 27;
const overscan = 6;

export function WindowedHierarchy<T>({
  rows,
  rowKey,
  renderRow,
}: {
  rows: readonly T[];
  rowKey: (row: T) => string;
  renderRow: (row: T) => ReactNode;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [viewport, setViewport] = useState({ top: 0, height: 540 });
  const [focusedKey, setFocusedKey] = useState<string | null>(null);
  const pendingFocus = useRef<number | null>(null);
  const maximumTop = Math.max(0, rows.length * rowHeight - viewport.height);
  const top = Math.min(viewport.top, maximumTop);
  const first = Math.max(0, Math.floor(top / rowHeight) - overscan);
  const last = Math.min(rows.length, Math.ceil((top + viewport.height) / rowHeight) + overscan);
  const indices = Array.from({ length: last - first }, (_, index) => index + first);
  const focusedIndex = focusedKey === null ? -1 : rows.findIndex((row) => rowKey(row) === focusedKey);
  // Keep an inline rename or keyboard target mounted if it scrolls out of view.
  if (focusedIndex >= 0 && (focusedIndex < first || focusedIndex >= last)) indices.push(focusedIndex);
  indices.sort((a, b) => a - b);

  useLayoutEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const update = () => {
      const height = container.clientHeight || 540;
      setViewport((current) => ({ ...current, height }));
    };
    update();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(update);
    observer.observe(container);
    return () => observer.disconnect();
  }, []);

  useLayoutEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    if (container.scrollTop > maximumTop) container.scrollTop = maximumTop;
    if (pendingFocus.current !== null) {
      container
        .querySelector<HTMLElement>(`[data-hierarchy-index="${pendingFocus.current}"] [role="treeitem"]`)
        ?.focus();
      pendingFocus.current = null;
    }
  });

  return (
    <div
      ref={containerRef}
      className="hierarchy-tree hierarchy-tree-windowed"
      role="tree"
      aria-label="Scene hierarchy"
      onScroll={(event) => {
        const container = event.currentTarget;
        setViewport({ top: container.scrollTop, height: container.clientHeight || 540 });
      }}
      onFocusCapture={(event) => {
        const row = (event.target as HTMLElement).closest<HTMLElement>('[data-hierarchy-index]');
        if (row) setFocusedKey(rowKey(rows[Number(row.dataset.hierarchyIndex)]));
      }}
      onBlurCapture={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setFocusedKey(null);
      }}
      onKeyDown={(event) => {
        const target = event.target as HTMLElement;
        if (event.defaultPrevented || target.matches('input, textarea, select') || target.isContentEditable) return;
        const index = Number(target.closest<HTMLElement>('[data-hierarchy-index]')?.dataset.hierarchyIndex);
        if (!Number.isInteger(index)) return;
        const next =
          event.key === 'ArrowDown'
            ? Math.min(rows.length - 1, index + 1)
            : event.key === 'ArrowUp'
              ? Math.max(0, index - 1)
              : event.key === 'Home'
                ? 0
                : event.key === 'End'
                  ? rows.length - 1
                  : null;
        if (next === null || next < 0) return;
        event.preventDefault();
        pendingFocus.current = next;
        setFocusedKey(rowKey(rows[next]));
        const container = event.currentTarget;
        const rowTop = next * rowHeight;
        if (rowTop < top) container.scrollTop = rowTop;
        else if (rowTop + rowHeight > top + viewport.height) container.scrollTop = rowTop + rowHeight - viewport.height;
        setViewport((current) => ({ ...current, top: container.scrollTop }));
      }}
    >
      <div style={{ height: rows.length * rowHeight, position: 'relative' }}>
        {indices.map((index) => (
          <div
            key={rowKey(rows[index])}
            data-hierarchy-index={index}
            style={{ position: 'absolute', top: index * rowHeight, height: rowHeight, left: 0, right: 0 }}
          >
            {renderRow(rows[index])}
          </div>
        ))}
      </div>
    </div>
  );
}
