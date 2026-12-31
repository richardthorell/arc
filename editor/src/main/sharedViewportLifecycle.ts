/** Bound shutdown waits without releasing textures still owned by Chromium.
 * Late completions keep their normal release callbacks; timeout only allows
 * window destruction to proceed when a delivery acknowledgement never arrives.
 */
export async function settleSharedViewportOperations(
  operations: readonly Promise<unknown>[],
  timeoutMs = 250,
): Promise<boolean> {
  if (operations.length === 0) return true;
  let timeout: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      Promise.allSettled(operations).then(() => true),
      new Promise<boolean>((resolve) => {
        timeout = setTimeout(() => resolve(false), timeoutMs);
      }),
    ]);
  } finally {
    if (timeout) clearTimeout(timeout);
  }
}

/** Remove per-viewport bookkeeping for a window whose Electron objects may already be destroyed. */
export function forgetWindowViewportEntries(
  targetWebContentsId: number,
  targets: Map<string, number>,
  collections: ReadonlyArray<{ delete(key: string): boolean }>,
): void {
  for (const [viewportId, ownerId] of [...targets]) {
    if (ownerId !== targetWebContentsId) continue;
    targets.delete(viewportId);
    for (const collection of collections) collection.delete(viewportId);
  }
}
