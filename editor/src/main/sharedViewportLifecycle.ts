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
/** Deliver one imported texture while keeping producer ownership tied to Chromium's references. */
export async function deliverSharedViewportTexture<Texture extends { release(): void }>(
  importTexture: (allReferencesReleased: () => void) => Texture,
  deliver: (texture: Texture) => Promise<void>,
  releaseProducer: () => void,
): Promise<void> {
  let texture: Texture;
  try {
    texture = importTexture(releaseProducer);
  } catch (error) {
    releaseProducer();
    throw error;
  }
  try {
    await deliver(texture);
  } finally {
    // Delivery failure does not imply that Chromium has released its references.
    // Only the import callback may return the native producer's slot after import.
    texture.release();
  }
}
