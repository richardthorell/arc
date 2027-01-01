import type { WebFrameMain, SharedTextureImported } from 'electron';
import { randomUUID } from 'node:crypto';
import { sharedViewportTransferChannel, type SharedViewportMetadata } from '../common/sharedViewportTransfer';

type TargetFrame = Pick<WebFrameMain, 'isDestroyed' | 'send'>;
type PendingTransfer = {
  frame: TargetFrame;
  texture: SharedTextureImported;
  acquired: boolean;
  error?: Error;
  complete: (error?: Error) => void;
};

/** Keep the main import alive through the renderer's GPU release callback.
 * A slow renderer applies backpressure, never a deadline that revokes ownership.
 * Only frame destruction can end a transfer without a renderer acknowledgement.
 */
export class SharedViewportTransfers {
  private readonly pending = new Map<string, PendingTransfer>();
  private sweep?: ReturnType<typeof setInterval>;

  deliver(frame: TargetFrame, texture: SharedTextureImported, metadata: SharedViewportMetadata): Promise<void> {
    if (frame.isDestroyed()) return Promise.resolve();
    const id = randomUUID();
    return new Promise<void>((resolve, reject) => {
      this.pending.set(id, {
        frame,
        texture,
        acquired: false,
        complete: (error) => (error ? reject(error) : resolve()),
      });
      try {
        frame.send(sharedViewportTransferChannel, id, texture.subtle.startTransferSharedTexture(), metadata);
        this.sweep ??= setInterval(() => this.releaseDestroyedFrames(), 250);
        this.sweep.unref?.();
      } catch (error) {
        // A synchronous send failure cannot have handed the transfer to a renderer.
        this.finish(id, error instanceof Error ? error : new Error(String(error)));
      }
    });
  }

  acknowledge(frame: TargetFrame | null, raw: unknown): void {
    if (!raw || typeof raw !== 'object' || !('id' in raw) || typeof raw.id !== 'string') return;
    const entry = this.pending.get(raw.id);
    if (!entry || entry.frame !== frame || !('phase' in raw)) return;
    if (raw.phase === 'acquired') {
      if (entry.acquired || !('token' in raw) || !raw.token || typeof raw.token !== 'object') return;
      if (!('syncToken' in raw.token) || typeof raw.token.syncToken !== 'string') return;
      entry.acquired = true;
      try {
        entry.texture.subtle.setReleaseSyncToken({ syncToken: raw.token.syncToken });
      } catch (error) {
        // Keep the source alive until the renderer releases its reference even
        // when applying its creation token fails.
        entry.error = error instanceof Error ? error : new Error(String(error));
      }
    } else if (raw.phase === 'released') {
      const error = 'error' in raw && typeof raw.error === 'string' ? new Error(raw.error) : entry.error;
      if (!entry.acquired && !error) return;
      this.finish(raw.id, error);
    }
  }

  releaseDestroyedFrames(): void {
    for (const [id, entry] of this.pending) {
      if (entry.frame.isDestroyed()) this.finish(id);
    }
  }

  private finish(id: string, error?: Error): void {
    const entry = this.pending.get(id);
    if (!entry) return;
    this.pending.delete(id);
    entry.complete(error);
    if (this.pending.size === 0 && this.sweep) {
      clearInterval(this.sweep);
      this.sweep = undefined;
    }
  }
}
