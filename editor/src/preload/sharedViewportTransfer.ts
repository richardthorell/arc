import type { SharedTextureImportedSubtle, SharedTextureSubtle, SharedTextureTransfer } from 'electron';
import type { SharedViewportTransferAck } from '../common/sharedViewportTransfer';

export function receiveSharedViewportTexture(
  id: string,
  transfer: SharedTextureTransfer,
  api: Pick<SharedTextureSubtle, 'finishTransferSharedTexture'>,
  acknowledge: (ack: SharedViewportTransferAck) => void,
  present: (texture: SharedTextureImportedSubtle) => void,
): void {
  let imported: SharedTextureImportedSubtle | undefined;
  let error: string | undefined;
  try {
    imported = api.finishTransferSharedTexture(transfer);
    acknowledge({ id, phase: 'acquired', token: imported.getFrameCreationSyncToken() });
    present(imported);
  } catch (cause) {
    error = cause instanceof Error ? cause.message : String(cause);
  } finally {
    const released = () => acknowledge({ id, phase: 'released', ...(error ? { error } : {}) });
    // Closing a VideoFrame only drops the JS reference. Wait for Chromium's
    // release callback before returning the native producer's texture slot.
    if (imported) imported.release(released);
    else released();
  }
}
