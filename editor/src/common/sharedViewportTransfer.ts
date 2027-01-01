export const sharedViewportTransferChannel = 'viewport:sharedTextureTransfer';
export const sharedViewportTransferAckChannel = 'viewport:sharedTextureTransferAck';

export type SharedViewportMetadata = {
  viewportId: string;
  frameId: number;
  generation: number;
  width: number;
  height: number;
};

export type SharedViewportTransferAck =
  | { id: string; phase: 'acquired'; token: Electron.SharedTextureSyncToken }
  | { id: string; phase: 'released'; error?: string };
