import type { SharedTextureImported, SharedTextureImportedSubtle, SharedTextureTransfer } from 'electron';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { SharedViewportTransfers } from './sharedViewportTransfer';
import { receiveSharedViewportTexture } from '../preload/sharedViewportTransfer';
import { deliverSharedViewportTexture } from './sharedViewportLifecycle';

const metadata = { viewportId: 'primary', generation: 1, frameId: 2, width: 64, height: 64 };

function fixture() {
  const transfers = new SharedViewportTransfers();
  const target = { isDestroyed: vi.fn(() => false), send: vi.fn() };
  const setToken = vi.fn();
  const producerRelease = vi.fn();
  const texture = {
    subtle: { startTransferSharedTexture: vi.fn(() => ({ transfer: 'opaque' })), setReleaseSyncToken: setToken },
    release: vi.fn(),
  } as unknown as SharedTextureImported;
  let releaseMain!: () => void;
  vi.mocked(texture.release).mockImplementation(() => {
    releaseMain = producerRelease;
  });
  const done = deliverSharedViewportTexture(
    () => texture,
    (imported) => transfers.deliver(target, imported, metadata),
    producerRelease,
  );
  const id = () => target.send.mock.calls[0][1] as string;
  const ack = (value: unknown) => transfers.acknowledge(target, value);
  return { transfers, target, texture, setToken, producerRelease, done, id, ack, releaseMain: () => releaseMain() };
}

describe('shared viewport transfer protocol', () => {
  afterEach(() => vi.useRealTimers());

  it('keeps ownership through a renderer stall longer than Electron high-level transfer timeout', async () => {
    vi.useFakeTimers();
    const f = fixture();
    await vi.advanceTimersByTimeAsync(5000);
    expect(f.texture.release).not.toHaveBeenCalled();
    expect(f.producerRelease).not.toHaveBeenCalled();
    f.ack({ id: f.id(), phase: 'acquired', token: { syncToken: 'creation' } });
    expect(f.setToken).toHaveBeenCalledWith({ syncToken: 'creation' });
    await vi.advanceTimersByTimeAsync(5000);
    expect(f.texture.release).not.toHaveBeenCalled();
    f.ack({ id: f.id(), phase: 'released' });
    await f.done;
    expect(f.texture.release).toHaveBeenCalledTimes(1);
    expect(f.producerRelease).not.toHaveBeenCalled();
    f.releaseMain();
    expect(f.producerRelease).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('ignores another renderer, malformed messages and duplicate or stale acknowledgements', async () => {
    const f = fixture();
    const acquired = { id: f.id(), phase: 'acquired', token: { syncToken: 'creation' } };
    f.transfers.acknowledge({ ...f.target }, acquired);
    f.ack(null);
    f.ack({ ...acquired, token: {} });
    f.ack({ id: f.id(), phase: 'released' });
    expect(f.setToken).not.toHaveBeenCalled();
    expect(f.texture.release).not.toHaveBeenCalled();
    f.ack(acquired);
    f.ack(acquired);
    f.ack({ id: f.id(), phase: 'released' });
    await f.done;
    f.ack({ id: f.id(), phase: 'released' });
    expect(f.texture.release).toHaveBeenCalledTimes(1);
    expect(f.setToken).toHaveBeenCalledTimes(1);
  });

  it.each([false, true])('settles a destroyed frame, acquired=%s, without waiting forever', async (acquired) => {
    vi.useFakeTimers();
    const f = fixture();
    if (acquired) f.ack({ id: f.id(), phase: 'acquired', token: { syncToken: 'creation' } });
    f.target.isDestroyed.mockReturnValue(true);
    await vi.advanceTimersByTimeAsync(250);
    await f.done;
    expect(f.texture.release).toHaveBeenCalledTimes(1);
    expect(f.producerRelease).not.toHaveBeenCalled();
    f.releaseMain();
    expect(f.producerRelease).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('retains ownership on token failure until the renderer release', async () => {
    const f = fixture();
    f.setToken.mockImplementation(() => {
      throw new Error('invalid token');
    });
    f.ack({ id: f.id(), phase: 'acquired', token: { syncToken: 'bad' } });
    expect(f.texture.release).not.toHaveBeenCalled();
    const rejected = expect(f.done).rejects.toThrow('invalid token');
    f.ack({ id: f.id(), phase: 'released' });
    await rejected;
    expect(f.texture.release).toHaveBeenCalledTimes(1);
  });

  it.each([false, true])('waits for renderer GPU release after presentation, failed=%s', async (failed) => {
    const f = fixture();
    let gpuReleased!: () => void;
    const receiver = {
      getFrameCreationSyncToken: () => ({ syncToken: 'creation' }),
      release: (callback: () => void) => {
        gpuReleased = callback;
      },
    } as SharedTextureImportedSubtle;
    const present = vi.fn(() => {
      if (failed) throw new Error('canvas draw failed');
    });
    receiveSharedViewportTexture(
      f.id(),
      {} as SharedTextureTransfer,
      { finishTransferSharedTexture: () => receiver },
      f.ack,
      present,
    );
    expect(present).toHaveBeenCalledWith(receiver);
    expect(f.setToken).toHaveBeenCalledTimes(1);
    expect(f.texture.release).not.toHaveBeenCalled();
    const done = failed ? expect(f.done).rejects.toThrow('canvas draw failed') : f.done;
    gpuReleased();
    await done;
    expect(f.texture.release).toHaveBeenCalledTimes(1);
  });

  it('settles renderer import failure without fabricating an acquired reference', async () => {
    const f = fixture();
    const rejected = expect(f.done).rejects.toThrow('import failed');
    const present = vi.fn();
    receiveSharedViewportTexture(
      f.id(),
      {} as SharedTextureTransfer,
      {
        finishTransferSharedTexture: () => {
          throw new Error('import failed');
        },
      },
      f.ack,
      present,
    );
    await rejected;
    expect(present).not.toHaveBeenCalled();
    expect(f.setToken).not.toHaveBeenCalled();
    expect(f.texture.release).toHaveBeenCalledTimes(1);
  });

  it('does not leak a delivery when sending synchronously fails', async () => {
    const transfers = new SharedViewportTransfers();
    const target = {
      isDestroyed: () => false,
      send: () => {
        throw new Error('frame disposed');
      },
    };
    const texture = {
      subtle: { startTransferSharedTexture: () => ({}) },
      release: vi.fn(),
    } as unknown as SharedTextureImported;
    await expect(
      deliverSharedViewportTexture(
        () => texture,
        (imported) => transfers.deliver(target, imported, metadata),
        vi.fn(),
      ),
    ).rejects.toThrow('frame disposed');
    expect(texture.release).toHaveBeenCalledTimes(1);
  });
});
