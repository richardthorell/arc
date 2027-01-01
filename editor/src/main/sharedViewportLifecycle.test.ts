import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  deliverSharedViewportTexture,
  forgetWindowViewportEntries,
  settleSharedViewportOperations,
} from './sharedViewportLifecycle';

describe('shared viewport texture ownership', () => {
  it('retains producer ownership after a failed delivery until Chromium releases every reference', async () => {
    const releaseProducer = vi.fn();
    const releaseImport = vi.fn();
    let allReferencesReleased!: () => void;
    const result = deliverSharedViewportTexture(
      (callback) => {
        allReferencesReleased = callback;
        return { release: releaseImport };
      },
      async () => {
        throw new Error('Renderer frame was disposed during delivery');
      },
      releaseProducer,
    );
    await expect(result).rejects.toThrow('Renderer frame was disposed');
    expect(releaseImport).toHaveBeenCalledTimes(1);
    expect(releaseProducer).not.toHaveBeenCalled();
    allReferencesReleased();
    expect(releaseProducer).toHaveBeenCalledTimes(1);
  });

  it('returns a producer slot immediately when import fails', async () => {
    const releaseProducer = vi.fn();
    const deliver = vi.fn();
    await expect(
      deliverSharedViewportTexture(
        () => {
          throw new Error('Invalid native texture handle');
        },
        deliver,
        releaseProducer,
      ),
    ).rejects.toThrow('Invalid native texture handle');
    expect(deliver).not.toHaveBeenCalled();
    expect(releaseProducer).toHaveBeenCalledTimes(1);
  });

  it('releases the main reference after successful delivery without returning a still-owned producer slot', async () => {
    const releaseProducer = vi.fn();
    const texture = { release: vi.fn() };
    let allReferencesReleased!: () => void;
    const deliver = vi.fn().mockResolvedValue(undefined);
    await deliverSharedViewportTexture(
      (callback) => {
        allReferencesReleased = callback;
        return texture;
      },
      deliver,
      releaseProducer,
    );
    expect(deliver).toHaveBeenCalledWith(texture);
    expect(texture.release).toHaveBeenCalledTimes(1);
    expect(releaseProducer).not.toHaveBeenCalled();
    allReferencesReleased();
    expect(releaseProducer).toHaveBeenCalledTimes(1);
  });
});

describe('shared viewport shutdown cleanup', () => {
  afterEach(() => vi.useRealTimers());

  it('allows shutdown when Chromium never acknowledges a delivered texture, without forcing release', async () => {
    vi.useFakeTimers();
    const release = vi.fn();
    let complete!: () => void;
    const delivery = new Promise<void>((resolve) => {
      complete = resolve;
    }).then(release);
    const result = settleSharedViewportOperations([delivery]);
    await vi.advanceTimersByTimeAsync(250);
    expect(await result).toBe(false);
    expect(release).not.toHaveBeenCalled();
    complete();
    await delivery;
    expect(release).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('drains successful or rejected operations and clears its deadline', async () => {
    vi.useFakeTimers();
    expect(await settleSharedViewportOperations([Promise.resolve(), Promise.reject(new Error('disposed'))])).toBe(true);
    expect(await settleSharedViewportOperations([])).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('forgets only the closed window entries using captured webContents identity', () => {
    const targets = new Map([
      ['closed-a', 11],
      ['closed-b', 11],
      ['other', 12],
    ]);
    const presented = new Set(['closed-a', 'closed-b', 'other']);
    const failures = new Map([
      ['closed-a', 'error'],
      ['other', 'retained'],
    ]);
    const queued = new Map([
      ['closed-b', Promise.resolve()],
      ['other', Promise.resolve()],
    ]);
    forgetWindowViewportEntries(11, targets, [presented, failures, queued]);
    expect([...targets]).toEqual([['other', 12]]);
    expect([...presented]).toEqual(['other']);
    expect([...failures]).toEqual([['other', 'retained']]);
    expect([...queued.keys()]).toEqual(['other']);
    expect(() => forgetWindowViewportEntries(11, targets, [presented, failures, queued])).not.toThrow();
  });
});
