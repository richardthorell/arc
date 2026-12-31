import { afterEach, describe, expect, it, vi } from 'vitest';
import { forgetWindowViewportEntries, settleSharedViewportOperations } from './sharedViewportLifecycle';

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
