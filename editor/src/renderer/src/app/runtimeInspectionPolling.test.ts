import { afterEach, describe, expect, it, vi } from 'vitest';
import { startRuntimeInspectionPolling } from './runtimeInspectionPolling';

describe('runtime inspection polling', () => {
  afterEach(() => vi.useRealTimers());

  it('does not queue new snapshots while a large scene query is still pending', async () => {
    vi.useFakeTimers();
    let complete!: () => void;
    const refresh = vi.fn(() => new Promise<void>((resolve) => (complete = resolve)));
    const stop = startRuntimeInspectionPolling(refresh);
    await vi.advanceTimersByTimeAsync(2000);
    expect(refresh).toHaveBeenCalledTimes(1);
    complete();
    await vi.advanceTimersByTimeAsync(249);
    expect(refresh).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(refresh).toHaveBeenCalledTimes(2);
    stop();
    complete();
    await vi.advanceTimersByTimeAsync(2000);
    expect(refresh).toHaveBeenCalledTimes(2);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('cancels the next refresh when Play stops or pauses', async () => {
    vi.useFakeTimers();
    const refresh = vi.fn().mockResolvedValue(undefined);
    const stop = startRuntimeInspectionPolling(refresh);
    await vi.advanceTimersByTimeAsync(100);
    stop();
    await vi.advanceTimersByTimeAsync(1000);
    expect(refresh).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('allows later snapshots after a failed query without overlapping retries', async () => {
    vi.useFakeTimers();
    const refresh = vi.fn().mockRejectedValueOnce(new Error('Host unavailable')).mockResolvedValue(undefined);
    const stop = startRuntimeInspectionPolling(refresh);
    await vi.advanceTimersByTimeAsync(250);
    expect(refresh).toHaveBeenCalledTimes(2);
    stop();
  });
});
