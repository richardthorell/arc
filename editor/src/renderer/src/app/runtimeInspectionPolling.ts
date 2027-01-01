/** Refresh owns error presentation. Leave a full interval after either outcome
 * so large runtime snapshots cannot accumulate overlapping host queries.
 */
export function startRuntimeInspectionPolling(refresh: () => Promise<void>, intervalMs = 250): () => void {
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const schedule = () => {
    if (!stopped) timer = setTimeout(poll, intervalMs);
  };
  const poll = () => {
    void refresh().then(schedule, schedule);
  };
  poll();
  return () => {
    stopped = true;
    if (timer !== undefined) clearTimeout(timer);
  };
}
