import { useCallback, useEffect } from 'react';
import { useMetricsStore } from '../../lib/stores/metrics';
import { useWatchStore } from '../../lib/stores/watch';
import { socket } from '../../lib/ws';
import { useBoundedJournal } from '../watch/journal';

const REST_REFRESH_MS = 30_000;
const JOURNAL_LIMIT = 120;

export function useTrainingFeed() {
  const snapshot = useMetricsStore((state) => state.snapshot);
  const status = useMetricsStore((state) => state.status);
  const error = useMetricsStore((state) => state.error);
  const lastUpdatedAt = useMetricsStore((state) => state.lastUpdatedAt);
  const refreshMetrics = useMetricsStore((state) => state.refresh);
  const connection = useWatchStore((state) => state.connection);
  const logs = useWatchStore((state) => state.logs);
  const journal = useBoundedJournal(logs, JOURNAL_LIMIT);

  const refresh = useCallback(async () => {
    await refreshMetrics();
  }, [refreshMetrics]);

  useEffect(() => {
    socket.subscribe('train');
    socket.start();
    return () => socket.unsubscribe('train');
  }, []);

  useEffect(() => {
    void refresh();
    const timer = setInterval(() => void refresh(), REST_REFRESH_MS);
    return () => clearInterval(timer);
  }, [refresh]);

  return {
    snapshot,
    status,
    error,
    lastUpdatedAt,
    connection,
    journal,
    refresh,
    journalLimit: JOURNAL_LIMIT,
  };
}

export type TrainingFeed = ReturnType<typeof useTrainingFeed>;