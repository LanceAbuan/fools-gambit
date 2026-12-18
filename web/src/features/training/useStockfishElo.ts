import { useCallback, useEffect, useRef, useState } from 'react';
import { api, type StockfishElo } from '../../lib/api';

export type StockfishEloStatus = 'loading' | 'ready' | 'error';

const REFRESH_MS = 60_000;

export function useStockfishElo(refreshKey: unknown) {
  const [data, setData] = useState<StockfishElo | null>(null);
  const [status, setStatus] = useState<StockfishEloStatus>('loading');
  const [error, setError] = useState<string | null>(null);
  const seq = useRef(0);

  const refresh = useCallback(async () => {
    const current = ++seq.current;
    setStatus((previous) => (previous === 'ready' ? previous : 'loading'));
    try {
      const result = await api.getStockfishElo();
      if (current !== seq.current) return;
      setData(result);
      setStatus('ready');
      setError(null);
    } catch (reason) {
      if (current !== seq.current) return;
      setError(reason instanceof Error ? reason.message : 'request failed');
      setStatus('error');
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh, refreshKey]);

  useEffect(() => {
    const timer = window.setInterval(() => void refresh(), REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [refresh]);

  return { data, status, error, refresh };
}
