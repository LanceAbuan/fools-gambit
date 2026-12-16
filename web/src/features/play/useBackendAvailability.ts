import { useCallback, useEffect, useState } from 'react';
import { api, type Health, type Opponent } from '../../lib/api';

export type BackendStatus = 'checking' | 'online' | 'offline';
export type UnavailableOpponents = Partial<Record<Opponent, string>>;

const NETWORK_PATTERN = /unreachable|timed out|failed to fetch|network/i;
const STOCKFISH_PATTERN = /stockfish/i;
const MODEL_PATTERN = /no trained model|champion/i;

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error ?? '');
}

/** Honest capability discovery: health checks plus real API failures only. */
export function useBackendAvailability() {
  const [backend, setBackend] = useState<BackendStatus>('checking');
  const [unavailable, setUnavailable] = useState<UnavailableOpponents>({});

  const checkHealth = useCallback(async (): Promise<Health | null> => {
    setBackend('checking');
    try {
      const health = await api.health();
      setBackend('online');
      setUnavailable((current) => {
        const next = { ...current };
        if (health.checks.champion) {
          delete next.nn;
        } else {
          next.nn = current.nn ?? 'No trained champion is available on this server.';
        }
        if (health.checks.stockfish === true) {
          delete next.stockfish;
        } else if (health.checks.stockfish === false) {
          next.stockfish = current.stockfish ?? 'Stockfish is not installed or unavailable on this server.';
        }
        return next;
      });
      return health;
    } catch {
      setBackend('offline');
      return null;
    }
  }, []);

  useEffect(() => {
    void checkHealth();
  }, [checkHealth]);

  const noteError = useCallback((error: unknown) => {
    const message = errorMessage(error);
    if (NETWORK_PATTERN.test(message)) setBackend('offline');
    if (STOCKFISH_PATTERN.test(message) && /not found|unavailable|503/i.test(message)) {
      setUnavailable((current) => ({
        ...current,
        stockfish: 'Stockfish is not installed or unavailable on this server.',
      }));
    } else if (MODEL_PATTERN.test(message)) {
      setUnavailable((current) => ({
        ...current,
        nn: 'No trained champion is available on this server.',
      }));
    }
  }, []);

  return { backend, unavailable, checkHealth, noteError };
}