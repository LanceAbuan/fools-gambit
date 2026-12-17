import { useCallback, useEffect, useRef, useState } from 'react';
import { TimeoutError, api, type Health, type Opponent } from '../../lib/api';

export type BackendStatus = 'checking' | 'online' | 'degraded' | 'offline';
export type UnavailableOpponents = Partial<Record<Opponent, string>>;

// Action-level timeouts (long opponent search, cold NN load) surface as play
// errors but do not prove the backend is unreachable; health checks own
// offline detection. "timed out" therefore stays out of this pattern.
const NETWORK_PATTERN = /unreachable|failed to fetch|network/i;
const STOCKFISH_PATTERN = /stockfish/i;
const MODEL_PATTERN = /no trained model|champion/i;

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error ?? '');
}

/** Honest capability discovery: health checks plus real API failures only. */
export function useBackendAvailability() {
  const [backend, setBackend] = useState<BackendStatus>('checking');
  const [checking, setChecking] = useState(false);
  const [unavailable, setUnavailable] = useState<UnavailableOpponents>({});
  const requestSeq = useRef(0);
  const mounted = useRef(true);

  const checkHealth = useCallback(async (): Promise<Health | null> => {
    const seq = ++requestSeq.current;
    setChecking(true);
    try {
      const health = await api.health({ timeoutMs: 6_000 });
      if (!mounted.current || seq !== requestSeq.current) return null;
      setBackend(health.ok ? 'online' : 'degraded');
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
      if (!mounted.current || seq !== requestSeq.current) return null;
      setBackend('offline');
      return null;
    } finally {
      if (mounted.current && seq === requestSeq.current) setChecking(false);
    }
  }, []);

  useEffect(() => {
    mounted.current = true;
    void checkHealth();
    return () => {
      mounted.current = false;
      requestSeq.current += 1;
    };
  }, [checkHealth]);

  const noteError = useCallback((error: unknown) => {
    if (error instanceof TimeoutError) return;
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

  return { backend, checking, unavailable, checkHealth, noteError };
}
