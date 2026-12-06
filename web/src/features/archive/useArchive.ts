import { useCallback, useEffect, useState } from 'react';
import { api, type GameKind, type NormalizedArchiveEntry } from '../../lib/api';

export type ArchiveKindFilter = 'all' | GameKind;
export type ArchiveStatus = 'loading' | 'ready' | 'error';

interface ArchiveState {
  rows: NormalizedArchiveEntry[];
  status: ArchiveStatus;
  error: string | null;
}

export function useArchive() {
  const [kind, setKind] = useState<ArchiveKindFilter>('all');
  const [limit, setLimit] = useState(50);
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState<ArchiveState>({ rows: [], status: 'loading', error: null });

  useEffect(() => {
    const controller = new AbortController();
    setState({ rows: [], status: 'loading', error: null });
    api
      .getGames(
        { ...(kind === 'all' ? {} : { kind }), limit },
        { signal: controller.signal },
      )
      .then((response) => {
        if (!controller.signal.aborted) {
          setState({ rows: response.games, status: 'ready', error: null });
        }
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setState({
          rows: [],
          status: 'error',
          error: error instanceof Error ? error.message : 'archive unavailable',
        });
      });
    return () => controller.abort();
  }, [kind, limit, attempt]);

  const retry = useCallback(() => setAttempt((value) => value + 1), []);
  return { kind, setKind, limit, setLimit, retry, ...state };
}