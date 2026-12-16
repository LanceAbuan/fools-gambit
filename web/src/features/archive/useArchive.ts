import { useCallback, useEffect, useState } from 'react';
import { api, type GameKind, type NormalizedArchiveEntry } from '../../lib/api';

export type ArchiveKindFilter = 'all' | GameKind;
export type ArchiveStatus = 'loading' | 'ready' | 'error';

interface ArchiveState {
  rows: NormalizedArchiveEntry[];
  status: ArchiveStatus;
  error: string | null;
}

function entryTimestamp(entry: NormalizedArchiveEntry): number {
  const raw = entry as unknown as Record<string, unknown>;
  for (const key of ['ended_at', 'updated_at', 'started_at', 'created_at', 'ts']) {
    const value = raw[key];
    if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
      return value > 1e12 ? value : value * 1000;
    }
    if (typeof value === 'string' && value.trim() && !Number.isNaN(Date.parse(value))) {
      return Date.parse(value);
    }
  }
  return 0;
}

export function useArchive() {
  const [kind, setKind] = useState<ArchiveKindFilter>('all');
  const [limit, setLimit] = useState(50);
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState<ArchiveState>({ rows: [], status: 'loading', error: null });

  useEffect(() => {
    const controller = new AbortController();
    setState({ rows: [], status: 'loading', error: null });
    const load = async () => {
      if (kind === 'all') {
        // Arena rows live in a separate table/endpoint; the All view merges
        // both sources so it really means every recorded game kind.
        const [games, arena] = await Promise.all([
          api.getGames({ limit }, { signal: controller.signal }),
          api.getGames({ kind: 'arena', limit }, { signal: controller.signal }),
        ]);
        return [...games.games, ...arena.games]
          .sort((a, b) => entryTimestamp(b) - entryTimestamp(a))
          .slice(0, limit);
      }
      const response = await api.getGames({ kind, limit }, { signal: controller.signal });
      return response.games;
    };
    load()
      .then((rows) => {
        if (!controller.signal.aborted) {
          setState({ rows, status: 'ready', error: null });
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