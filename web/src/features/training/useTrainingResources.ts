import { useCallback, useEffect, useState } from 'react';
import { api, type CheckpointEntry, type NormalizedArchiveEntry } from '../../lib/api';

export type ResourceStatus = 'loading' | 'ready' | 'error';

interface ResourceState<T> {
  data: T;
  status: ResourceStatus;
  error: string | null;
}

const errorMessage = (error: unknown) =>
  error instanceof Error ? error.message : 'request failed';

export function useTrainingResources(refreshKey: unknown) {
  const [checkpoints, setCheckpoints] = useState<ResourceState<CheckpointEntry[]>>({
    data: [],
    status: 'loading',
    error: null,
  });
  const [arena, setArena] = useState<ResourceState<NormalizedArchiveEntry[]>>({
    data: [],
    status: 'loading',
    error: null,
  });

  const loadCheckpoints = useCallback(async () => {
    setCheckpoints((current) => ({ ...current, status: 'loading', error: null }));
    try {
      const response = await api.getCheckpoints();
      setCheckpoints({ data: response.checkpoints, status: 'ready', error: null });
    } catch (error) {
      setCheckpoints({ data: [], status: 'error', error: errorMessage(error) });
    }
  }, []);

  const loadArena = useCallback(async () => {
    setArena((current) => ({ ...current, status: 'loading', error: null }));
    try {
      const response = await api.getGames({ kind: 'arena', limit: 20 });
      setArena({ data: response.games, status: 'ready', error: null });
    } catch (error) {
      setArena({ data: [], status: 'error', error: errorMessage(error) });
    }
  }, []);

  useEffect(() => {
    void loadCheckpoints();
    void loadArena();
  }, [loadCheckpoints, loadArena, refreshKey]);

  return { checkpoints, arena, refreshCheckpoints: loadCheckpoints, refreshArena: loadArena };
}