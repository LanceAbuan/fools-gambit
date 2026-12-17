import { useCallback, useEffect, useRef, useState } from 'react';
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
  const checkpointSeq = useRef(0);
  const arenaSeq = useRef(0);

  const loadCheckpoints = useCallback(async () => {
    const seq = ++checkpointSeq.current;
    setCheckpoints((current) => ({ ...current, status: 'loading', error: null }));
    try {
      const response = await api.getCheckpoints();
      if (seq !== checkpointSeq.current) return;
      setCheckpoints({ data: response.checkpoints, status: 'ready', error: null });
    } catch (error) {
      if (seq !== checkpointSeq.current) return;
      setCheckpoints((current) => ({ ...current, status: 'error', error: errorMessage(error) }));
    }
  }, []);

  const loadArena = useCallback(async () => {
    const seq = ++arenaSeq.current;
    setArena((current) => ({ ...current, status: 'loading', error: null }));
    try {
      const response = await api.getGames({ kind: 'arena', limit: 20 });
      if (seq !== arenaSeq.current) return;
      setArena({ data: response.games, status: 'ready', error: null });
    } catch (error) {
      if (seq !== arenaSeq.current) return;
      setArena((current) => ({ ...current, status: 'error', error: errorMessage(error) }));
    }
  }, []);

  useEffect(() => {
    void loadCheckpoints();
    void loadArena();
  }, [loadCheckpoints, loadArena, refreshKey]);

  // Telemetry may not carry every artifact change (e.g. a checkpoint file
  // added without a new arena timestamp/champion): keep resources fresh on a
  // bounded cadence while the Training page is mounted.
  useEffect(() => {
    const timer = window.setInterval(() => {
      void loadCheckpoints();
      void loadArena();
    }, 60_000);
    return () => window.clearInterval(timer);
  }, [loadCheckpoints, loadArena]);

  return { checkpoints, arena, refreshCheckpoints: loadCheckpoints, refreshArena: loadArena };
}