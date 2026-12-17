import { useCallback, useEffect, useRef, useState } from 'react';
import { api, type Health, type MetricsSnapshot } from '../../lib/api';
import { isFreshActiveSlot, liveRunReducer } from '../../lib/live';
import { useMetricsStore, type MetricsStatus } from '../../lib/stores/metrics';
import { useSessionStore } from '../../lib/stores/session';
import { useWatchStore, watchStore } from '../../lib/stores/watch';
import { socket, type SocketState } from '../../lib/ws';

export type HealthState = 'checking' | 'online' | 'degraded' | 'offline';

export interface HomeTelemetry {
  health: Health | null;
  healthState: HealthState;
  healthError: string | null;
  healthCheckedAt: number | null;
  checkHealth: () => Promise<void>;
  metrics: MetricsSnapshot | null;
  metricsStatus: MetricsStatus;
  metricsError: string | null;
  metricsUpdatedAt: number | null;
  refreshMetrics: () => Promise<MetricsSnapshot | null>;
  socketState: SocketState;
  activeLobbyGames: number;
  activeLiveGames: number;
  runId: string | null;
  latestLogMessage: string | null;
}

const POLL_MS = 30_000;

export function useHomeTelemetry(): HomeTelemetry {
  const [health, setHealth] = useState<Health | null>(null);
  const [healthState, setHealthState] = useState<HealthState>('checking');
  const [healthError, setHealthError] = useState<string | null>(null);
  const [healthCheckedAt, setHealthCheckedAt] = useState<number | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const mounted = useRef(false);
  const healthSeq = useRef(0);

  const metrics = useMetricsStore((state) => state.snapshot);
  const metricsStatus = useMetricsStore((state) => state.status);
  const metricsError = useMetricsStore((state) => state.error);
  const metricsUpdatedAt = useMetricsStore((state) => state.lastUpdatedAt);
  const refreshMetrics = useMetricsStore((state) => state.refresh);
  const socketState = useSessionStore((state) => state.socketState);
  const activeLobbyGames = useWatchStore((state) => state.lobby.length);
  const liveActiveCount = useWatchStore((state) => {
    let count = 0;
    for (const slot of Object.values(state.live.slots)) {
      if (isFreshActiveSlot(slot, now)) count += 1;
    }
    return count;
  });
  const activeLiveGames = socketState === 'open' ? liveActiveCount : 0;
  const runId = useWatchStore((state) =>
    state.live.runId && state.live.runId.trim().length > 0 ? state.live.runId : null,
  );
  const latestLogMessage = useWatchStore(
    (state) => state.logs[state.logs.length - 1]?.message ?? null,
  );

  const checkHealth = useCallback(async () => {
    const seq = ++healthSeq.current;
    setHealthState('checking');
    try {
      const result = await api.health({ timeoutMs: 6_000 });
      if (!mounted.current || seq !== healthSeq.current) return;
      setHealth(result);
      setHealthState(result.ok ? 'online' : 'degraded');
      setHealthError(null);
    } catch (error) {
      if (!mounted.current || seq !== healthSeq.current) return;
      setHealth(null);
      setHealthState('offline');
      setHealthError(error instanceof Error ? error.message : 'Health check failed');
    } finally {
      if (mounted.current && seq === healthSeq.current) setHealthCheckedAt(Date.now());
    }
  }, []);

  useEffect(() => {
    mounted.current = true;
    void checkHealth();
    void refreshMetrics();
    const healthTimer = window.setInterval(() => void checkHealth(), POLL_MS);
    const metricsTimer = window.setInterval(() => void refreshMetrics(), POLL_MS);
    const clockTimer = window.setInterval(() => setNow(Date.now()), 15_000);
    return () => {
      mounted.current = false;
      window.clearInterval(healthTimer);
      window.clearInterval(metricsTimer);
      window.clearInterval(clockTimer);
    };
  }, [checkHealth, refreshMetrics]);

  useEffect(() => {
    if (socketState === 'open') return;
    watchStore.setState((state) => ({
      live: liveRunReducer(state.live, { type: 'reset' }),
      lobby: [],
    }));
  }, [socketState]);

  useEffect(() => {
    socket.start();
    socket.subscribe('train');
    socket.subscribe('lobby');
    return () => {
      socket.unsubscribe('train');
      socket.unsubscribe('lobby');
      watchStore.getState().clear();
    };
  }, []);

  return {
    health,
    healthState,
    healthError,
    healthCheckedAt,
    checkHealth,
    metrics,
    metricsStatus,
    metricsError,
    metricsUpdatedAt,
    refreshMetrics,
    socketState,
    activeLobbyGames,
    activeLiveGames,
    runId,
    latestLogMessage,
  };
}
