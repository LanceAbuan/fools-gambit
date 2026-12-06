import { api, type ApiClient } from '../api/client';
import { metricsSchema, type MetricsSnapshot } from '../api/schemas';
import { createBoundStore } from './createBoundStore';

export type MetricsStatus = 'idle' | 'loading' | 'ready' | 'error';

export interface MetricsState {
  snapshot: MetricsSnapshot | null;
  status: MetricsStatus;
  error: string | null;
  lastUpdatedAt: number | null;
  refresh: () => Promise<MetricsSnapshot | null>;
  ingest: (payload: unknown) => boolean;
  reset: () => void;
}

const initial = {
  snapshot: null,
  status: 'idle' as MetricsStatus,
  error: null,
  lastUpdatedAt: null,
};

export function createMetricsStore(client: ApiClient = api) {
  return createBoundStore<MetricsState>((set) => ({
    ...initial,
    refresh: async () => {
      set({ status: 'loading', error: null });
      try {
        const snapshot = await client.getMetrics();
        set({ snapshot, status: 'ready', lastUpdatedAt: Date.now() });
        return snapshot;
      } catch (error) {
        set({
          status: 'error',
          error: error instanceof Error ? error.message : 'metrics unavailable',
        });
        return null;
      }
    },
    ingest: (payload) => {
      const parsed = metricsSchema.safeParse(payload);
      if (!parsed.success) return false;
      set({ snapshot: parsed.data, status: 'ready', error: null, lastUpdatedAt: Date.now() });
      return true;
    },
    reset: () => set({ ...initial }),
  }));
}

const defaultMetrics = createMetricsStore();
export const metricsStore = defaultMetrics.store;
export const useMetricsStore = defaultMetrics.useStore;