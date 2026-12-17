import { metricsSchema, type MetricsSnapshot } from '../api/schemas';
import {
  gameEndPayloadSchema,
  livePayloadSchema,
  lobbyPayloadSchema,
  logPayloadSchema,
  type LobbyGame,
} from '../live/schemas';
import { initialLiveRunState, liveRunReducer, type LiveRunState } from '../live/runScoped';
import type { SocketState } from '../ws/machine';
import type { ServerMessage } from '../ws/protocol';
import { createBoundStore } from './createBoundStore';

export interface WatchLogLine {
  id: string;
  lineId: string | null;
  level: string;
  message: string;
  replayed: boolean;
  receivedAt: number;
}

export interface WatchState {
  connection: SocketState;
  lobby: LobbyGame[];
  live: LiveRunState;
  logs: WatchLogLine[];
  metrics: MetricsSnapshot | null;
  ingest: (message: ServerMessage) => void;
  setConnection: (state: SocketState) => void;
  clear: () => void;
}

const MAX_LOGS = 200;
let logCounter = 0;

export function createWatchStore() {
  return createBoundStore<WatchState>((set) => ({
    connection: 'idle',
    lobby: [],
    live: initialLiveRunState,
    logs: [],
    metrics: null,
    ingest: (message) => {
      if (message.type === 'lobby') {
        const parsed = lobbyPayloadSchema.safeParse(message.payload);
        if (parsed.success) set({ lobby: parsed.data.active_games });
        return;
      }
      if (message.type === 'live') {
        const parsed = livePayloadSchema.safeParse(message.payload);
        if (parsed.success) {
          set((state) => ({
            live: liveRunReducer(state.live, {
              type: 'live',
              payload: parsed.data,
              // receivedAt is local freshness only; run ordering uses payload.ts.
              receivedAt: Date.now(),
            }),
          }));
        }
        return;
      }
      if (message.type === 'game_end') {
        const parsed = gameEndPayloadSchema.safeParse(message.payload);
        if (parsed.success) {
          set((state) => ({
            live: liveRunReducer(state.live, {
              type: 'game_end',
              payload: parsed.data,
              // receivedAt is local freshness only; run ordering uses payload.ts.
              receivedAt: Date.now(),
            }),
          }));
        }
        return;
      }
      if (message.type === 'log') {
        const parsed = logPayloadSchema.safeParse(message.payload);
        if (parsed.success) {
          logCounter += 1;
          const line: WatchLogLine = {
            id: `log-${logCounter}`,
            lineId: parsed.data.line_id ?? null,
            level: parsed.data.level ?? 'info',
            message: parsed.data.message,
            replayed: parsed.data.replayed ?? false,
            receivedAt: Date.now(),
          };
          set((state) => ({ logs: [...state.logs, line].slice(-MAX_LOGS) }));
        }
        return;
      }
      if (message.type === 'metrics') {
        const parsed = metricsSchema.safeParse(message.payload);
        if (parsed.success) set({ metrics: parsed.data });
      }
    },
    setConnection: (connection) => set({ connection }),
    clear: () => set({ lobby: [], live: initialLiveRunState, logs: [], metrics: null }),
  }));
}

const defaultWatch = createWatchStore();
export const watchStore = defaultWatch.store;
export const useWatchStore = defaultWatch.useStore;
