import type { Color, Opponent, Strength } from '../api/schemas';
import type { SocketState } from '../ws/machine';
import { createBoundStore } from './createBoundStore';

export interface SessionIdentity {
  gameId: string;
  playToken: string | null;
  orientation: Color;
  opponent: Opponent;
  strength: Strength;
}

export interface SessionState {
  gameId: string | null;
  /** Memory only. Never written to localStorage, sessionStorage, or logs. */
  playToken: string | null;
  orientation: Color;
  opponent: Opponent;
  strength: Strength;
  socketState: SocketState;
  setSession: (identity: SessionIdentity) => void;
  setPlayToken: (token: string | null) => void;
  setSocketState: (state: SocketState) => void;
  clearSession: () => void;
}

const defaults = {
  gameId: null,
  playToken: null,
  orientation: 'white' as Color,
  opponent: 'fool' as Opponent,
  strength: 'curious' as Strength,
  socketState: 'idle' as SocketState,
};

const { store, useStore } = createBoundStore<SessionState>((set) => ({
  ...defaults,
  setSession: (identity) => set({ ...identity }),
  setPlayToken: (playToken) => set({ playToken }),
  setSocketState: (socketState) => set({ socketState }),
  clearSession: () => set((state) => ({ ...defaults, socketState: state.socketState })),
}));

export const sessionStore = store;
export const useSessionStore = useStore;