import { z } from 'zod';
import { api, type ApiClient } from '../api/client';
import { gameStateSchema, type GameState, type MoveRequest, type NewGameRequest } from '../api/schemas';
import { createBoundStore } from './createBoundStore';
import { sessionStore } from './session';

export type PlayStatus = 'idle' | 'loading' | 'playing' | 'submitting' | 'error';

export interface PlayState {
  gameId: string | null;
  game: GameState | null;
  status: PlayStatus;
  error: string | null;
  errorSeq: number;
  newGame: (input: NewGameRequest) => Promise<GameState | null>;
  loadGame: (gameId: string) => Promise<GameState | null>;
  syncGame: (gameId: string) => Promise<boolean>;
  move: (input: MoveRequest) => Promise<boolean>;
  undo: () => Promise<boolean>;
  resign: () => Promise<boolean>;
  applyRemoteState: (payload: unknown) => boolean;
  applyPosition: (payload: unknown) => boolean;
  reportError: (message: string | null) => void;
  reset: () => void;
}

const positionSchema = z
  .object({
    fen: z.string().min(1),
    last_move: z.string().nullable(),
    move_number: z.number().optional(),
  })
  .passthrough();

const initial = {
  gameId: null,
  game: null,
  status: 'idle' as PlayStatus,
  error: null,
  errorSeq: 0,
};

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'request failed';
}

function tokenFor(gameId: string | null): string | null {
  const session = sessionStore.getState();
  return session.gameId === gameId ? session.playToken : null;
}

export function createPlayStore(client: ApiClient = api) {
  // Monotonic generations discard stale async responses when a newer game
  // load/create/reset supersedes an older request (or overlapping mutations).
  let generation = 0;
  let operationSeq = 0;

  return createBoundStore<PlayState>((set, get) => ({
    ...initial,
    newGame: async (input) => {
      const gen = ++generation;
      const op = ++operationSeq;
      set({ status: 'loading', error: null });
      try {
        const created = await client.newGame(input);
        if (gen !== generation) return null;
        const token = created.play_token ?? null;
        const game = await client.getGameState(created.game_id, token);
        if (gen !== generation) return null;
        // Publish game state first, then the matching session capability, so
        // useLiveGame never sees a mismatched (session, game) pair and issues a
        // duplicate load on a fresh game.
        set({ gameId: created.game_id, game, status: 'playing', error: null });
        sessionStore.getState().setSession({
          gameId: created.game_id,
          playToken: token,
          orientation: created.orientation,
          opponent: input.opponent,
          strength: input.strength,
        });
        return game;
      } catch (error) {
        if (gen !== generation) return null;
        set((state) => ({
          status: 'error',
          error: errorMessage(error),
          errorSeq: state.errorSeq + 1,
        }));
        return null;
      }
    },
    loadGame: async (gameId) => {
      const gen = ++generation;
      ++operationSeq;
      set({ status: 'loading', error: null });
      try {
        const game = await client.getGameState(gameId, tokenFor(gameId));
        if (gen !== generation) return null;
        set({ gameId, game, status: 'playing', error: null });
        return game;
      } catch (error) {
        if (gen !== generation) return null;
        set((state) => ({
          status: 'error',
          error: errorMessage(error),
          errorSeq: state.errorSeq + 1,
        }));
        return null;
      }
    },
    syncGame: async (gameId) => {
      if (get().gameId !== gameId) return false;
      const gen = generation;
      const op = operationSeq;
      try {
        const game = await client.getGameState(gameId, tokenFor(gameId));
        const current = get();
        if (gen !== generation || op !== operationSeq || current.gameId !== gameId) {
          return false;
        }
        set({
          game,
          status:
            current.status === 'loading' || current.status === 'submitting'
              ? current.status
              : 'playing',
          error: null,
        });
        return true;
      } catch {
        // Position-frame refresh is best-effort; keep the current board.
        return false;
      }
    },
    move: async (input) => {
      const state = get();
      const { gameId } = state;
      if (!gameId || state.status === 'loading' || state.status === 'submitting') return false;
      const gen = generation;
      const op = ++operationSeq;
      set({ status: 'submitting', error: null });
      try {
        const game = await client.move(gameId, input, tokenFor(gameId));
        if (gen !== generation || op !== operationSeq || get().gameId !== gameId) return false;
        set({ game, status: 'playing', error: null });
        return true;
      } catch (error) {
        if (gen !== generation || op !== operationSeq || get().gameId !== gameId) return false;
        set((state) => ({
          status: 'error',
          error: errorMessage(error),
          errorSeq: state.errorSeq + 1,
        }));
        return false;
      }
    },
    undo: async () => {
      const state = get();
      const { gameId } = state;
      if (!gameId || state.status === 'loading' || state.status === 'submitting') return false;
      const gen = generation;
      const op = ++operationSeq;
      set({ status: 'submitting', error: null });
      try {
        const game = await client.undo(gameId, tokenFor(gameId));
        if (gen !== generation || op !== operationSeq || get().gameId !== gameId) return false;
        set({ game, status: 'playing', error: null });
        return true;
      } catch (error) {
        if (gen !== generation || op !== operationSeq || get().gameId !== gameId) return false;
        set((state) => ({
          status: 'error',
          error: errorMessage(error),
          errorSeq: state.errorSeq + 1,
        }));
        return false;
      }
    },
    resign: async () => {
      const state = get();
      const { gameId } = state;
      if (!gameId || state.status === 'loading' || state.status === 'submitting') return false;
      const gen = generation;
      const op = ++operationSeq;
      set({ status: 'submitting', error: null });
      try {
        const game = await client.resign(gameId, tokenFor(gameId));
        if (gen !== generation || op !== operationSeq || get().gameId !== gameId) return false;
        set({ game, status: 'playing', error: null });
        return true;
      } catch (error) {
        if (gen !== generation || op !== operationSeq || get().gameId !== gameId) return false;
        set((state) => ({
          status: 'error',
          error: errorMessage(error),
          errorSeq: state.errorSeq + 1,
        }));
        return false;
      }
    },
    applyRemoteState: (payload) => {
      const parsed = gameStateSchema.safeParse(payload);
      if (!parsed.success) return false;
      const current = get().gameId;
      if (current !== null && parsed.data.game_id !== current) return false;
      const currentStatus = get().status;
      const status =
        currentStatus === 'loading' || currentStatus === 'submitting'
          ? currentStatus
          : 'playing';
      set({ gameId: parsed.data.game_id, game: parsed.data, status, error: null });
      return true;
    },
    applyPosition: (payload) => {
      const parsed = positionSchema.safeParse(payload);
      const game = get().game;
      if (!parsed.success || !game) return false;
      set((state) => ({
        game: { ...game, fen: parsed.data.fen, last_move: parsed.data.last_move },
        status:
          state.status === 'loading' || state.status === 'submitting'
            ? state.status
            : 'playing',
      }));
      return true;
    },
    reportError: (message) => {
      set((state) => ({
        error: message,
        errorSeq: message ? state.errorSeq + 1 : state.errorSeq,
        status: message && state.status === 'loading' ? 'error' : state.status,
      }));
    },
    reset: () => {
      generation += 1;
      operationSeq += 1;
      sessionStore.getState().clearSession();
      set({ ...initial });
    },
  }));
}

const defaultPlay = createPlayStore();
export const playStore = defaultPlay.store;
export const usePlayStore = defaultPlay.useStore;