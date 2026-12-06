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
  newGame: (input: NewGameRequest) => Promise<GameState | null>;
  loadGame: (gameId: string) => Promise<GameState | null>;
  move: (input: MoveRequest) => Promise<boolean>;
  undo: () => Promise<boolean>;
  resign: () => Promise<boolean>;
  applyRemoteState: (payload: unknown) => boolean;
  applyPosition: (payload: unknown) => boolean;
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
};

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'request failed';
}

function tokenFor(gameId: string | null): string | null {
  const session = sessionStore.getState();
  return session.gameId === gameId ? session.playToken : null;
}

export function createPlayStore(client: ApiClient = api) {
  return createBoundStore<PlayState>((set, get) => ({
    ...initial,
    newGame: async (input) => {
      set({ status: 'loading', error: null });
      try {
        const created = await client.newGame(input);
        const token = created.play_token ?? null;
        sessionStore.getState().setSession({
          gameId: created.game_id,
          playToken: token,
          orientation: created.orientation,
          opponent: input.opponent,
          strength: input.strength,
        });
        const game = await client.getGameState(created.game_id, token);
        set({ gameId: created.game_id, game, status: 'playing', error: null });
        return game;
      } catch (error) {
        set({ status: 'error', error: errorMessage(error) });
        return null;
      }
    },
    loadGame: async (gameId) => {
      set({ status: 'loading', error: null });
      try {
        const game = await client.getGameState(gameId, tokenFor(gameId));
        set({ gameId, game, status: 'playing', error: null });
        return game;
      } catch (error) {
        set({ status: 'error', error: errorMessage(error) });
        return null;
      }
    },
    move: async (input) => {
      const { gameId } = get();
      if (!gameId) return false;
      set({ status: 'submitting', error: null });
      try {
        const game = await client.move(gameId, input, tokenFor(gameId));
        set({ game, status: 'playing', error: null });
        return true;
      } catch (error) {
        set({ status: 'error', error: errorMessage(error) });
        return false;
      }
    },
    undo: async () => {
      const { gameId } = get();
      if (!gameId) return false;
      set({ status: 'submitting', error: null });
      try {
        const game = await client.undo(gameId, tokenFor(gameId));
        set({ game, status: 'playing', error: null });
        return true;
      } catch (error) {
        set({ status: 'error', error: errorMessage(error) });
        return false;
      }
    },
    resign: async () => {
      const { gameId } = get();
      if (!gameId) return false;
      set({ status: 'submitting', error: null });
      try {
        const game = await client.resign(gameId, tokenFor(gameId));
        set({ game, status: 'playing', error: null });
        return true;
      } catch (error) {
        set({ status: 'error', error: errorMessage(error) });
        return false;
      }
    },
    applyRemoteState: (payload) => {
      const parsed = gameStateSchema.safeParse(payload);
      if (!parsed.success) return false;
      const current = get().gameId;
      if (current !== null && parsed.data.game_id !== current) return false;
      set({ gameId: parsed.data.game_id, game: parsed.data, status: 'playing', error: null });
      return true;
    },
    applyPosition: (payload) => {
      const parsed = positionSchema.safeParse(payload);
      const game = get().game;
      if (!parsed.success || !game) return false;
      set({
        game: { ...game, fen: parsed.data.fen, last_move: parsed.data.last_move },
        status: 'playing',
      });
      return true;
    },
    reset: () => {
      sessionStore.getState().clearSession();
      set({ ...initial });
    },
  }));
}

const defaultPlay = createPlayStore();
export const playStore = defaultPlay.store;
export const usePlayStore = defaultPlay.useStore;