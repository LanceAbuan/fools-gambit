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
  autoRetryLoad: (gameId: string) => Promise<GameState | null>;
  syncGame: (gameId: string) => Promise<boolean>;
  move: (input: MoveRequest) => Promise<boolean>;
  undo: () => Promise<boolean>;
  resign: () => Promise<boolean>;
  applyRemoteState: (payload: unknown) => boolean;
  applyPosition: (payload: unknown) => boolean;
  reportError: (message: string | null) => void;
  dismissError: () => void;
  reset: () => void;
}

const GAME_STATE_TIMEOUT_MS = 10_000;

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
  // Separate read-refresh sequencing and authoritative-state revision so an
  // older sync response can never overwrite a newer sync, mutation, or WS frame.
  let syncSeq = 0;
  let stateRevision = 0;
  // Identity currently targeted by loadGame (null while newGame's POST is in
  // flight, when a previous game may still be loaded) and the last game id
  // that spent its automatic error retry.
  let loadTargetId: string | null = null;
  let autoRetriedGameId: string | null = null;
  // In-flight create/load tracking is independent of `status`: a WS error can
  // arrive while the POST/GET is pending, so guards must still block
  // duplicate requests and automatic retries without consuming the retry.
  let pendingCreates = 0;
  let pendingLoads = 0;

  return createBoundStore<PlayState>((set, get) => ({
    ...initial,
    newGame: async (input) => {
      const current = get();
      if (
        current.status === 'loading' ||
        current.status === 'submitting' ||
        pendingCreates > 0 ||
        pendingLoads > 0
      ) {
        return null;
      }
      const gen = ++generation;
      ++operationSeq;
      loadTargetId = null;
      pendingCreates += 1;
      set({ status: 'loading', error: null });
      try {
        const created = await client.newGame(input);
        if (gen !== generation) return null;
        const token = created.play_token ?? null;
        // Publish the created identity (and clear any previous board) BEFORE
        // the fallible state fetch, so a failed GET cannot orphan the server
        // game or discard its capability token.
        sessionStore.getState().setSession({
          gameId: created.game_id,
          playToken: token,
          orientation: created.orientation,
          opponent: input.opponent,
          strength: input.strength,
        });
        set({
          gameId: created.game_id,
          game: null,
          status: 'loading',
          error: null,
        });
        loadTargetId = created.game_id;
        stateRevision += 1;
        return await get().loadGame(created.game_id);
      } catch (error) {
        if (gen !== generation) return null;
        loadTargetId = null;
        set((state) => ({
          status: 'error',
          error: errorMessage(error),
          errorSeq: state.errorSeq + 1,
        }));
        stateRevision += 1;
        return null;
      } finally {
        pendingCreates -= 1;
      }
    },
    loadGame: async (gameId) => {
      const gen = ++generation;
      ++operationSeq;
      loadTargetId = gameId;
      pendingLoads += 1;
      set({ status: 'loading', error: null });
      const rev = stateRevision;
      try {
        const game = await client.getGameState(gameId, tokenFor(gameId), {
          timeoutMs: GAME_STATE_TIMEOUT_MS,
        });
        if (gen !== generation) return null;
        const current = get();
        if (rev !== stateRevision) {
          // A newer authoritative state/mutation/WS frame landed while this
          // GET was in flight. If it supplied this game, keep that newer state;
          // if no newer state for the target exists (e.g. only an unrelated
          // error/revision bump occurred), apply the fetched snapshot.
          loadTargetId = null;
          if (current.game?.game_id === gameId) {
            if (current.status === 'loading') {
              set({ status: 'playing', error: null });
            }
            return current.game;
          }
          set({ gameId, game, status: 'playing', error: null });
          stateRevision += 1;
          return game;
        }
        loadTargetId = null;
        set({ gameId, game, status: 'playing', error: null });
        stateRevision += 1;
        return game;
      } catch (error) {
        if (gen !== generation) return null;
        loadTargetId = null;
        const current = get();
        if (current.gameId === gameId && current.game?.game_id === gameId) {
          // An authoritative WS state snapshot already supplied this game;
          // a slow/timed-out GET must not replace it with an error banner,
          // but the loading state must not be left stranded.
          if (current.status === 'loading') {
            set({ status: 'playing' });
          }
          return null;
        }
        set((state) => ({
          status: 'error',
          error: errorMessage(error),
          errorSeq: state.errorSeq + 1,
        }));
        stateRevision += 1;
        return null;
      } finally {
        pendingLoads -= 1;
      }
    },
    autoRetryLoad: async (gameId) => {
      if (pendingCreates > 0 || pendingLoads > 0) return null;
      const state = get();
      if (state.status !== 'error') return null;
      if (state.gameId !== null && state.gameId !== gameId) return null;
      if (sessionStore.getState().gameId !== gameId) return null;
      if (autoRetriedGameId === gameId) return null;
      autoRetriedGameId = gameId;
      return get().loadGame(gameId);
    },
    syncGame: async (gameId) => {
      const initial = get();
      if (initial.gameId !== gameId) return false;
      if (initial.status === 'loading' || initial.status === 'submitting') return false;
      const gen = generation;
      const op = operationSeq;
      const rev = stateRevision;
      const request = ++syncSeq;
      try {
        const game = await client.getGameState(gameId, tokenFor(gameId), {
          timeoutMs: GAME_STATE_TIMEOUT_MS,
        });
        const current = get();
        if (
          request !== syncSeq ||
          gen !== generation ||
          op !== operationSeq ||
          rev !== stateRevision ||
          current.gameId !== gameId
        ) {
          return false;
        }
        set({
          game,
          // A successful authoritative resync clears a stale mutation-error
          // status so the board becomes playable from fresh server state.
          status:
            current.status === 'loading' || current.status === 'submitting'
              ? current.status
              : 'playing',
        });
        stateRevision += 1;
        return true;
      } catch {
        // Position-frame refresh is best-effort; keep the current board/error.
        return false;
      }
    },
    move: async (input) => {
      const state = get();
      const { gameId } = state;
      if (!gameId || state.status !== 'playing') return false;
      const gen = generation;
      const op = ++operationSeq;
      set({ status: 'submitting', error: null });
      try {
        const game = await client.move(gameId, input, tokenFor(gameId));
        if (gen !== generation || op !== operationSeq || get().gameId !== gameId) return false;
        set({ game, status: 'playing', error: null });
        stateRevision += 1;
        return true;
      } catch (error) {
        if (gen !== generation || op !== operationSeq || get().gameId !== gameId) return false;
        set((state) => ({
          status: 'error',
          error: errorMessage(error),
          errorSeq: state.errorSeq + 1,
        }));
        stateRevision += 1;
        // Mutation responses are authoritative; after a missed WS frame,
        // timeout, or 409 the local board may be stale. Resync from the server
        // and restore playing on success; otherwise error keeps it locked.
        await get().syncGame(gameId);
        return false;
      }
    },
    undo: async () => {
      const state = get();
      const { gameId } = state;
      if (!gameId || state.status !== 'playing') return false;
      const gen = generation;
      const op = ++operationSeq;
      set({ status: 'submitting', error: null });
      try {
        const game = await client.undo(gameId, tokenFor(gameId));
        if (gen !== generation || op !== operationSeq || get().gameId !== gameId) return false;
        set({ game, status: 'playing', error: null });
        stateRevision += 1;
        return true;
      } catch (error) {
        if (gen !== generation || op !== operationSeq || get().gameId !== gameId) return false;
        set((state) => ({
          status: 'error',
          error: errorMessage(error),
          errorSeq: state.errorSeq + 1,
        }));
        stateRevision += 1;
        // Mutation responses are authoritative; after a missed WS frame,
        // timeout, or 409 the local board may be stale. Resync from the server
        // and restore playing on success; otherwise error keeps it locked.
        await get().syncGame(gameId);
        return false;
      }
    },
    resign: async () => {
      const state = get();
      const { gameId } = state;
      if (!gameId || state.status !== 'playing') return false;
      const gen = generation;
      const op = ++operationSeq;
      set({ status: 'submitting', error: null });
      try {
        const game = await client.resign(gameId, tokenFor(gameId));
        if (gen !== generation || op !== operationSeq || get().gameId !== gameId) return false;
        set({ game, status: 'playing', error: null });
        stateRevision += 1;
        return true;
      } catch (error) {
        if (gen !== generation || op !== operationSeq || get().gameId !== gameId) return false;
        set((state) => ({
          status: 'error',
          error: errorMessage(error),
          errorSeq: state.errorSeq + 1,
        }));
        stateRevision += 1;
        // Mutation responses are authoritative; after a missed WS frame,
        // timeout, or 409 the local board may be stale. Resync from the server
        // and restore playing on success; otherwise error keeps it locked.
        await get().syncGame(gameId);
        return false;
      }
    },
    applyRemoteState: (payload) => {
      const parsed = gameStateSchema.safeParse(payload);
      if (!parsed.success) return false;
      const currentState = get();
      const current = currentState.gameId;
      // While a specific load target is in flight, snapshots for another
      // identity (the old game) must not supersede/invalidate that load.
      if (loadTargetId !== null && parsed.data.game_id !== loadTargetId) {
        return false;
      }
      if (
        current !== null &&
        parsed.data.game_id !== current &&
        parsed.data.game_id !== loadTargetId
      ) {
        return false;
      }
      const currentStatus = currentState.status;
      let status: PlayStatus;
      if (currentStatus === 'submitting') {
        status = 'submitting';
      } else if (currentStatus === 'loading') {
        // Only a snapshot for the identity actually being loaded may
        // supersede loading. While a replacement newGame POST is in flight
        // (loadTargetId null) the previous game's snapshot must not make the
        // old board playable beneath the loading skeleton.
        status =
          loadTargetId !== null && parsed.data.game_id === loadTargetId
            ? 'playing'
            : 'loading';
      } else {
        status = 'playing';
      }
      set({ gameId: parsed.data.game_id, game: parsed.data, status, error: null });
      stateRevision += 1;
      return true;
    },
    applyPosition: (payload) => {
      const parsed = positionSchema.safeParse(payload);
      const state = get();
      const game = state.game;
      if (!parsed.success || !game) return false;
      // A position frame for the game being replaced while a target load is
      // in flight must not bump the revision/override the incoming target.
      if (loadTargetId !== null && state.gameId !== loadTargetId) return false;
      set((current) => ({
        game: { ...game, fen: parsed.data.fen, last_move: parsed.data.last_move },
        status:
          current.status === 'loading' || current.status === 'submitting'
            ? current.status
            : 'playing',
      }));
      stateRevision += 1;
      return true;
    },
    reportError: (message) => {
      // A WS error carries no game state, so it must not invalidate an
      // in-flight authoritative GET via stateRevision; errorSeq drives UI
      // surfacing/dismissal instead. It also must not flip an in-flight
      // create/load to error, which would re-enable Start/Retry and trigger a
      // duplicate request while the authoritative one is still pending.
      set((state) => ({
        error: message,
        errorSeq: message ? state.errorSeq + 1 : state.errorSeq,
        status:
          message &&
          state.status === 'loading' &&
          pendingCreates === 0 &&
          pendingLoads === 0
            ? 'error'
            : state.status,
      }));
    },
    dismissError: () => {
      set({ error: null });
    },
    reset: () => {
      generation += 1;
      operationSeq += 1;
      syncSeq += 1;
      stateRevision += 1;
      loadTargetId = null;
      autoRetriedGameId = null;
      sessionStore.getState().clearSession();
      set({ ...initial });
    },
  }));
}

const defaultPlay = createPlayStore();
export const playStore = defaultPlay.store;
export const usePlayStore = defaultPlay.useStore;
