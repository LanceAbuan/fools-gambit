import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { ApiClient } from '../api/client';
import { createPlayStore } from './play';
import { sessionStore } from './session';

const game = {
  game_id: 'g1',
  fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
  moves: [],
  status: 'active' as const,
  winner: null,
  in_check: false,
  last_move: null,
  reason: null,
};

function makeStore(
  newGameImpl: () => Promise<{
    game_id: string;
    fen: string;
    orientation: 'white';
    play_token: string;
  }>,
  getGameStateImpl: (...args: unknown[]) => Promise<typeof game>,
) {
  const newGame = vi.fn(newGameImpl);
  const getGameState = vi.fn(getGameStateImpl);
  const client = { newGame, getGameState } as unknown as ApiClient;
  return { newGame, getGameState, store: createPlayStore(client).store };
}

describe('play store round-6 recovery', () => {
  beforeEach(() => {
    sessionStore.getState().clearSession();
  });

  it('preserves created identity and error dismissal after a failed state load', async () => {
    const { newGame, getGameState, store } = makeStore(
      async () => ({
        game_id: 'g1',
        fen: game.fen,
        orientation: 'white',
        play_token: 'tok',
      }),
      async () => {
        throw new Error('state unavailable');
      },
    );

    const result = await store.getState().newGame({
      color: 'white',
      opponent: 'fool',
      strength: 'curious',
    });
    expect(result).toBeNull();
    expect(store.getState().gameId).toBe('g1');
    expect(sessionStore.getState().gameId).toBe('g1');
    expect(sessionStore.getState().playToken).toBe('tok');
    expect(store.getState().status).toBe('error');
    expect(store.getState().error).toBe('state unavailable');
    expect(getGameState.mock.calls[0]?.[2]).toEqual({ timeoutMs: 10_000 });
    expect(newGame).toHaveBeenCalledTimes(1);

    store.getState().dismissError();
    expect(store.getState().error).toBeNull();

    getGameState.mockResolvedValueOnce(game);
    await expect(store.getState().loadGame('g1')).resolves.toEqual(game);
    expect(store.getState().status).toBe('playing');
    expect(store.getState().error).toBeNull();
    expect(newGame).toHaveBeenCalledTimes(1);
  });

  it('accepts a matching authoritative snapshot while loading and ignores the late GET failure', async () => {
    let rejectState: (error: Error) => void = () => undefined;
    const { store } = makeStore(
      async () => ({
        game_id: 'g1',
        fen: game.fen,
        orientation: 'white',
        play_token: 'tok',
      }),
      () =>
        new Promise<typeof game>((_resolve, reject) => {
          rejectState = reject;
        }),
    );

    const pending = store.getState().loadGame('g1');
    expect(store.getState().status).toBe('loading');
    expect(store.getState().applyRemoteState(game)).toBe(true);
    expect(store.getState().status).toBe('playing');
    expect(store.getState().game).toEqual(game);

    rejectState(new Error('late failure'));
    await pending;
    expect(store.getState().status).toBe('playing');
    expect(store.getState().error).toBeNull();
  });

  it('ignores a stale loadGame success after a newer authoritative snapshot', async () => {
    let resolveGet: (state: typeof game) => void = () => undefined;
    const newer = { ...game, fen: 'newer', moves: ['e4'], last_move: 'e2e4' };
    const stale = { ...game, fen: 'stale', moves: [] };
    const { store } = makeStore(
      async () => ({
        game_id: 'g1',
        fen: game.fen,
        orientation: 'white',
        play_token: 'tok',
      }),
      () =>
        new Promise<typeof game>((resolve) => {
          resolveGet = resolve;
        }),
    );

    const pending = store.getState().loadGame('g1');
    expect(store.getState().applyRemoteState(newer)).toBe(true);
    expect(store.getState().status).toBe('playing');
    resolveGet(stale);
    await expect(pending).resolves.toEqual(newer);
    expect(store.getState().game).toEqual(newer);
    expect(store.getState().status).toBe('playing');
  });

  it('keeps loading during replacement newGame when previous game snapshots arrive', async () => {
    const g1 = { ...game, game_id: 'g1' };
    const g2 = { ...game, game_id: 'g2' };
    let resolveCreate: (created: {
      game_id: string;
      fen: string;
      orientation: 'white';
      play_token: string;
    }) => void = () => undefined;
    let newGameCalls = 0;
    const { store } = makeStore(
      async () => {
        newGameCalls += 1;
        if (newGameCalls === 1) {
          return {
            game_id: 'g1',
            fen: g1.fen,
            orientation: 'white',
            play_token: 'tok1',
          };
        }
        return new Promise((resolve) => {
          resolveCreate = resolve;
        });
      },
      async (gameId) => (gameId === 'g1' ? g1 : g2),
    );

    await store.getState().newGame({
      color: 'white',
      opponent: 'fool',
      strength: 'curious',
    });
    expect(store.getState().gameId).toBe('g1');
    expect(store.getState().status).toBe('playing');

    const replacing = store.getState().newGame({
      color: 'white',
      opponent: 'fool',
      strength: 'curious',
    });
    expect(store.getState().status).toBe('loading');
    expect(store.getState().applyRemoteState({ ...g1, moves: ['e4'] })).toBe(true);
    expect(store.getState().status).toBe('loading');

    resolveCreate({
      game_id: 'g2',
      fen: g2.fen,
      orientation: 'white',
      play_token: 'tok2',
    });
    await replacing;
    expect(store.getState().gameId).toBe('g2');
    expect(store.getState().status).toBe('playing');
    expect(store.getState().game?.game_id).toBe('g2');
  });

  it('autoRetryLoad fires at most once per game id across remounts', async () => {
    const { getGameState, store } = makeStore(
      async () => ({
        game_id: 'g1',
        fen: game.fen,
        orientation: 'white',
        play_token: 'tok',
      }),
      async () => {
        throw new Error('state unavailable');
      },
    );
    await store.getState().newGame({
      color: 'white',
      opponent: 'fool',
      strength: 'curious',
    });
    expect(getGameState).toHaveBeenCalledTimes(1);
    await store.getState().autoRetryLoad('g1');
    await store.getState().autoRetryLoad('g1');
    expect(getGameState).toHaveBeenCalledTimes(2);
  });

  it('does not recreate the server game when reloading the preserved identity', async () => {
    const { newGame, getGameState, store } = makeStore(
      async () => ({
        game_id: 'g1',
        fen: game.fen,
        orientation: 'white',
        play_token: 'tok',
      }),
      async () => {
        throw new Error('state unavailable');
      },
    );
    await store.getState().newGame({
      color: 'white',
      opponent: 'fool',
      strength: 'curious',
    });
    expect(store.getState().status).toBe('error');
    await store.getState().loadGame('g1');
    expect(newGame).toHaveBeenCalledTimes(1);
    expect(getGameState).toHaveBeenCalledTimes(2);
  });
});
