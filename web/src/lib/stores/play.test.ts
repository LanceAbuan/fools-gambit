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

  it('a WS error during loading does not discard the authoritative GET or flip status', async () => {
    let resolveGet: (state: typeof game) => void = () => undefined;
    const { getGameState, store } = makeStore(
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
    sessionStore.getState().setSession({
      gameId: 'g1',
      playToken: 'tok',
      orientation: 'white',
      opponent: 'fool',
      strength: 'curious',
    });
    const pending = store.getState().loadGame('g1');
    store.getState().reportError('subscription rejected');
    expect(store.getState().status).toBe('loading');
    expect(store.getState().error).toBe('subscription rejected');
    await expect(store.getState().autoRetryLoad('g1')).resolves.toBeNull();
    expect(getGameState).toHaveBeenCalledTimes(1);
    resolveGet(game);
    await expect(pending).resolves.toEqual(game);
    expect(store.getState().game).toEqual(game);
    expect(store.getState().status).toBe('playing');
    expect(store.getState().error).toBeNull();
  });

  it('does not consume the automatic retry while the first load is still pending', async () => {
    let rejectFirst: (error: Error) => void = () => undefined;
    const getGameState = vi
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise<typeof game>((_resolve, reject) => {
            rejectFirst = reject;
          }),
      )
      .mockResolvedValueOnce(game);
    const newGame = vi.fn(async () => ({
      game_id: 'g1',
      fen: game.fen,
      orientation: 'white' as const,
      play_token: 'tok',
    }));
    const store = createPlayStore({ newGame, getGameState } as unknown as ApiClient).store;
    sessionStore.getState().setSession({
      gameId: 'g1',
      playToken: 'tok',
      orientation: 'white',
      opponent: 'fool',
      strength: 'curious',
    });
    const pending = store.getState().loadGame('g1');
    store.getState().reportError('subscription rejected');
    expect(store.getState().status).toBe('loading');
    await expect(store.getState().autoRetryLoad('g1')).resolves.toBeNull();
    expect(getGameState).toHaveBeenCalledTimes(1);
    rejectFirst(new Error('state unavailable'));
    await expect(pending).resolves.toBeNull();
    expect(store.getState().status).toBe('error');
    await expect(store.getState().autoRetryLoad('g1')).resolves.toEqual(game);
    expect(getGameState).toHaveBeenCalledTimes(2);
    expect(store.getState().status).toBe('playing');
  });

  it('a WS error during an in-flight newGame keeps loading and blocks duplicate POSTs', async () => {
    let resolveCreate: (created: {
      game_id: string;
      fen: string;
      orientation: 'white';
      play_token: string;
    }) => void = () => undefined;
    const newGame = vi.fn(
      () =>
        new Promise<{
          game_id: string;
          fen: string;
          orientation: 'white';
          play_token: string;
        }>((resolve) => {
          resolveCreate = resolve;
        }),
    );
    const getGameState = vi.fn(async () => game);
    const store = createPlayStore({ newGame, getGameState } as unknown as ApiClient).store;
    const pending = store.getState().newGame({
      color: 'white',
      opponent: 'fool',
      strength: 'curious',
    });
    expect(store.getState().status).toBe('loading');
    store.getState().reportError('subscription rejected');
    expect(store.getState().status).toBe('loading');
    await expect(
      store.getState().newGame({ color: 'white', opponent: 'fool', strength: 'curious' }),
    ).resolves.toBeNull();
    expect(newGame).toHaveBeenCalledTimes(1);
    resolveCreate({
      game_id: 'g1',
      fen: game.fen,
      orientation: 'white',
      play_token: 'tok',
    });
    await expect(pending).resolves.toEqual(game);
    expect(store.getState().status).toBe('playing');
    expect(store.getState().error).toBeNull();
  });

  it('restores playing status when a same-id reload fails after a valid state exists', async () => {
    const { getGameState, store } = makeStore(
      async () => ({
        game_id: 'g1',
        fen: game.fen,
        orientation: 'white',
        play_token: 'tok',
      }),
      async () => game,
    );
    await store.getState().newGame({
      color: 'white',
      opponent: 'fool',
      strength: 'curious',
    });
    getGameState.mockRejectedValueOnce(new Error('timeout'));
    await expect(store.getState().loadGame('g1')).resolves.toBeNull();
    expect(store.getState().game).toEqual(game);
    expect(store.getState().status).toBe('playing');
  });

  it('ignores old-game snapshots while loading a replacement target', async () => {
    const g1 = { ...game, game_id: 'g1' };
    const g2 = { ...game, game_id: 'g2' };
    let resolveG2: (state: typeof game) => void = () => undefined;
    const newGame = vi.fn(async () => ({
      game_id: 'g1',
      fen: game.fen,
      orientation: 'white' as const,
      play_token: 'tok',
    }));
    const getGameState = vi
      .fn()
      .mockResolvedValueOnce(g1)
      .mockImplementationOnce(
        () =>
          new Promise<typeof game>((resolve) => {
            resolveG2 = resolve;
          }),
      );
    const store = createPlayStore({ newGame, getGameState } as unknown as ApiClient).store;
    await store.getState().newGame({ color: 'white', opponent: 'fool', strength: 'curious' });
    expect(store.getState().game?.game_id).toBe('g1');

    const loading = store.getState().loadGame('g2');
    expect(store.getState().status).toBe('loading');
    expect(store.getState().applyRemoteState({ ...g1, moves: ['e4'] })).toBe(false);
    resolveG2(g2);
    await expect(loading).resolves.toEqual(g2);
    expect(store.getState().game?.game_id).toBe('g2');
    expect(store.getState().status).toBe('playing');
  });

  it('autoRetryLoad only fires for the current session in an error state', async () => {
    let resolveGet: (state: typeof game) => void = () => undefined;
    const { getGameState, store } = makeStore(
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
    sessionStore.getState().setSession({
      gameId: 'g1',
      playToken: 'tok',
      orientation: 'white',
      opponent: 'fool',
      strength: 'curious',
    });
    const loading = store.getState().loadGame('g1');
    expect(store.getState().status).toBe('loading');
    await expect(store.getState().autoRetryLoad('g1')).resolves.toBeNull();
    expect(getGameState).toHaveBeenCalledTimes(1);
    resolveGet(game);
    await loading;
    await expect(store.getState().autoRetryLoad('g1')).resolves.toBeNull();
    expect(getGameState).toHaveBeenCalledTimes(1);
    expect(store.getState().status).toBe('playing');
  });

  it('newGame is ignored while a move is submitting', async () => {
    const g1 = { ...game, game_id: 'g1' };
    let resolveMove: (state: typeof game) => void = () => undefined;
    const newGame = vi.fn(async () => ({
      game_id: 'g1',
      fen: game.fen,
      orientation: 'white' as const,
      play_token: 'tok',
    }));
    const getGameState = vi.fn(async () => g1);
    const move = vi.fn(
      () =>
        new Promise<typeof game>((resolve) => {
          resolveMove = resolve;
        }),
    );
    const store = createPlayStore({
      newGame,
      getGameState,
      move,
    } as unknown as ApiClient).store;
    await store.getState().newGame({ color: 'white', opponent: 'fool', strength: 'curious' });
    const moving = store.getState().move({ from: 'e2', to: 'e4' });
    expect(store.getState().status).toBe('submitting');
    await expect(
      store.getState().newGame({ color: 'white', opponent: 'fool', strength: 'curious' }),
    ).resolves.toBeNull();
    expect(newGame).toHaveBeenCalledTimes(1);
    expect(store.getState().status).toBe('submitting');
    resolveMove(g1);
    await expect(moving).resolves.toBe(true);
  });

  it('resyncs authoritative state and restores playing after a failed mutation', async () => {
    const g1 = { ...game, game_id: 'g1' };
    const authoritative = {
      ...game,
      game_id: 'g1',
      fen: 'authoritative-fen',
      moves: ['e4'],
      last_move: 'e2e4',
    };
    const newGame = vi.fn(async () => ({
      game_id: 'g1',
      fen: game.fen,
      orientation: 'white' as const,
      play_token: 'tok',
    }));
    const getGameState = vi
      .fn()
      .mockResolvedValueOnce(g1)
      .mockResolvedValueOnce(authoritative);
    const move = vi.fn(async () => {
      throw new Error('illegal move');
    });
    const store = createPlayStore({
      newGame,
      getGameState,
      move,
    } as unknown as ApiClient).store;

    await store.getState().newGame({ color: 'white', opponent: 'fool', strength: 'curious' });
    expect(store.getState().status).toBe('playing');

    await expect(store.getState().move({ from: 'e2', to: 'e4' })).resolves.toBe(false);
    expect(getGameState).toHaveBeenCalledTimes(2);
    expect(getGameState.mock.calls[1]?.[2]).toEqual({ timeoutMs: 10_000 });
    expect(store.getState().game).toEqual(authoritative);
    expect(store.getState().status).toBe('playing');
    expect(store.getState().error).toBe('illegal move');
  });

  it('keeps the board locked on failed resync until syncGame recovers it', async () => {
    const g1 = { ...game, game_id: 'g1' };
    const authoritative = {
      ...game,
      game_id: 'g1',
      fen: 'authoritative-fen',
      moves: ['e4'],
      last_move: 'e2e4',
    };
    const newGame = vi.fn(async () => ({
      game_id: 'g1',
      fen: game.fen,
      orientation: 'white' as const,
      play_token: 'tok',
    }));
    const getGameState = vi
      .fn()
      .mockResolvedValueOnce(g1)
      .mockRejectedValueOnce(new Error('resync unavailable'))
      .mockResolvedValueOnce(authoritative);
    const undo = vi.fn(async () => {
      throw new Error('undo rejected');
    });
    const store = createPlayStore({
      newGame,
      getGameState,
      undo,
    } as unknown as ApiClient).store;

    await store.getState().newGame({ color: 'white', opponent: 'fool', strength: 'curious' });
    await expect(store.getState().undo()).resolves.toBe(false);
    expect(getGameState).toHaveBeenCalledTimes(2);
    expect(store.getState().status).toBe('error');
    expect(store.getState().game).toEqual(g1);
    expect(store.getState().error).toBe('undo rejected');

    // Stale error state blocks further mutations until the authoritative sync.
    await expect(store.getState().undo()).resolves.toBe(false);
    expect(undo).toHaveBeenCalledTimes(1);

    await expect(store.getState().syncGame('g1')).resolves.toBe(true);
    expect(getGameState).toHaveBeenCalledTimes(3);
    expect(store.getState().game).toEqual(authoritative);
    expect(store.getState().status).toBe('playing');
  });
});
