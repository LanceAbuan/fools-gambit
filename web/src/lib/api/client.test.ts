import { describe, expect, it } from 'vitest';
import { createApiClient } from './client';
import { DEFAULT_REQUEST_TIMEOUT_MS, PLAY_ACTION_TIMEOUT_MS } from './http';

function jsonResponse(body: unknown): Response {
  return {
    ok: true,
    status: 200,
    statusText: 'OK',
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as unknown as Response;
}

const gameState = {
  game_id: 'g1',
  fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
  moves: [],
  status: 'active' as const,
  winner: null,
  in_check: false,
  last_move: null,
};

describe('API client play action timeouts', () => {
  it('allows slow newGame/move/undo/resign while keeping the default for reads', async () => {
    const timeouts: number[] = [];
    const timeoutClass = AbortSignal as unknown as {
      timeout: (ms: number) => AbortSignal;
    };
    const original = timeoutClass.timeout;
    timeoutClass.timeout = (ms: number) => {
      timeouts.push(ms);
      return new AbortController().signal;
    };
    try {
      const fetchImpl = async (url: RequestInfo | URL) => {
        if (String(url).endsWith('/play/new')) {
          return jsonResponse({
            game_id: 'g1',
            fen: gameState.fen,
            orientation: 'white',
            play_token: 'tok',
          });
        }
        return jsonResponse(gameState);
      };
      const client = createApiClient({
        baseUrl: 'http://api.test',
        fetchImpl: fetchImpl as typeof fetch,
      });
      await client.newGame({ color: 'white', opponent: 'fool', strength: 'curious' });
      await client.move('g1', { from: 'e2', to: 'e4' });
      await client.undo('g1');
      await client.resign('g1');
      expect(timeouts).toEqual([
        PLAY_ACTION_TIMEOUT_MS,
        PLAY_ACTION_TIMEOUT_MS,
        PLAY_ACTION_TIMEOUT_MS,
        PLAY_ACTION_TIMEOUT_MS,
      ]);
      expect(PLAY_ACTION_TIMEOUT_MS).toBeGreaterThan(30_000);

      timeouts.length = 0;
      await client.getGameState('g1');
      expect(timeouts).toEqual([DEFAULT_REQUEST_TIMEOUT_MS]);
    } finally {
      timeoutClass.timeout = original;
    }
  });

  it('lets callers override the play action timeout', async () => {
    const timeouts: number[] = [];
    const timeoutClass = AbortSignal as unknown as {
      timeout: (ms: number) => AbortSignal;
    };
    const original = timeoutClass.timeout;
    timeoutClass.timeout = (ms: number) => {
      timeouts.push(ms);
      return new AbortController().signal;
    };
    try {
      const fetchImpl = async () =>
        jsonResponse({
          game_id: 'g1',
          fen: gameState.fen,
          orientation: 'white',
          play_token: 'tok',
        });
      const client = createApiClient({
        baseUrl: 'http://api.test',
        fetchImpl: fetchImpl as typeof fetch,
      });
      await client.newGame(
        { color: 'white', opponent: 'fool', strength: 'curious' },
        null,
        { timeoutMs: 12_345 },
      );
      expect(timeouts).toEqual([12_345]);
    } finally {
      timeoutClass.timeout = original;
    }
  });
});
