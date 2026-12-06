import { describe, expect, it } from 'vitest';
import { createApiClient } from './client';
import { ApiError } from './errors';

function jsonResponse(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? 'OK' : 'Error',
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as unknown as Response;
}

const gameState = {
  game_id: 'g1',
  fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
  moves: [],
  status: 'active',
  winner: null,
  in_check: false,
  last_move: null,
};

describe('token handling', () => {
  it('sends X-Play-Token with credentials and never persists it', async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const fetchImpl = async (url: RequestInfo | URL, init?: RequestInit) => {
      calls.push({ url: String(url), init });
      return jsonResponse(gameState);
    };
    const client = createApiClient({
      baseUrl: 'http://api.test',
      fetchImpl: fetchImpl as typeof fetch,
    });

    await client.getGameState('g1', 'secret-token');

    expect(calls).toHaveLength(1);
    expect(calls[0]?.url).toBe('http://api.test/api/play/g1');
    expect(calls[0]?.init?.credentials).toBe('include');
    const headers = calls[0]?.init?.headers as Headers;
    expect(headers.get('X-Play-Token')).toBe('secret-token');
    expect(localStorage.getItem('fsg.play.g1')).toBeNull();
    expect(localStorage.length).toBe(0);
  });

  it('returns the new-game token to the caller without storing it', async () => {
    const fetchImpl = async () =>
      jsonResponse({
        game_id: 'g2',
        fen: gameState.fen,
        orientation: 'white',
        play_token: 'new-secret',
      });
    const client = createApiClient({
      baseUrl: 'http://api.test',
      fetchImpl: fetchImpl as typeof fetch,
    });

    const created = await client.newGame({ color: 'white', opponent: 'fool', strength: 'curious' });
    expect(created.play_token).toBe('new-secret');
    expect(localStorage.length).toBe(0);
  });

  it('surfaces server errors without embedding the request token', async () => {
    const fetchImpl = async () => jsonResponse({ detail: 'invalid play token' }, 403);
    const client = createApiClient({
      baseUrl: 'http://api.test',
      fetchImpl: fetchImpl as typeof fetch,
    });

    const error = await client
      .getGameState('g1', 'super-secret-token')
      .catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(403);
    expect((error as Error).message).toBe('invalid play token');
    expect(String(error)).not.toContain('super-secret-token');
    expect(JSON.stringify(error)).not.toContain('super-secret-token');
  });

  it('sends the admin token separately when rotating', async () => {
    let captured: RequestInit | undefined;
    const fetchImpl = async (_url: RequestInfo | URL, init?: RequestInit) => {
      captured = init;
      return jsonResponse({ game_id: 'g1', play_token: 'rotated' });
    };
    const client = createApiClient({
      baseUrl: 'http://api.test',
      fetchImpl: fetchImpl as typeof fetch,
    });

    await client.rotatePlayToken('g1', { adminToken: 'admin-secret' });
    const headers = captured?.headers as Headers;
    expect(headers.get('X-Admin-Token')).toBe('admin-secret');
    expect(headers.get('X-Play-Token')).toBeNull();
  });
});