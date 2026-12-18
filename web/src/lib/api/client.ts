import {
  PLAY_ACTION_TIMEOUT_MS,
  createHttpClient,
  type HttpClientOptions,
  type RequestOptions,
} from './http';
import {
  archiveResponseSchema,
  checkpointsSchema,
  gameReplaySchema,
  gameStateSchema,
  healthSchema,
  metricsSchema,
  newGameResponseSchema,
  rotateTokenResponseSchema,
  stockfishEloSchema,
  type ArchiveEntry,
  type CheckpointsResponse,
  type GameReplay,
  type GameState,
  type Health,
  type MetricsSnapshot,
  type MoveRequest,
  type NewGameRequest,
  type NewGameResponse,
  type StockfishElo,
} from './schemas';

export type GameKind = 'play' | 'selfplay' | 'arena' | 'champion';
export type NormalizedArchiveEntry = ArchiveEntry & { game_id: string };

export interface GamesQuery {
  kind?: GameKind;
  limit?: number;
}

export interface RotateTokenAuth {
  playToken?: string | null;
  adminToken?: string | null;
}

export interface ApiClient {
  readonly baseUrl: string;
  health(options?: RequestOptions): Promise<Health>;
  newGame(
    input: NewGameRequest,
    token?: string | null,
    options?: RequestOptions,
  ): Promise<NewGameResponse>;
  getGameState(
    gameId: string,
    token?: string | null,
    options?: RequestOptions,
  ): Promise<GameState>;
  move(
    gameId: string,
    input: MoveRequest,
    token?: string | null,
    options?: RequestOptions,
  ): Promise<GameState>;
  undo(gameId: string, token?: string | null, options?: RequestOptions): Promise<GameState>;
  resign(gameId: string, token?: string | null, options?: RequestOptions): Promise<GameState>;
  getGames(
    query?: GamesQuery,
    options?: RequestOptions,
  ): Promise<{ games: NormalizedArchiveEntry[] }>;
  getGamePgn(gameId: string, token?: string | null, options?: RequestOptions): Promise<string>;
  getGameReplay(gameId: string, options?: RequestOptions): Promise<GameReplay>;
  getMetrics(options?: RequestOptions): Promise<MetricsSnapshot>;
  getStockfishElo(options?: RequestOptions): Promise<StockfishElo>;
  getCheckpoints(options?: RequestOptions): Promise<CheckpointsResponse>;
  rotatePlayToken(
    gameId: string,
    auth?: RotateTokenAuth,
    options?: RequestOptions,
  ): Promise<{ game_id: string; play_token: string }>;
}

export function normalizeArchiveEntry(entry: ArchiveEntry): NormalizedArchiveEntry {
  const gameId =
    typeof entry.game_id === 'string' && entry.game_id.length > 0
      ? entry.game_id
      : typeof entry.id === 'string'
        ? entry.id
        : '';
  return { ...entry, game_id: gameId };
}

export function createApiClient(options: HttpClientOptions = {}): ApiClient {
  const http = createHttpClient(options);
  const gamePath = (gameId: string) => `/play/${encodeURIComponent(gameId)}`;

  return {
    baseUrl: http.baseUrl,
    health: (requestOptions) => http.request('/health', healthSchema, requestOptions),
    newGame: (input, token, requestOptions) =>
      http.request('/play/new', newGameResponseSchema, {
        ...requestOptions,
        method: 'POST',
        body: JSON.stringify(input),
        token,
        timeoutMs: requestOptions?.timeoutMs ?? PLAY_ACTION_TIMEOUT_MS,
      }),
    getGameState: (gameId, token, requestOptions) =>
      http.request(gamePath(gameId), gameStateSchema, { ...requestOptions, token }),
    move: (gameId, input, token, requestOptions) =>
      http.request(`${gamePath(gameId)}/move`, gameStateSchema, {
        ...requestOptions,
        method: 'POST',
        body: JSON.stringify(input),
        token,
        timeoutMs: requestOptions?.timeoutMs ?? PLAY_ACTION_TIMEOUT_MS,
      }),
    undo: (gameId, token, requestOptions) =>
      http.request(`${gamePath(gameId)}/undo`, gameStateSchema, {
        ...requestOptions,
        method: 'POST',
        token,
        timeoutMs: requestOptions?.timeoutMs ?? PLAY_ACTION_TIMEOUT_MS,
      }),
    resign: (gameId, token, requestOptions) =>
      http.request(`${gamePath(gameId)}/resign`, gameStateSchema, {
        ...requestOptions,
        method: 'POST',
        token,
        timeoutMs: requestOptions?.timeoutMs ?? PLAY_ACTION_TIMEOUT_MS,
      }),
    getGames: async (query = {}, requestOptions) => {
      const params = new URLSearchParams();
      if (query.kind) params.set('kind', query.kind);
      const limit = Math.max(1, Math.min(200, Math.trunc(query.limit ?? 50)));
      params.set('limit', String(limit));
      const data = await http.request(
        `/games?${params.toString()}`,
        archiveResponseSchema,
        requestOptions,
      );
      return { games: data.games.map(normalizeArchiveEntry) };
    },
    getGamePgn: (gameId, token, requestOptions) =>
      http.text(`/games/${encodeURIComponent(gameId)}/pgn`, { ...requestOptions, token }),
    getGameReplay: (gameId, requestOptions) =>
      http.request(
        `/games/${encodeURIComponent(gameId)}/replay`,
        gameReplaySchema,
        requestOptions,
      ),
    getMetrics: (requestOptions) =>
      http.request('/metrics', metricsSchema, requestOptions),
    getStockfishElo: (requestOptions) =>
      http.request('/stockfish/elo', stockfishEloSchema, requestOptions),
    getCheckpoints: (requestOptions) =>
      http.request('/checkpoints', checkpointsSchema, requestOptions),
    rotatePlayToken: (gameId, auth = {}, requestOptions) => {
      const headers = new Headers(requestOptions?.headers);
      if (auth.adminToken) headers.set('X-Admin-Token', auth.adminToken);
      return http.request(`${gamePath(gameId)}/token/rotate`, rotateTokenResponseSchema, {
        ...requestOptions,
        method: 'POST',
        headers,
        token: auth.playToken,
      });
    },
  };
}

export const api = createApiClient();
