import { z } from 'zod';

export const colorSchema = z.enum(['white', 'black']);
export const colorOrRandomSchema = z.enum(['white', 'black', 'random']);
export const opponentSchema = z.enum(['fool', 'stockfish', 'nn']);
export const strengthSchema = z.enum(['wandering', 'curious', 'enlightened']);

export const healthSchema = z
  .object({
    ok: z.boolean(),
    checks: z
      .object({
        db: z.boolean(),
        disk_free_gb: z.number(),
        champion: z.boolean(),
        stockfish: z.boolean().optional(),
      })
      .passthrough(),
  })
  .passthrough();

export const gameStateSchema = z
  .object({
    game_id: z.string().min(1),
    fen: z.string().min(1),
    moves: z.array(z.string()),
    status: z.enum(['active', 'finished']),
    winner: z.enum(['white', 'black', 'draw']).nullable(),
    in_check: z.boolean(),
    last_move: z.string().nullable(),
    reason: z.string().nullish(),
  })
  .passthrough();

export const newGameRequestSchema = z.object({
  color: colorOrRandomSchema,
  opponent: opponentSchema,
  strength: strengthSchema,
});

export const newGameResponseSchema = z
  .object({
    game_id: z.string().min(1),
    fen: z.string().min(1),
    orientation: colorSchema,
    play_token: z.string().min(1).optional(),
  })
  .passthrough();

export const moveRequestSchema = z.object({
  from: z.string().regex(/^[a-h][1-8]$/),
  to: z.string().regex(/^[a-h][1-8]$/),
  promotion: z.enum(['q', 'r', 'b', 'n']).optional(),
});

export const archiveEntrySchema = z
  .object({
    id: z.string().optional(),
    game_id: z.string().optional(),
    kind: z.string().optional(),
    white_name: z.string().optional(),
    black_name: z.string().optional(),
    result: z.string().nullish(),
    termination: z.string().nullish(),
    ply_count: z.number().int().nonnegative().optional(),
    started_at: z.number().optional(),
    ended_at: z.number().nullish(),
  })
  .passthrough();

export const archiveResponseSchema = z
  .object({ games: z.array(archiveEntrySchema) })
  .passthrough();

export const replayMoveSchema = z
  .object({
    ply: z.number().int().nonnegative(),
    san: z.string(),
    uci: z.string(),
    fen_after: z.string(),
  })
  .passthrough();

export const gameReplaySchema = z
  .object({
    game_id: z.string().min(1),
    kind: z.string(),
    orientation: z.string().optional(),
    opponent: z.string().optional(),
    model_id: z.string().nullish(),
    winner: z.string().nullish(),
    result: z.string().nullish(),
    termination: z.string().nullish(),
    initial_fen: z.string().min(1),
    pgn: z.string().nullish(),
    moves: z.array(replayMoveSchema),
  })
  .passthrough();

export const stockfishEloBoundSchema = z
  .object({
    kind: z.enum(['upper', 'lower']),
    elo: z.number(),
  })
  .passthrough();

export const stockfishEloSummarySchema = z
  .object({
    available: z.boolean(),
    status: z.enum(['estimated', 'unmeasured', 'binary_missing', 'error']),
    elo: z.number().nullable().optional(),
    ci95: z.tuple([z.number(), z.number()]).nullable().optional(),
    bound: stockfishEloBoundSchema.nullable().optional(),
    games: z.number().optional(),
    score_rate: z.number().nullable().optional(),
    checkpoint: z.string().nullable().optional(),
    updated_at: z.number().nullable().optional(),
    note: z.string().optional(),
  })
  .passthrough();

export const stockfishEloRungSchema = z
  .object({
    preset: z.string(),
    games: z.number(),
    wins: z.number(),
    draws: z.number(),
    losses: z.number(),
    score_rate: z.number(),
    opponent_elo: z.number(),
    skill: z.number().nullable().optional(),
    nodes: z.number().nullable().optional(),
  })
  .passthrough();

export const stockfishEloSchema = stockfishEloSummarySchema
  .extend({
    elo_se: z.number().nullable().optional(),
    tag: z.string().nullable().optional(),
    sims: z.number().nullable().optional(),
    calibration: z
      .object({
        anchor_rung: z.string(),
        anchor_elo: z.number(),
        updated_at: z.number().nullable().optional(),
      })
      .passthrough()
      .nullable()
      .optional(),
    rungs: z.array(stockfishEloRungSchema).optional(),
    source: z.string().optional(),
  })
  .passthrough();

export const metricsSchema = z
  .object({
    elo: z.number().nullable().optional(),
    loss: z.number().nullable().optional(),
    win_rate: z.number().nullable().optional(),
    games_played: z.number().int().nullable().optional(),
    available: z.boolean().optional(),
    source: z.string().optional(),
    regime: z.string().nullish(),
    champion: z.string().nullish(),
    arena_games: z.number().optional(),
    best_streak: z.number().optional(),
    parallel_games: z.number().optional(),
    elo_by_regime: z.record(z.record(z.number().nullable())).nullish(),
    regime_elo: z.record(z.number()).nullish(),
    checkpoints: z.record(z.number()).nullish(),
    updated_at: z.number().optional(),
    gate_in_progress: z.boolean().optional(),
    trainer_alive: z.boolean().optional(),
    last_arena_ts: z.number().nullish(),
    last_journal_ts: z.number().nullish(),
    run_id: z.string().optional(),
    stockfish_elo: stockfishEloSummarySchema.nullish(),
  })
  .passthrough();

export const checkpointEntrySchema = z
  .object({
    model_id: z.string().optional(),
    name: z.string().optional(),
    tag: z.string().optional(),
    source: z.string().optional(),
    elo: z.number().nullish(),
    regime: z.string().nullish(),
    generation: z.number().int().nullish(),
    checkpoint: z.string().optional(),
    updated_at: z.number().optional(),
    is_channel_head: z.boolean().optional(),
  })
  .passthrough();

export const checkpointsSchema = z
  .object({ checkpoints: z.array(checkpointEntrySchema) })
  .passthrough();

export const rotateTokenResponseSchema = z
  .object({ game_id: z.string().min(1), play_token: z.string().min(1) })
  .passthrough();

export type Color = z.infer<typeof colorSchema>;
export type ColorOrRandom = z.infer<typeof colorOrRandomSchema>;
export type Opponent = z.infer<typeof opponentSchema>;
export type Strength = z.infer<typeof strengthSchema>;
export type Health = z.infer<typeof healthSchema>;
export type GameState = z.infer<typeof gameStateSchema>;
export type NewGameRequest = z.infer<typeof newGameRequestSchema>;
export type NewGameResponse = z.infer<typeof newGameResponseSchema>;
export type MoveRequest = z.infer<typeof moveRequestSchema>;
export type ArchiveEntry = z.infer<typeof archiveEntrySchema>;
export type ArchiveResponse = z.infer<typeof archiveResponseSchema>;
export type ReplayMove = z.infer<typeof replayMoveSchema>;
export type GameReplay = z.infer<typeof gameReplaySchema>;
export type MetricsSnapshot = z.infer<typeof metricsSchema>;
export type StockfishEloSummary = z.infer<typeof stockfishEloSummarySchema>;
export type StockfishElo = z.infer<typeof stockfishEloSchema>;
export type StockfishEloRung = z.infer<typeof stockfishEloRungSchema>;
export type CheckpointEntry = z.infer<typeof checkpointEntrySchema>;
export type CheckpointsResponse = z.infer<typeof checkpointsSchema>;