import { z } from 'zod';

// The server journal classifier is deliberately tolerant of drifted/legacy
// lines and emits empty strings for missing fen/run_id; accept them here so
// those frames still reach the run-scoped reducer (which degrades/displays
// the missing field) instead of being silently dropped.
export const livePayloadSchema = z
  .object({
    game: z.number().int().nonnegative(),
    ply: z.number().int().nonnegative(),
    move: z.string(),
    fen: z.string(),
    run_id: z.string(),
    source: z.string().optional(),
    ts: z.number(),
  })
  .passthrough();

export const gameEndPayloadSchema = z
  .object({
    game: z.number().int().nonnegative(),
    result: z.string(),
    plies: z.number().int().nonnegative(),
    run_id: z.string(),
    source: z.string().optional(),
    ts: z.number(),
  })
  .passthrough();

export const lobbyGameSchema = z
  .object({
    game_id: z.string().min(1),
    id: z.string().optional(),
    orientation: z.string().optional(),
    status: z.string(),
    opponent: z.string().optional(),
    strength: z.string().optional(),
  })
  .passthrough();

export const lobbyPayloadSchema = z
  .object({ active_games: z.array(lobbyGameSchema) })
  .passthrough();

export const logPayloadSchema = z
  .object({
    level: z.string().optional(),
    message: z.string(),
    replayed: z.boolean().optional(),
    line_id: z.string().optional(),
  })
  .passthrough();

export type LivePayload = z.infer<typeof livePayloadSchema>;
export type GameEndPayload = z.infer<typeof gameEndPayloadSchema>;
export type LobbyGame = z.infer<typeof lobbyGameSchema>;
export type LobbyPayload = z.infer<typeof lobbyPayloadSchema>;
export type LogPayload = z.infer<typeof logPayloadSchema>;