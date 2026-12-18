import { describe, expect, it } from 'vitest';
import {
  archiveResponseSchema,
  checkpointsSchema,
  gameStateSchema,
  healthSchema,
  metricsSchema,
  moveRequestSchema,
  newGameResponseSchema,
  stockfishEloSchema,
} from './schemas';

describe('API schemas', () => {
  it('parses health', () => {
    const health = healthSchema.parse({
      ok: true,
      checks: { db: true, disk_free_gb: 12.5, champion: false },
    });
    expect(health.ok).toBe(true);
    expect(health.checks.champion).toBe(false);
  });

  it('parses a full game state and rejects a broken one', () => {
    const state = {
      game_id: 'abc123',
      fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
      moves: ['e4', 'e5'],
      status: 'active',
      winner: null,
      in_check: false,
      last_move: 'e7e5',
      reason: null,
    };
    expect(gameStateSchema.parse(state).moves).toEqual(['e4', 'e5']);
    expect(gameStateSchema.safeParse({ ...state, fen: '' }).success).toBe(false);
    expect(gameStateSchema.safeParse({ ...state, status: 'paused' }).success).toBe(false);
  });

  it('parses new-game responses including the capability token', () => {
    const created = newGameResponseSchema.parse({
      game_id: 'g1',
      fen: 'startpos',
      orientation: 'black',
      play_token: 'secret',
    });
    expect(created.orientation).toBe('black');
    expect(created.play_token).toBe('secret');
  });

  it('validates move coordinates and promotion', () => {
    expect(moveRequestSchema.safeParse({ from: 'e2', to: 'e4' }).success).toBe(true);
    expect(
      moveRequestSchema.safeParse({ from: 'e7', to: 'e8', promotion: 'q' }).success,
    ).toBe(true);
    expect(moveRequestSchema.safeParse({ from: 'e9', to: 'e4' }).success).toBe(false);
    expect(
      moveRequestSchema.safeParse({ from: 'e7', to: 'e8', promotion: 'k' }).success,
    ).toBe(false);
  });

  it('parses archive rows with both id aliases and keeps extra fields', () => {
    const parsed = archiveResponseSchema.parse({
      games: [{ id: 'g1', game_id: 'g1', kind: 'play', result: '1-0', custom: 1 }],
    });
    expect(parsed.games[0]?.game_id).toBe('g1');
    expect(parsed.games[0]?.custom).toBe(1);
  });

  it('parses metrics with pinned fields and additive telemetry', () => {
    const metrics = metricsSchema.parse({
      elo: 1412.5,
      loss: 0.04,
      win_rate: 0.61,
      games_played: 42,
      elo_by_regime: { scratch: { 'ckpt-1': 1412.5, 'ckpt-0': null } },
      gate_in_progress: true,
      future_key: 'preserved',
    });
    expect(metrics.elo_by_regime?.scratch?.['ckpt-1']).toBe(1412.5);
    expect(metrics.gate_in_progress).toBe(true);
    expect(metrics.future_key).toBe('preserved');
  });

  it('parses the registry checkpoint list', () => {
    const parsed = checkpointsSchema.parse({
      checkpoints: [
        {
          model_id: 'legacy:scratch:a',
          tag: 'ckpt-000001-0002',
          name: 'ckpt-000001-0002',
          source: 'legacy',
          elo: 1100,
          regime: 'scratch',
          checkpoint: 'ckpt-000001-0002.pt',
          is_channel_head: true,
        },
      ],
    });
    expect(parsed.checkpoints[0]?.tag).toBe('ckpt-000001-0002');
    expect(parsed.checkpoints[0]?.is_channel_head).toBe(true);
  });

  it('parses the Stockfish Elo feed in unmeasured and estimated states', () => {
    const unmeasured = stockfishEloSchema.parse({
      available: true,
      status: 'unmeasured',
      elo: null,
      games: 0,
      note: 'calibration file missing',
    });
    expect(unmeasured.status).toBe('unmeasured');
    expect(unmeasured.elo).toBeNull();

    const estimated = stockfishEloSchema.parse({
      available: true,
      status: 'estimated',
      elo: 742.5,
      ci95: [640.1, 844.9],
      games: 8,
      score_rate: 0.125,
      checkpoint: 'ckpt-002976-1984',
      calibration: { anchor_rung: 'max', anchor_elo: 3400 },
      rungs: [
        {
          preset: 'floor',
          games: 2,
          wins: 0,
          draws: 0,
          losses: 2,
          score_rate: 0,
          opponent_elo: 800,
        },
      ],
    });
    expect(estimated.elo).toBe(742.5);
    expect(estimated.rungs?.[0]?.preset).toBe('floor');
    expect(
      stockfishEloSchema.safeParse({ available: true, status: 'bogus' }).success,
    ).toBe(false);
  });
});