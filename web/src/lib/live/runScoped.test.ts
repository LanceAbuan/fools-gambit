import { describe, expect, it } from 'vitest';
import {
  initialLiveRunState,
  liveRunReducer,
  MAX_LIVE_ACTIVE_SLOTS,
  MAX_LIVE_FINISHED_SLOTS,
  selectActiveSlots,
  selectLiveSlots,
  type LiveRunState,
} from './runScoped';

const live = (runId: string, game: number, ply: number, fen: string, ts = ply) =>
  liveRunReducer(initialLiveRunState, {
    type: 'live',
    payload: { run_id: runId, game, ply, fen, move: 'e2e4', ts },
  });

describe('run-scoped live reduction', () => {
  it('keys slots by run and game', () => {
    const state = live('run-a', 3, 4, 'fen-a');
    expect(state.runId).toBe('run-a');
    expect(Object.keys(state.slots)).toEqual(['run-a:trainer:3']);
    expect(state.slots['run-a:trainer:3']?.fen).toBe('fen-a');
  });

  it('ignores stale plies within a run', () => {
    const first = live('run-a', 3, 4, 'fen-new');
    const stale = liveRunReducer(first, {
      type: 'live',
      payload: { run_id: 'run-a', game: 3, ply: 2, fen: 'fen-old', move: 'e2e4', ts: 2 },
    });
    expect(stale).toBe(first);
  });

  it('drops the previous run when a new run starts', () => {
    const first = live('run-a', 3, 4, 'fen-a');
    const next = liveRunReducer(first, {
      type: 'live',
      payload: { run_id: 'run-b', game: 3, ply: 1, fen: 'fen-b', move: 'd2d4', ts: 5 },
    });
    expect(next.runId).toBe('run-b');
    expect(Object.keys(next.slots)).toEqual(['run-b:trainer:3']);
    expect(next.slots['run-a:trainer:3']).toBeUndefined();
  });

  it('ignores game_end from an older run', () => {
    const first = live('20260102-000000', 3, 4, 'fen-a');
    const ended = liveRunReducer(first, {
      type: 'game_end',
      payload: { run_id: '20260101-000000', game: 3, result: '1-0', plies: 40, ts: 41 },
    });
    expect(ended).toBe(first);
  });

  it('allows game_end from a newer run to establish that run before its first live frame', () => {
    const first = live('20260102-000000', 3, 4, 'fen-a');
    const ended = liveRunReducer(first, {
      type: 'game_end',
      payload: { run_id: '20260103-000000', game: 5, result: '1-0', plies: 12, ts: 41 },
    });
    expect(ended.runId).toBe('20260103-000000');
    expect(Object.keys(ended.slots)).toEqual(['20260103-000000:trainer:5']);
    expect(ended.slots['20260103-000000:trainer:5']?.result).toBe('1-0');

    const nextLive = liveRunReducer(ended, {
      type: 'live',
      payload: {
        run_id: '20260103-000000',
        game: 6,
        ply: 1,
        fen: 'fen-new',
        move: 'e2e4',
        ts: 42,
      },
    });
    expect(nextLive.runId).toBe('20260103-000000');
    expect(nextLive.slots['20260103-000000:trainer:5']?.result).toBe('1-0');
    expect(nextLive.slots['20260103-000000:trainer:6']?.fen).toBe('fen-new');
  });

  it('records game_end for the current run and marks the slot inactive', () => {
    const first = live('run-a', 3, 4, 'fen-a');
    const ended = liveRunReducer(first, {
      type: 'game_end',
      payload: { run_id: 'run-a', game: 3, result: '0-1', plies: 40, ts: 41 },
    });
    expect(ended.slots['run-a:trainer:3']?.result).toBe('0-1');
    expect(selectActiveSlots(ended)).toHaveLength(0);
  });

  it('resets to an empty state', () => {
    const state: LiveRunState = live('run-a', 1, 1, 'fen');
    expect(liveRunReducer(state, { type: 'reset' })).toEqual(initialLiveRunState);
  });

  it('does not resurrect an ended slot from a late live frame', () => {
    const first = live('run-a', 3, 4, 'fen-a');
    const ended = liveRunReducer(first, {
      type: 'game_end',
      payload: { run_id: 'run-a', game: 3, result: '1-0', plies: 5, ts: 6 },
    });
    const late = liveRunReducer(ended, {
      type: 'live',
      payload: { run_id: 'run-a', game: 3, ply: 5, fen: 'fen-late', move: 'e2e4', ts: 7 },
    });
    expect(late).toBe(ended);
  });

  it('does not resurrect an ended slot with an empty result', () => {
    const first = live('run-a', 3, 4, 'fen-a');
    const ended = liveRunReducer(first, {
      type: 'game_end',
      payload: { run_id: 'run-a', game: 3, result: '', plies: 5, ts: 6 },
    });
    const late = liveRunReducer(ended, {
      type: 'live',
      payload: { run_id: 'run-a', game: 3, ply: 5, fen: 'fen-late', move: 'e2e4', ts: 7 },
    });
    expect(late).toBe(ended);
    expect(late.slots['run-a:trainer:3']?.endedAt).not.toBeNull();
  });

  it('adopts an initial game_end run and attaches legacy empty-run frames to the current run', () => {
    const adopted = liveRunReducer(initialLiveRunState, {
      type: 'game_end',
      payload: { run_id: 'run-a', game: 4, result: '1-0', plies: 12, ts: 5 },
    });
    expect(adopted.runId).toBe('run-a');
    expect(adopted.slots['run-a:trainer:4']?.result).toBe('1-0');

    const current = liveRunReducer(initialLiveRunState, {
      type: 'game_end',
      payload: { run_id: '', game: 1, result: '1/2-1/2', plies: 10, ts: 5 },
    });
    expect(current.runId).toBeNull();
    expect(current.slots[':trainer:1']?.runId).toBeNull();
    expect(current.slots[':trainer:1']?.result).toBe('1/2-1/2');

    const legacyLive = liveRunReducer(current, {
      type: 'live',
      payload: { run_id: '', game: 2, ply: 1, fen: 'fen-legacy', move: 'e2e4', ts: 6 },
    });
    expect(legacyLive.runId).toBeNull();
    expect(legacyLive.slots[':trainer:1']?.result).toBe('1/2-1/2');
    expect(legacyLive.slots[':trainer:2']?.runId).toBeNull();
    expect(legacyLive.slots[':trainer:2']?.fen).toBe('fen-legacy');

    const first = live('run-a', 2, 1, 'fen');
    const ended = liveRunReducer(first, {
      type: 'game_end',
      payload: { run_id: '', game: 2, result: '0-1', plies: 3, ts: 9 },
    });
    expect(ended.runId).toBe('run-a');
    expect(ended.slots['run-a:trainer:2']?.result).toBe('0-1');
  });

  it('keeps legacy live frames and subsequent real-run finishes when switching from a legacy run', () => {
    const legacyLive = liveRunReducer(initialLiveRunState, {
      type: 'live',
      payload: { run_id: '', game: 1, ply: 1, fen: 'fen', move: 'e2e4', ts: 2 },
    });
    expect(legacyLive.runId).toBeNull();
    expect(legacyLive.slots[':trainer:1']?.fen).toBe('fen');

    const ended = liveRunReducer(legacyLive, {
      type: 'game_end',
      payload: { run_id: '20260101-000000', game: 2, result: '0-1', plies: 3, ts: 9 },
    });
    expect(ended.runId).toBe('20260101-000000');
    expect(ended.slots['20260101-000000:trainer:2']?.result).toBe('0-1');

    const next = liveRunReducer(ended, {
      type: 'live',
      payload: {
        run_id: '20260101-000000',
        game: 3,
        ply: 1,
        fen: 'fen-next',
        move: 'd2d4',
        ts: 10,
      },
    });
    expect(next.runId).toBe('20260101-000000');
    expect(next.slots['20260101-000000:trainer:2']?.result).toBe('0-1');
    expect(next.slots['20260101-000000:trainer:3']?.fen).toBe('fen-next');
  });

  it('bounds retained active and finished slots', () => {
    let state: LiveRunState = initialLiveRunState;
    for (let game = 0; game < MAX_LIVE_ACTIVE_SLOTS + 5; game += 1) {
      state = liveRunReducer(state, {
        type: 'live',
        payload: { run_id: 'run-a', game, ply: 1, fen: `fen-${game}`, move: 'e2e4', ts: game + 1 },
      });
    }
    expect(Object.keys(state.slots)).toHaveLength(MAX_LIVE_ACTIVE_SLOTS);
    expect(state.slots['run-a:trainer:0']).toBeUndefined();
    expect(state.slots[`run-a:trainer:${MAX_LIVE_ACTIVE_SLOTS + 4}`]).toBeDefined();

    for (let index = 0; index < MAX_LIVE_FINISHED_SLOTS + 4; index += 1) {
      state = liveRunReducer(state, {
        type: 'game_end',
        payload: {
          run_id: 'run-a',
          game: 1000 + index,
          result: '1-0',
          plies: 10,
          ts: 100 + index,
        },
      });
    }
    const finished = Object.values(state.slots).filter((slot) => slot.endedAt !== null);
    expect(finished).toHaveLength(MAX_LIVE_FINISHED_SLOTS);
    expect(state.slots['run-a:trainer:1000']).toBeUndefined();
  });


  it('keeps feeder and trainer slots separate for the same run/game number', () => {
    const trainer = liveRunReducer(initialLiveRunState, {
      type: 'live',
      payload: {
        run_id: 'run-a',
        source: 'trainer',
        game: 1000,
        ply: 1,
        fen: 'fen-trainer',
        move: 'e2e4',
        ts: 1,
      },
    });
    const both = liveRunReducer(trainer, {
      type: 'live',
      payload: {
        run_id: 'run-a',
        source: 'feeder',
        game: 1000,
        ply: 1,
        fen: 'fen-feeder',
        move: 'd2d4',
        ts: 2,
      },
    });
    expect(Object.keys(both.slots).sort()).toEqual([
      'run-a:feeder:1000',
      'run-a:trainer:1000',
    ]);
    const ended = liveRunReducer(both, {
      type: 'game_end',
      payload: {
        run_id: 'run-a',
        source: 'feeder',
        game: 1000,
        result: '1-0',
        plies: 1,
        ts: 3,
      },
    });
    expect(ended.slots['run-a:trainer:1000']?.endedAt).toBeNull();
    expect(ended.slots['run-a:feeder:1000']?.result).toBe('1-0');
  });

  it('keeps live slots in stable game-number order', () => {
    let state = live('run-a', 3, 1, 'fen-3');
    state = liveRunReducer(state, {
      type: 'live',
      payload: { run_id: 'run-a', game: 1, ply: 1, fen: 'fen-1', move: 'd2d4', ts: 2 },
    });
    state = liveRunReducer(state, {
      type: 'live',
      payload: { run_id: 'run-a', game: 1, ply: 2, fen: 'fen-1b', move: 'e2e4', ts: 3 },
    });
    expect(selectLiveSlots(state).map((slot) => slot.game)).toEqual([1, 3]);
    expect(selectActiveSlots(state).map((slot) => slot.game)).toEqual([1, 3]);
  });

  it('orders non-timestamp runs by server event ts and rejects late old-run finishes', () => {
    const oldRun = 'night-v2-2026-12-09c';
    const newRun = 'night-v2-2026-12-09d';
    let state = liveRunReducer(initialLiveRunState, {
      type: 'live',
      payload: { run_id: oldRun, game: 1, ply: 1, fen: 'fen-old', move: 'e2e4', ts: 100 },
      receivedAt: 1_000,
    });
    state = liveRunReducer(state, {
      type: 'live',
      payload: { run_id: newRun, game: 2, ply: 1, fen: 'fen-new', move: 'd2d4', ts: 200 },
      receivedAt: 5_000,
    });
    expect(state.runId).toBe(newRun);
    const lateEnd = liveRunReducer(state, {
      type: 'game_end',
      payload: { run_id: oldRun, game: 1, result: '1-0', plies: 10, ts: 150 },
      receivedAt: 9_000,
    });
    expect(lateEnd).toBe(state);
    expect(lateEnd.runId).toBe(newRun);
    expect(lateEnd.slots[`${newRun}:trainer:2`]?.fen).toBe('fen-new');
    expect(lateEnd.slots[`${oldRun}:trainer:1`]).toBeUndefined();
  });

  it('rejects switching back to a superseded run id even with a later timestamp', () => {
    const oldRun = 'night-v2-2026-12-09c';
    const newRun = 'night-v2-2026-12-09d';
    let state = live(oldRun, 1, 1, 'fen-old', 100);
    state = liveRunReducer(state, {
      type: 'live',
      payload: { run_id: newRun, game: 2, ply: 1, fen: 'fen-new', move: 'd2d4', ts: 200 },
    });
    const replay = liveRunReducer(state, {
      type: 'game_end',
      payload: { run_id: oldRun, game: 1, result: '1-0', plies: 2, ts: 300 },
      receivedAt: 99_000,
    });
    expect(replay).toBe(state);
    const replayLive = liveRunReducer(state, {
      type: 'live',
      payload: { run_id: oldRun, game: 3, ply: 1, fen: 'fen-a2', move: 'e2e4', ts: 400 },
    });
    expect(replayLive).toBe(state);
    expect(state.supersededRunIds).toContain(oldRun);
  });

  it('accepts an equal-timestamp game_end from a newer non-timestamp run', () => {
    const currentRun = 'night-v2-2026-12-09d';
    const nextRun = 'night-v2-2026-12-10a';
    const sameMs = 1_700_000_000_123;
    const first = liveRunReducer(initialLiveRunState, {
      type: 'live',
      payload: { run_id: currentRun, game: 1, ply: 4, fen: 'fen', move: 'e2e4', ts: sameMs },
    });
    const ended = liveRunReducer(first, {
      type: 'game_end',
      payload: { run_id: nextRun, game: 1, result: '1-0', plies: 10, ts: sameMs },
      receivedAt: Date.now() + 10_000,
    });
    expect(ended.runId).toBe(nextRun);
    expect(ended.slots[`${nextRun}:trainer:1`]?.result).toBe('1-0');
    expect(ended.supersededRunIds).toContain(currentRun);
  });

  it('keeps client freshness timestamps separate from server ordering timestamps', () => {
    const state = liveRunReducer(initialLiveRunState, {
      type: 'live',
      payload: { run_id: 'night-v2-2026-12-09d', game: 1, ply: 1, fen: 'fen', move: 'e2e4', ts: 100 },
      receivedAt: 50_000,
    });
    expect(state.latestEventAt).toBe(100_000);
    expect(state.slots['night-v2-2026-12-09d:trainer:1']?.updatedAt).toBe(50_000);
  });
});
