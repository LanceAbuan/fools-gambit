import { describe, expect, it } from 'vitest';
import {
  initialLiveRunState,
  liveRunReducer,
  selectActiveSlots,
  selectLiveSlots,
  type LiveRunState,
} from './runScoped';

const live = (runId: string, game: number, ply: number, fen: string) =>
  liveRunReducer(initialLiveRunState, {
    type: 'live',
    payload: { run_id: runId, game, ply, fen, move: 'e2e4', ts: ply },
  });

describe('run-scoped live reduction', () => {
  it('keys slots by run and game', () => {
    const state = live('run-a', 3, 4, 'fen-a');
    expect(state.runId).toBe('run-a');
    expect(Object.keys(state.slots)).toEqual(['run-a:3']);
    expect(state.slots['run-a:3']?.fen).toBe('fen-a');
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
      payload: { run_id: 'run-b', game: 3, ply: 1, fen: 'fen-b', move: 'd2d4', ts: 1 },
    });
    expect(next.runId).toBe('run-b');
    expect(Object.keys(next.slots)).toEqual(['run-b:3']);
    expect(next.slots['run-a:3']).toBeUndefined();
  });

  it('ignores game_end from an older run', () => {
    const first = live('run-a', 3, 4, 'fen-a');
    const ended = liveRunReducer(first, {
      type: 'game_end',
      payload: { run_id: 'run-old', game: 3, result: '1-0', plies: 40, ts: 41 },
    });
    expect(ended).toBe(first);
  });

  it('records game_end for the current run and marks the slot inactive', () => {
    const first = live('run-a', 3, 4, 'fen-a');
    const ended = liveRunReducer(first, {
      type: 'game_end',
      payload: { run_id: 'run-a', game: 3, result: '0-1', plies: 40, ts: 41 },
    });
    expect(ended.slots['run-a:3']?.result).toBe('0-1');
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
    expect(late.slots['run-a:3']?.endedAt).not.toBeNull();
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
});