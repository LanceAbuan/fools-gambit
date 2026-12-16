import type { GameEndPayload, LivePayload } from './schemas';

export interface LiveSlot {
  key: string;
  runId: string;
  game: number;
  ply: number;
  fen: string | null;
  move: string | null;
  result: string | null;
  plies: number | null;
  endedAt: number | null;
  updatedAt: number;
}

export interface LiveRunState {
  runId: string | null;
  slots: Record<string, LiveSlot>;
}

export const LIVE_STALE_MS = 120_000;

export function slotUpdatedAtMs(slot: LiveSlot): number | null {
  const value = slot.updatedAt;
  if (!Number.isFinite(value) || value <= 0) return null;
  return value < 1_000_000_000_000 ? value * 1000 : value;
}

export function isFreshActiveSlot(slot: LiveSlot, now = Date.now()): boolean {
  if (slot.endedAt !== null) return false;
  const updatedAt = slotUpdatedAtMs(slot);
  return updatedAt === null || now - updatedAt <= LIVE_STALE_MS;
}

export type LiveRunEvent =
  | { type: 'live'; payload: LivePayload; receivedAt?: number }
  | { type: 'game_end'; payload: GameEndPayload; receivedAt?: number }
  | { type: 'reset' };

export const initialLiveRunState: LiveRunState = { runId: null, slots: {} };

export function liveSlotKey(runId: string, game: number): string {
  return `${runId}:${game}`;
}

/**
 * Run-scoped live-game reduction.
 * - A frame from a new run replaces the whole slot map (old run is stale).
 * - Within a run, the newest ply wins; stale/replayed frames are ignored.
 * - `game_end` from an older run can never finish a newer run's game.
 */
export function liveRunReducer(state: LiveRunState, event: LiveRunEvent): LiveRunState {
  if (event.type === 'reset') return { runId: null, slots: {} };

  const runId = event.payload.run_id;
  const key = liveSlotKey(runId, event.payload.game);

  if (event.type === 'live') {
    const payload = event.payload;
    const base = state.runId === runId ? state : { runId, slots: {} };
    const existing = base.slots[key];
    if (existing && existing.ply > payload.ply) return state;
    if (existing && existing.endedAt !== null) {
      return state; // a late live frame must not resurrect an ended slot
    }
    const slot: LiveSlot = {
      key,
      runId,
      game: payload.game,
      ply: payload.ply,
      fen: payload.fen,
      move: payload.move,
      result: null,
      plies: null,
      endedAt: null,
      updatedAt: event.receivedAt ?? payload.ts,
    };
    return { runId, slots: { ...base.slots, [key]: slot } };
  }

  if (state.runId !== runId) return state;
  const payload = event.payload;
  const existing = state.slots[key];
  const slot: LiveSlot = {
    key,
    runId,
    game: payload.game,
    ply: existing?.ply ?? payload.plies,
    fen: existing?.fen ?? null,
    move: existing?.move ?? null,
    result: payload.result,
    plies: payload.plies,
    endedAt: event.receivedAt ?? payload.ts,
    updatedAt: event.receivedAt ?? payload.ts,
  };
  return { runId, slots: { ...state.slots, [key]: slot } };
}

export function selectLiveSlots(state: LiveRunState): LiveSlot[] {
  // Stable game-number order: incoming moves must not reshuffle the grid.
  return Object.values(state.slots).sort((a, b) => a.game - b.game);
}

export function selectActiveSlots(state: LiveRunState): LiveSlot[] {
  return selectLiveSlots(state).filter((slot) => slot.endedAt === null);
}