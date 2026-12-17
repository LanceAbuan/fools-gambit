import type { GameEndPayload, LivePayload } from './schemas';

export interface LiveSlot {
  key: string;
  runId: string;
  source: string;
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
// Bound retained slots so a long-running/streaming session cannot grow the
// slot map (and every frame's shallow copy / selector sort) without limit.
export const MAX_LIVE_ACTIVE_SLOTS = 64;
export const MAX_LIVE_FINISHED_SLOTS = 32;

function timestampMs(value: number): number | null {
  if (!Number.isFinite(value) || value <= 0) return null;
  return value < 1_000_000_000_000 ? value * 1000 : value;
}

export function slotUpdatedAtMs(slot: LiveSlot): number | null {
  return timestampMs(slot.updatedAt);
}

// Legacy journal lines emit an empty run_id. Normalize those to null in state
// while keeping the empty-string slot key for backward-compatible legacy slots.
function normalizeRunId(runId: string | null | undefined): string | null {
  return typeof runId === 'string' && runId.trim().length > 0 ? runId : null;
}

// Missing legacy source values belong to the trainer stream; feeder frames
// carry source="feeder", keeping their slot numbers in a separate namespace.
function normalizeSource(source: string | null | undefined): string {
  return typeof source === 'string' && source.trim().length > 0 ? source.trim() : 'trainer';
}

const TIMESTAMP_RUN_ID = /^\d{8}-\d{6}$/;

function isIncomingRunNewer(
  currentRunId: string,
  incomingRunId: string,
  state: LiveRunState,
  eventTimeValue: number,
): boolean {
  if (TIMESTAMP_RUN_ID.test(currentRunId) && TIMESTAMP_RUN_ID.test(incomingRunId)) {
    return incomingRunId > currentRunId;
  }
  const eventTime = timestampMs(eventTimeValue);
  let latest = 0;
  for (const slot of Object.values(state.slots)) {
    const updatedAt = slotUpdatedAtMs(slot);
    if (updatedAt !== null && updatedAt > latest) latest = updatedAt;
  }
  return eventTime !== null && eventTime > latest;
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

export function liveSlotKey(runId: string, game: number, source = 'trainer'): string {
  return `${runId}:${source}:${game}`;
}

function slotRecency(slot: LiveSlot): number {
  return slotUpdatedAtMs(slot) ?? 0;
}

function pruneSlots(slots: Record<string, LiveSlot>): Record<string, LiveSlot> {
  const entries = Object.values(slots);
  const active = entries.filter((slot) => slot.endedAt === null);
  const finished = entries.filter((slot) => slot.endedAt !== null);
  if (
    active.length <= MAX_LIVE_ACTIVE_SLOTS &&
    finished.length <= MAX_LIVE_FINISHED_SLOTS
  ) {
    return slots;
  }
  const kept = new Set<string>();
  for (const slot of [...active]
    .sort((a, b) => slotRecency(b) - slotRecency(a))
    .slice(0, MAX_LIVE_ACTIVE_SLOTS)) {
    kept.add(slot.key);
  }
  for (const slot of [...finished]
    .sort((a, b) => slotRecency(b) - slotRecency(a))
    .slice(0, MAX_LIVE_FINISHED_SLOTS)) {
    kept.add(slot.key);
  }
  const bounded: Record<string, LiveSlot> = {};
  for (const slot of entries) {
    if (kept.has(slot.key)) bounded[slot.key] = slot;
  }
  return bounded;
}

/**
 * Run-scoped live-game reduction.
 * - A frame from a new run replaces the whole slot map (old run is stale).
 * - Within a run, the newest ply wins; stale/replayed frames are ignored.
 * - A `game_end` from an older run is dropped; a newer run's `game_end` can
 *   establish/switch the run before that run's first live frame arrives.
 * - Active and finished slot sets are bounded (oldest entries evicted first).
 * - Empty legacy `run_id` values normalize to no run (state.runId null, empty
 *   slot-key prefix) and attach to the current run when one exists.
 */
export function liveRunReducer(state: LiveRunState, event: LiveRunEvent): LiveRunState {
  if (event.type === 'reset') return { runId: null, slots: {} };

  const payloadRunId = normalizeRunId(event.payload.run_id);
  const payloadSource = normalizeSource(event.payload.source);
  const currentRunId = normalizeRunId(state.runId);
  const runId = payloadRunId ?? currentRunId ?? '';
  const key = liveSlotKey(runId, event.payload.game, payloadSource);

  if (event.type === 'live') {
    const payload = event.payload;
    const base =
      (currentRunId ?? '') === runId ? state : { runId: payloadRunId, slots: {} };
    const existing = base.slots[key];
    if (existing && existing.ply > payload.ply) return state;
    if (existing && existing.endedAt !== null) {
      return state; // a late live frame must not resurrect an ended slot
    }
    const slot: LiveSlot = {
      key,
      runId,
      source: payloadSource,
      game: payload.game,
      ply: payload.ply,
      fen: payload.fen,
      move: payload.move,
      result: null,
      plies: null,
      endedAt: null,
      updatedAt: event.receivedAt ?? payload.ts,
    };
    return {
      runId: runId || null,
      slots: pruneSlots({ ...base.slots, [key]: slot }),
    };
  }

  const payload = event.payload;
  const switchingRun =
    payloadRunId !== null &&
    (currentRunId === null || payloadRunId !== currentRunId);
  if (
    switchingRun &&
    currentRunId !== null &&
    payloadRunId !== null &&
    !isIncomingRunNewer(
      currentRunId,
      payloadRunId,
      state,
      event.receivedAt ?? payload.ts,
    )
  ) {
    return state;
  }
  const base =
    switchingRun || (currentRunId ?? '') !== runId
      ? { runId: payloadRunId, slots: {} }
      : state;
  const existing = base.slots[key];
  const slot: LiveSlot = {
    key,
    runId,
    source: payloadSource,
    game: payload.game,
    ply: existing?.ply ?? payload.plies,
    fen: existing?.fen ?? null,
    move: existing?.move ?? null,
    result: payload.result,
    plies: payload.plies,
    endedAt: event.receivedAt ?? payload.ts,
    updatedAt: event.receivedAt ?? payload.ts,
  };
  return {
    runId: runId || null,
    slots: pruneSlots({ ...base.slots, [key]: slot }),
  };
}

export function selectLiveSlots(state: LiveRunState): LiveSlot[] {
  // Stable game-number order (source breaks ties across namespaces):
  // incoming moves must not reshuffle the grid.
  return Object.values(state.slots).sort(
    (a, b) => a.game - b.game || a.key.localeCompare(b.key),
  );
}

export function selectActiveSlots(state: LiveRunState): LiveSlot[] {
  return selectLiveSlots(state).filter((slot) => slot.endedAt === null);
}
