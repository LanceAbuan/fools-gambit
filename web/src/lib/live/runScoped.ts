import type { GameEndPayload, LivePayload } from './schemas';

export interface LiveSlot {
  key: string;
  runId: string | null;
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
  /**
   * Server event timestamp (ms) of the newest accepted live/game_end event.
   * Used only to order run switches; never for freshness (slot.updatedAt /
   * endedAt stay on the client receipt clock for staleness checks).
   */
  latestEventAt: number | null;
  /** Run IDs superseded by a newer accepted run; they must never switch back. */
  supersededRunIds: string[];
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

function isRunSuperseded(state: LiveRunState, runId: string): boolean {
  return state.supersededRunIds.includes(runId);
}

function isIncomingRunNewer(
  currentRunId: string,
  incomingRunId: string,
  state: LiveRunState,
  eventTsMs: number | null,
): boolean {
  // Explicit timestamp run ids order lexically even if event timestamps are
  // missing or coarse. Other ids (e.g. `night-v2-2026-12-09d`) are ordered by
  // the server's event timestamp, never by client receipt time.
  if (TIMESTAMP_RUN_ID.test(currentRunId) && TIMESTAMP_RUN_ID.test(incomingRunId)) {
    return incomingRunId > currentRunId;
  }
  if (eventTsMs === null) return false;
  if (state.latestEventAt === null) return true;
  // Equal timestamps are accepted: a finish emitted in the same millisecond as
  // the current run's latest frame must not be dropped by a strict > check.
  return eventTsMs >= state.latestEventAt;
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

export const initialLiveRunState: LiveRunState = {
  runId: null,
  slots: {},
  latestEventAt: null,
  supersededRunIds: [],
};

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

function nextLatestEventAt(
  state: LiveRunState,
  eventTsMs: number | null,
  switchedRun: boolean,
): number | null {
  if (eventTsMs === null) return switchedRun ? null : state.latestEventAt;
  if (switchedRun || state.latestEventAt === null) return eventTsMs;
  return Math.max(state.latestEventAt, eventTsMs);
}

/**
 * Run-scoped live-game reduction.
 * - A frame from a new run replaces the whole slot map (old run is stale).
 * - Run switches are ordered by server event timestamps (or explicit timestamp
 *   run ids), never by client receipt time; superseded run ids can never become
 *   current again.
 * - Within a run, the newest ply wins; stale/replayed frames are ignored.
 * - A `game_end` from an older run is dropped; a newer run's `game_end` can
 *   establish/switch the run before that run's first live frame arrives.
 * - Active and finished slot sets are bounded (oldest entries evicted first).
 * - Empty legacy `run_id` values normalize to no run (state.runId null, empty
 *   slot-key prefix) and attach to the current run when one exists.
 */
export function liveRunReducer(state: LiveRunState, event: LiveRunEvent): LiveRunState {
  if (event.type === 'reset') {
    return { runId: null, slots: {}, latestEventAt: null, supersededRunIds: [] };
  }

  const payloadRunId = normalizeRunId(event.payload.run_id);
  const payloadSource = normalizeSource(event.payload.source);
  const currentRunId = normalizeRunId(state.runId);
  const runId = payloadRunId ?? currentRunId ?? '';
  const eventTsMs = timestampMs(event.payload.ts);

  // A run that has already been superseded can never become current again,
  // even if a late frame carries a later-looking timestamp after truncation.
  if (payloadRunId !== null && isRunSuperseded(state, payloadRunId)) {
    return state;
  }

  const key = liveSlotKey(runId, event.payload.game, payloadSource);

  if (event.type === 'live') {
    const payload = event.payload;
    if (payloadRunId !== null && currentRunId !== null && payloadRunId !== currentRunId) {
      if (!isIncomingRunNewer(currentRunId, payloadRunId, state, eventTsMs)) {
        return state;
      }
    }
    const switchingRun = (currentRunId ?? '') !== runId;
    const baseSlots = switchingRun ? {} : state.slots;
    const supersededRunIds =
      switchingRun && currentRunId !== null && payloadRunId !== null
        ? [...state.supersededRunIds, currentRunId]
        : state.supersededRunIds;
    const existing = baseSlots[key];
    if (existing && existing.ply > payload.ply) return state;
    if (existing && existing.endedAt !== null) {
      return state; // a late live frame must not resurrect an ended slot
    }
    const slot: LiveSlot = {
      key,
      runId: runId || null,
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
      slots: pruneSlots({ ...baseSlots, [key]: slot }),
      latestEventAt: nextLatestEventAt(state, eventTsMs, switchingRun),
      supersededRunIds,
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
    !isIncomingRunNewer(currentRunId, payloadRunId, state, eventTsMs)
  ) {
    return state;
  }
  const baseSlots = switchingRun || (currentRunId ?? '') !== runId ? {} : state.slots;
  const supersededRunIds =
    switchingRun && currentRunId !== null && payloadRunId !== null
      ? [...state.supersededRunIds, currentRunId]
      : state.supersededRunIds;
  const existing = baseSlots[key];
  const slot: LiveSlot = {
    key,
    runId: runId || null,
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
    slots: pruneSlots({ ...baseSlots, [key]: slot }),
    latestEventAt: nextLatestEventAt(state, eventTsMs, switchingRun),
    supersededRunIds,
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
