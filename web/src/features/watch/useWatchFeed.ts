import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  LIVE_STALE_MS,
  isFreshActiveSlot,
  liveRunReducer,
  selectLiveSlots,
  slotUpdatedAtMs,
  type LiveSlot,
} from '../../lib/live';
import { watchStore, useWatchStore } from '../../lib/stores/watch';
import { socket } from '../../lib/ws';
import { useBoundedJournal } from './journal';
import { toEpochMs } from './time';

export const MAX_LIVE_BOARDS = 32;
export const MAX_LOBBY_ROWS = 8;
export const MAX_FINISHES = 6;
export { LIVE_STALE_MS };

export function useWatchFeed() {
  const connection = useWatchStore((state) => state.connection);
  const lobby = useWatchStore((state) => state.lobby);
  const live = useWatchStore((state) => state.live);
  const logs = useWatchStore((state) => state.logs);
  const metrics = useWatchStore((state) => state.metrics);
  const [now, setNow] = useState(() => Date.now());
  const journal = useBoundedJournal(logs, 100);

  const resetLive = useCallback(() => {
    watchStore.setState((state) => ({
      live: liveRunReducer(state.live, { type: 'reset' }),
      lobby: [],
    }));
  }, []);

  useEffect(() => {
    resetLive();
    socket.subscribe('lobby');
    socket.subscribe('train');
    socket.start();
    return () => {
      socket.unsubscribe('lobby');
      socket.unsubscribe('train');
      // The shared watch store feeds Home counts/logs too; clear data when the
      // Watch subscription ends so stale run data cannot linger there.
      watchStore.getState().clear();
    };
  }, [resetLive]);

  useEffect(() => {
    if (connection !== 'open') resetLive();
  }, [connection, resetLive]);

  useEffect(() => {
    // The socket store can receive a late frame after close. Clear synchronously
    // on every non-open store update so stale positions never survive a reconnect.
    return watchStore.subscribe((state) => {
      if (
        state.connection !== 'open' &&
        (Object.keys(state.live.slots).length > 0 || state.lobby.length > 0)
      ) {
        resetLive();
      }
    });
  }, [resetLive]);

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);

  const slots = useMemo(() => selectLiveSlots(live), [live]);
  const activeAll = useMemo(() => slots.filter((slot) => slot.endedAt === null), [slots]);
  const freshActive = useMemo(
    () => activeAll.filter((slot) => isFreshActiveSlot(slot, now)),
    [activeAll, now],
  );
  const active = useMemo(() => freshActive.slice(0, MAX_LIVE_BOARDS), [freshActive]);
  const staleHidden = activeAll.length - freshActive.length;
  const finishes = useMemo(
    () =>
      slots
        .filter((slot) => slot.endedAt !== null)
        .sort((a, b) => (toEpochMs(b.endedAt) ?? 0) - (toEpochMs(a.endedAt) ?? 0))
        .slice(0, MAX_FINISHES),
    [slots],
  );
  const lastLiveAt = useMemo(() => {
    const times = slots
      .map((slot) => slotUpdatedAtMs(slot))
      .filter((value): value is number => value !== null);
    return times.length > 0 ? Math.max(...times) : null;
  }, [slots]);

  const reconnect = useCallback(() => {
    resetLive();
    socket.stop();
    socket.start();
  }, [resetLive]);

  return {
    connection,
    lobby: connection === 'open' ? lobby.slice(0, MAX_LOBBY_ROWS) : [],
    lobbyTotal: connection === 'open' ? lobby.length : 0,
    active,
    activeTotal: connection === 'open' ? freshActive.length : 0,
    staleHidden: Math.max(0, staleHidden),
    finishes: connection === 'open' ? finishes : [],
    runId:
      connection === 'open' && live.runId && live.runId.trim().length > 0
        ? live.runId
        : null,
    metrics,
    journal,
    lastLiveAt,
    reconnect,
  };
}

export type WatchFeed = ReturnType<typeof useWatchFeed>;
export type { LiveSlot };
