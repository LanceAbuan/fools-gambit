import { useEffect, useRef, useState } from 'react';
import { Chess } from 'chess.js';
import { useSocket } from '../hooks/useSocket';
import { useMetrics } from '../hooks/useMetrics';
import type { MetricsSnapshot } from '../api/http';
import type { SocketStatus } from '../api/ws';
import { describeJournal, type JournalView } from '../watch/format';

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const JOURNAL_CAP = 200;
const STORE_CAP = 64;
const SLOT_TTL_MS = 120_000;
const END_TTL_MS = 4_000;

export interface LiveMove {
  ply: number;
  uci: string;
  san: string | null;
}

export interface LiveSlot {
  /** Run-scoped identity: `${run_id}:${game}`. */
  key: string;
  game: number;
  fen: string;
  ply: number;
  lastUci: string | null;
  lastSan: string | null;
  runId: string | null;
  updated: number;
  ended: string | null;
  moves: LiveMove[];
}

export interface JournalEntry extends JournalView {
  id: string;
  at: number;
}

function sanFor(prevFen: string | null, ply: number, uci: string): string | null {
  const from = uci.slice(0, 2);
  const to = uci.slice(2, 4);
  const promo = uci.slice(4, 5);
  if (from.length !== 2 || to.length !== 2) return null;
  const base = prevFen ?? (ply <= 1 ? START_FEN : null);
  if (!base) return null;
  try {
    const c = new Chess(base);
    const m = c.move({ from, to, ...(promo ? { promotion: promo } : {}) });
    return m.san;
  } catch {
    return null;
  }
}

function logText(payload: Record<string, unknown>): { raw: string; level: string } | null {
  const direct = [payload.line, payload.message, payload.msg, payload.text].find(
    (v): v is string => typeof v === 'string' && v.length > 0,
  );
  if (!direct) return null;
  return {
    raw: direct,
    level: typeof payload.level === 'string' ? payload.level : 'INFO',
  };
}

/**
 * Watch feed: one WS subscription (`train`) fanned into live boards, the
 * structured journal and fresh metrics. REST polling remains the fallback when
 * the socket is down, so the page is never blank.
 */
export function useWatchFeed(): {
  status: SocketStatus;
  metrics: MetricsSnapshot | null;
  metricsError: string | null;
  journal: JournalEntry[];
  slots: LiveSlot[];
  lastLiveAt: number | null;
  movesPerSec: number;
} {
  const { metrics: polled, error: metricsError } = useMetrics();
  const [wsMetrics, setWsMetrics] = useState<MetricsSnapshot | null>(null);
  const [wsMetricsAt, setWsMetricsAt] = useState(0);
  const [journal, setJournal] = useState<JournalEntry[]>([]);
  const [slotMap, setSlotMap] = useState<Record<string, LiveSlot>>({});
  const [lastLiveAt, setLastLiveAt] = useState<number | null>(null);
  const [movesPerSec, setMovesPerSec] = useState(0);

  const arrivals = useRef<number[]>([]);
  const seen = useRef(new Set<string>());
  const activeRunId = useRef<string | null>(null);
  const endTimers = useRef(new Map<string, ReturnType<typeof setTimeout>>());
  const journalSeq = useRef(0);

  const slotKey = (runId: string | null, game: number): string => `${runId ?? ''}:${game}`;

  const clearRun = (nextRun: string | null): void => {
    activeRunId.current = nextRun;
    for (const timer of endTimers.current.values()) clearTimeout(timer);
    endTimers.current.clear();
    setSlotMap({});
    arrivals.current = [];
    setMovesPerSec(0);
  };

  const { status } = useSocket(['train'], (msg) => {
    if (msg.topic !== 'train') return;

    if (msg.type === 'metrics') {
      setWsMetrics(msg.payload as unknown as MetricsSnapshot);
      setWsMetricsAt(Date.now());
      return;
    }

    if (msg.type === 'live') {
      const p = msg.payload;
      const game = Number(p.game);
      const fen = typeof p.fen === 'string' ? p.fen : '';
      if (!Number.isInteger(game) || !fen) return;
      const runId = typeof p.run_id === 'string' && p.run_id ? p.run_id : null;
      // Once a run is known, an unscoped frame cannot be attributed safely.
      if (runId === null && activeRunId.current !== null) return;
      if (runId !== null && activeRunId.current !== runId) clearRun(runId);
      const effectiveRun = runId ?? activeRunId.current;
      const key = slotKey(effectiveRun, game);
      const ply = typeof p.ply === 'number' ? p.ply : 0;
      const uci = typeof p.move === 'string' ? p.move : '';
      setSlotMap((prev) => {
        const before = prev[key];
        if (before && before.fen === fen && before.ply === ply) return prev;
        const san = sanFor(before?.fen ?? null, ply, uci);
        const next: LiveSlot = {
          key,
          game,
          fen,
          ply,
          lastUci: uci || null,
          lastSan: san,
          runId: effectiveRun,
          updated: Date.now(),
          ended: null,
          moves: [...(before?.moves ?? []), { ply, uci, san }].slice(-160),
        };
        const out = { ...prev, [key]: next };
        const keys = Object.keys(out);
        if (keys.length > STORE_CAP) {
          let stalest = keys[0];
          for (const k of keys) if (out[k].updated < out[stalest].updated) stalest = k;
          delete out[stalest];
        }
        return out;
      });
      const now = Date.now();
      arrivals.current = [...arrivals.current, now].slice(-240);
      const recent = arrivals.current.filter((t) => now - t <= 5_000);
      setMovesPerSec(Math.round((recent.length / 5) * 10) / 10);
      setLastLiveAt(now);
      return;
    }

    if (msg.type === 'game_end') {
      const p = msg.payload;
      const game = Number(p.game);
      if (!Number.isInteger(game)) return;
      const runId = typeof p.run_id === 'string' && p.run_id ? p.run_id : null;
      if (activeRunId.current !== null) {
        if (runId === null || runId !== activeRunId.current) return;
      } else if (runId !== null) {
        clearRun(runId);
      }
      const result = typeof p.result === 'string' ? p.result : 'finished';
      const key = slotKey(runId ?? activeRunId.current, game);
      setSlotMap((prev) =>
        prev[key] ? { ...prev, [key]: { ...prev[key], ended: result } } : prev,
      );
      const existing = endTimers.current.get(key);
      if (existing) clearTimeout(existing);
      endTimers.current.set(
        key,
        setTimeout(() => {
          endTimers.current.delete(key);
          setSlotMap((prev) => {
            if (!prev[key]) return prev;
            const next = { ...prev };
            delete next[key];
            return next;
          });
        }, END_TTL_MS),
      );
      return;
    }

    if (msg.type === 'log') {
      const parsed = logText(msg.payload);
      if (!parsed) return;
      // Envelope ts/seq change when the backlog is replayed on reconnect; the
      // journal payload itself is the stable identity.
      const key = `${parsed.level}|${parsed.raw}`;
      if (seen.current.has(key)) return;
      seen.current.add(key);
      if (seen.current.size > 500) {
        const first = seen.current.values().next().value;
        if (first) seen.current.delete(first);
      }
      const at = Date.parse(msg.ts);
      const when = Number.isNaN(at) ? Date.now() : at;
      const view = describeJournal(parsed.raw, parsed.level);
      journalSeq.current += 1;
      const entry: JournalEntry = {
        ...view,
        id: `${typeof msg.seq === 'number' ? msg.seq : 'x'}-${journalSeq.current}`,
        at: when,
      };
      setJournal((prev) => [...prev, entry].slice(-JOURNAL_CAP));
    }
  });

  // A dropped socket invalidates the board wall immediately; do not leave
  // stale positions rendering as live while reconnecting.
  useEffect(() => {
    if (status === 'open') return;
    clearRun(null);
    setLastLiveAt(null);
  }, [status]);

  // Age out boards that stopped streaming (finished, gate started, or a
  // dropped connection) so stale positions never pose as live.
  useEffect(() => {
    const timer = setInterval(() => {
      const cutoff = Date.now() - SLOT_TTL_MS;
      setSlotMap((prev) => {
        const next: Record<string, LiveSlot> = {};
        let changed = false;
        for (const [key, slot] of Object.entries(prev)) {
          if (slot.updated < cutoff) changed = true;
          else next[key] = slot;
        }
        return changed ? next : prev;
      });
    }, 10_000);
    return () => clearInterval(timer);
  }, []);

  useEffect(
    () => () => {
      for (const timer of endTimers.current.values()) clearTimeout(timer);
      endTimers.current.clear();
    },
    [],
  );

  const metrics = wsMetrics && Date.now() - wsMetricsAt < 35_000 ? wsMetrics : polled;

  return {
    status,
    metrics,
    metricsError,
    journal,
    slots: Object.values(slotMap).sort((a, b) => b.updated - a.updated),
    lastLiveAt,
    movesPerSec,
  };
}
