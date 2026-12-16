import { useEffect, useRef, useState } from 'react';
import type { WatchLogLine } from '../../lib/stores/watch';

/**
 * Stable across reconnects: the server's journal line_id identifies the same
 * underlying journal line in backlog and live frames. Lines without a
 * server id fall back to their per-arrival id so distinct same-text lines are
 * never collapsed into one.
 */
export function journalIdentity(line: Pick<WatchLogLine, 'id' | 'lineId'>): string {
  return line.lineId ? `journal:${line.lineId}` : `local:${line.id}`;
}

/**
 * Deduplicate backlog/live overlap without putting side effects in a state
 * updater. Rendering remains bounded; the seen set preserves session identity.
 */
export function useBoundedJournal(logs: WatchLogLine[], limit = 100): WatchLogLine[] {
  const [lines, setLines] = useState<WatchLogLine[]>([]);
  const seen = useRef(new Set<string>());

  useEffect(() => {
    const additions: WatchLogLine[] = [];
    for (const line of logs) {
      const key = journalIdentity(line);
      if (seen.current.has(key)) continue;
      seen.current.add(key);
      additions.push(line);
    }
    if (additions.length > 0) {
      setLines((current) => [...current, ...additions].slice(-limit));
    }
    const keepCount = Math.max(limit * 2, 128);
    if (seen.current.size > keepCount * 2) {
      seen.current = new Set(Array.from(seen.current).slice(-keepCount));
    }
  }, [logs, limit]);

  return lines;
}