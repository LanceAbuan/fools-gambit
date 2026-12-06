import { useEffect, useRef, useState } from 'react';
import type { WatchLogLine } from '../../lib/stores/watch';

/** Stable across reconnects: envelope seq/ts change, the journal payload does not. */
export function journalIdentity(line: Pick<WatchLogLine, 'level' | 'message'>): string {
  return `${line.level.trim().toUpperCase()}|${line.message}`;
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
  }, [logs, limit]);

  return lines;
}