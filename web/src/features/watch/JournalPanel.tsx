import { useEffect, useRef, useState } from 'react';
import type { WatchLogLine } from '../../lib/stores/watch';
import { formatClock } from './time';

export interface JournalPanelProps {
  lines: WatchLogLine[];
  eyebrow: string;
  title: string;
  description?: string;
  emptyMessage: string;
}

export function JournalPanel({ lines, eyebrow, title, description, emptyMessage }: JournalPanelProps) {
  const feedRef = useRef<HTMLDivElement | null>(null);
  const [following, setFollowing] = useState(true);

  useEffect(() => {
    const feed = feedRef.current;
    if (following && feed) feed.scrollTop = feed.scrollHeight;
  }, [lines, following]);

  return (
    <section className="feature-section" aria-labelledby={`${title.replace(/\s+/g, '-').toLowerCase()}-title`}>
      <div className="feature-section__header">
        <div>
          <p className="label page__eyebrow">{eyebrow}</p>
          <h2 className="feature-section__title" id={`${title.replace(/\s+/g, '-').toLowerCase()}-title`}>{title}</h2>
        </div>
        <span className="label feature-section__meta">{lines.length} lines · bounded</span>
      </div>
      <div
        className="journal-feed"
        ref={feedRef}
        role="log"
        aria-label={`${title} entries`}
        aria-live="polite"
        aria-relevant="additions"
        tabIndex={0}
        onScroll={() => {
          const feed = feedRef.current;
          if (feed) setFollowing(feed.scrollHeight - feed.scrollTop - feed.clientHeight < 28);
        }}
      >
        {lines.length === 0 ? (
          <p className="feature-note" style={{ padding: 'var(--space-4)' }}>{emptyMessage}</p>
        ) : (
          lines.map((line) => (
            <div className="journal-row" key={line.id}>
              <time className="journal-row__time mono" dateTime={new Date(line.receivedAt).toISOString()}>
                {formatClock(line.receivedAt)}
              </time>
              <span className="journal-row__level mono" data-level={line.level.toLowerCase()}>
                {line.level.toUpperCase()}
              </span>
              <div>
                <span className="journal-source">{line.replayed ? 'Backlog' : 'Live'} · received</span>
                <div className="journal-row__message mono">{line.message}</div>
              </div>
            </div>
          ))
        )}
      </div>
      {description ? <p className="feature-note">{description}</p> : null}
    </section>
  );
}