import { useState } from 'react';
import { Button, EmptyState, Skeleton, StatusPill } from '../../components/ui';
import type { NormalizedArchiveEntry } from '../../lib/api';
import { sessionStore } from '../../lib/stores';
import { ArchiveResults } from './ArchiveResults';
import { PgnDialog, type PgnTarget } from './PgnDialog';
import { ReplayDialog } from './ReplayDialog';
import { useArchive, type ArchiveKindFilter } from './useArchive';
import '../watch/feature-base.css';
import './archive.css';

const FILTERS: { id: ArchiveKindFilter; label: string }[] = [
  { id: 'all', label: 'All games' },
  { id: 'play', label: 'Play' },
  { id: 'selfplay', label: 'Self-play' },
  { id: 'champion', label: 'Champion' },
  { id: 'arena', label: 'Arena' },
];

const LIMITS = [25, 50, 100, 200];

export function ArchiveFeature() {
  const archive = useArchive();
  const [target, setTarget] = useState<PgnTarget | null>(null);
  const [replayId, setReplayId] = useState<string | null>(null);

  const openPgn = (entry: NormalizedArchiveEntry) => {
    const session = sessionStore.getState();
    // Reuse the in-memory capability for the player's own current game; other
    // games fall back to the explicit token prompt.
    const token = session.gameId === entry.game_id ? session.playToken : null;
    setTarget({ gameId: entry.game_id, token });
  };
  const openReplay = (entry: NormalizedArchiveEntry) => {
    setReplayId(entry.game_id);
  };

  return (
    <div className="page archive-page">
      <header className="feature-header">
        <div className="feature-header__top">
          <div>
            <p className="label page__eyebrow">04 · Archive</p>
            <h1 className="feature-header__title">The record room.</h1>
          </div>
          <StatusPill tone={archive.status === 'error' ? 'danger' : 'neutral'}>
            {archive.status === 'loading'
              ? 'Loading'
              : archive.status === 'error'
                ? 'Unavailable'
                : `${archive.rows.length} rows`}
          </StatusPill>
        </div>
        <p className="page__lede">
          Every recorded game, self-play shard, and arena result. Training games are
          publicly replayable; player PGN export stays capability-protected.
        </p>
      </header>

      <section className="archive-controls" aria-label="Archive filters">
        <div className="archive-filters" role="group" aria-label="Game kind">
          {FILTERS.map((filter) => (
            <button
              key={filter.id}
              type="button"
              className={`archive-filter${archive.kind === filter.id ? ' archive-filter--active' : ''}`}
              aria-pressed={archive.kind === filter.id}
              onClick={() => archive.setKind(filter.id)}
            >
              {filter.label}
            </button>
          ))}
        </div>
        <label className="archive-limit">
          <span className="label">Rows</span>
          <select
            value={archive.limit}
            onChange={(event) => archive.setLimit(Number(event.target.value))}
          >
            {LIMITS.map((limit) => (
              <option key={limit} value={limit}>
                {limit}
              </option>
            ))}
          </select>
        </label>
      </section>

      {archive.status === 'loading' ? (
        <div className="archive-loading" aria-busy="true" aria-live="polite">
          {Array.from({ length: 6 }, (_, index) => (
            <Skeleton key={index} height="3.25rem" />
          ))}
        </div>
      ) : null}

      {archive.status === 'error' ? (
        <EmptyState
          title="Archive unavailable"
          description={archive.error ?? 'The backend did not return the game archive.'}
          action={<Button onClick={archive.retry}>Retry</Button>}
        />
      ) : null}

      {archive.status === 'ready' && archive.rows.length === 0 ? (
        <EmptyState
          title="No records in this view"
          description="The archive is reachable, but this filter returned no rows."
          action={<Button variant="secondary" onClick={archive.retry}>Refresh</Button>}
        />
      ) : null}

      {archive.status === 'ready' && archive.rows.length > 0 ? (
        <ArchiveResults rows={archive.rows} onOpenPgn={openPgn} onReplay={openReplay} />
      ) : null}

      <PgnDialog target={target} onOpenChange={(open) => !open && setTarget(null)} />
      <ReplayDialog gameId={replayId} onOpenChange={(open) => !open && setReplayId(null)} />
    </div>
  );
}

export default ArchiveFeature;