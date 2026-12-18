import { StatusPill, type StatusTone } from '../../components/ui';
import type { SocketState } from '../../lib/ws';
import { JournalPanel } from '../watch/JournalPanel';
import { ArenaPanel } from './ArenaPanel';
import { CheckpointsPanel } from './CheckpointsPanel';
import { EloPanel } from './EloPanel';
import { MetricsOverview } from './MetricsOverview';
import { StockfishPanel } from './StockfishPanel';
import { lastArenaLabel } from './trainingFormat';
import { useTrainingFeed } from './useTrainingFeed';
import { useTrainingResources } from './useTrainingResources';
import '../watch/feature-base.css';
import './training.css';

const CONNECTION: Record<SocketState, { label: string; tone: StatusTone }> = {
  idle: { label: 'Offline', tone: 'neutral' },
  connecting: { label: 'Connecting', tone: 'info' },
  open: { label: 'Live', tone: 'live' },
  backoff: { label: 'Reconnecting', tone: 'warning' },
  disposed: { label: 'Closed', tone: 'neutral' },
};

export function TrainingFeature() {
  const feed = useTrainingFeed();
  const snapshot = feed.snapshot;
  // Avoid refetching artifacts on every metrics timestamp tick; refresh when
  // the champion/gate/checkpoint evidence actually changes. Include the
  // checkpoint tag/rating signature, not just its count, so a same-size set
  // with different identities still refreshes.
  const checkpointSignature = snapshot?.checkpoints
    ? Object.entries(snapshot.checkpoints)
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([tag, value]) => `${tag}:${value ?? ''}`)
        .join('|')
    : '';
  const refreshKey = `${snapshot?.last_arena_ts ?? ''}:${snapshot?.champion ?? ''}:${checkpointSignature}`;
  const resources = useTrainingResources(refreshKey);
  const connection = CONNECTION[feed.connection];

  return (
    <div className="page training-page">
      <header className="feature-header">
        <div className="feature-header__top">
          <div>
            <p className="label page__eyebrow">03 · Training</p>
            <h1 className="feature-header__title">The long climb.</h1>
          </div>
          <StatusPill tone={connection.tone} pulse={feed.connection === 'open'}>
            {connection.label}
          </StatusPill>
        </div>
        <p className="page__lede">
          Current-run telemetry, checkpoint ratings, arena results, and the trainer journal. Socket and REST provenance stay visible; unavailable values remain unknown.
        </p>
        <p className="feature-note mono">
          {snapshot?.run_id ? `run ${snapshot.run_id} · ` : ''}
          {lastArenaLabel(snapshot)}
          {snapshot?.last_journal_ts ? ` · journal ${new Date(snapshot.last_journal_ts * 1000).toLocaleTimeString()}` : ''}
        </p>
      </header>

      <div className="grid-12">
        <div className="span-12">
          <MetricsOverview
            snapshot={snapshot}
            status={feed.status}
            error={feed.error}
            lastUpdatedAt={feed.lastUpdatedAt}
            connection={feed.connection}
            onRefresh={() => void feed.refresh()}
          />
        </div>
        <div className="span-12 span-xl-8">
          <EloPanel snapshot={snapshot} />
        </div>
        <div className="span-12 span-xl-4 training-side-stack">
          <StockfishPanel refreshKey={refreshKey} />
          <CheckpointsPanel
            checkpoints={resources.checkpoints.data}
            status={resources.checkpoints.status}
            error={resources.checkpoints.error}
            snapshot={snapshot}
            onRetry={() => void resources.refreshCheckpoints()}
          />
        </div>
        <div className="span-12 span-xl-7">
          <ArenaPanel
            rows={resources.arena.data}
            status={resources.arena.status}
            error={resources.arena.error}
            onRetry={() => void resources.refreshArena()}
          />
        </div>
        <div className="span-12 span-xl-5">
          <JournalPanel
            lines={feed.journal}
            eyebrow="06 · Journal"
            title="Training journal"
            emptyMessage="No journal lines received. The train backlog and live tail will appear here without duplicates."
            description={`Backlog/live dedupe is payload-based. Rendering is capped at ${feed.journalLimit} lines; source labels distinguish replay from live arrival.`}
          />
        </div>
      </div>
    </div>
  );
}