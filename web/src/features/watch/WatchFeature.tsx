import { StatusPill, type StatusTone } from '../../components/ui';
import type { SocketState } from '../../lib/ws';
import { JournalPanel } from './JournalPanel';
import { LiveBoards } from './LiveBoards';
import { FinishesPanel, LobbyPanel } from './SessionPanels';
import { formatAge } from './time';
import { useWatchFeed } from './useWatchFeed';
import './feature-base.css';
import './watch.css';

const CONNECTION: Record<SocketState, { label: string; tone: StatusTone }> = {
  idle: { label: 'Offline', tone: 'neutral' },
  connecting: { label: 'Connecting', tone: 'info' },
  open: { label: 'Live', tone: 'live' },
  backoff: { label: 'Reconnecting', tone: 'warning' },
  disposed: { label: 'Closed', tone: 'neutral' },
};

export function WatchFeature() {
  const feed = useWatchFeed();
  const connection = CONNECTION[feed.connection];
  const source = feed.metrics?.source;
  const available = feed.metrics?.available;
  const runId = feed.runId && feed.runId.trim().length > 0 ? feed.runId : null;

  return (
    <div className="page watch-page">
      <header className="feature-header">
        <div className="feature-header__top">
          <div>
            <p className="label page__eyebrow">02 · Watch</p>
            <h1 className="feature-header__title">The practice hall.</h1>
          </div>
          <StatusPill tone={connection.tone} pulse={feed.connection === 'open'}>
            {connection.label}
          </StatusPill>
        </div>
        <p className="page__lede">
          Real self-play positions, the active player lobby, and the training journal. Every board is scoped to its run; disconnected positions are never presented as live.
        </p>
        <div className="feature-status-strip" aria-label="Watch feed status">
          <div className="feature-status-cell">
            <span className="label">Connection</span>
            <span className="feature-status-cell__value">{connection.label}</span>
          </div>
          <div className="feature-status-cell">
            <span className="label">Self-play</span>
            <span className="feature-status-cell__value mono">{feed.activeTotal}</span>
          </div>
          <div className="feature-status-cell">
            <span className="label">Run</span>
            <span className="feature-status-cell__value mono" title={runId ?? undefined}>
              {runId ?? '—'}
            </span>
          </div>
          <div className="feature-status-cell">
            <span className="label">Last live frame</span>
            <span className="feature-status-cell__value">
              {feed.connection === 'open' ? formatAge(feed.lastLiveAt) : 'withheld'}
            </span>
          </div>
        </div>
        {available === false ? (
          <p className="feature-note">Telemetry source reports unavailable. Live frames can still arrive independently.</p>
        ) : source ? (
          <p className="feature-note mono">Telemetry source · {source}</p>
        ) : null}
      </header>

      <div className="grid-12">
        <div className="span-12">
          <LiveBoards
            active={feed.active}
            activeTotal={feed.activeTotal}
            staleHidden={feed.staleHidden}
            connection={feed.connection}
            runId={runId}
            metrics={feed.metrics}
            onReconnect={feed.reconnect}
          />
        </div>
        <div className="span-12 span-lg-5">
          <LobbyPanel games={feed.lobby} total={feed.lobbyTotal} connection={feed.connection} />
        </div>
        <div className="span-12 span-lg-7">
          <FinishesPanel finishes={feed.finishes} connection={feed.connection} />
        </div>
        <div className="span-12">
          <JournalPanel
            lines={feed.journal}
            eyebrow="04 · Journal"
            title="Training journal"
            emptyMessage="No journal lines received in this browser session."
            description="Backlog and live overlap is deduplicated by payload. Newest entries stay at the bottom; the feed is capped at 100 lines."
          />
        </div>
      </div>
    </div>
  );
}
