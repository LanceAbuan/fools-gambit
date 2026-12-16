import { Button, StatusPill, type StatusTone } from '../../components/ui';
import type { MetricsSnapshot } from '../../lib/api';
import type { MetricsStatus } from '../../lib/stores/metrics';
import type { SocketState } from '../../lib/ws';
import { formatAge } from '../watch/time';
import { formatDateTime, formatMetric, formatPercent, isMetricsUnavailable, toEpochMs } from './trainingFormat';

const CONNECTION: Record<SocketState, { label: string; tone: StatusTone }> = {
  idle: { label: 'Offline', tone: 'neutral' },
  connecting: { label: 'Connecting', tone: 'info' },
  open: { label: 'Live', tone: 'live' },
  backoff: { label: 'Reconnecting', tone: 'warning' },
  disposed: { label: 'Closed', tone: 'neutral' },
};

function Stat({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="training-stat">
      <span className="label">{label}</span>
      <strong className="training-stat__value mono">{value}</strong>
      {hint ? <span className="feature-note">{hint}</span> : null}
    </div>
  );
}

export interface MetricsOverviewProps {
  snapshot: MetricsSnapshot | null;
  status: MetricsStatus;
  error: string | null;
  lastUpdatedAt: number | null;
  connection: SocketState;
  onRefresh: () => void;
}

export function MetricsOverview({
  snapshot,
  status,
  error,
  lastUpdatedAt,
  connection,
  onRefresh,
}: MetricsOverviewProps) {
  const unavailable = isMetricsUnavailable(snapshot);
  const snapshotMs = toEpochMs(snapshot?.updated_at);
  const fresh = snapshotMs !== null && Date.now() - snapshotMs <= 35_000;
  const freshness = status === 'loading'
    ? 'Refreshing…'
    : unavailable
      ? 'Unavailable'
      : fresh
        ? 'Fresh'
        : 'Stale';
  const value = (input: number | null | undefined) => (unavailable ? null : input);
  const trainer = snapshot?.trainer_alive;
  const gate = snapshot?.gate_in_progress;
  const socket = CONNECTION[connection];

  return (
    <section className="feature-section" aria-labelledby="training-metrics-title">
      <div className="feature-header__top">
        <div>
          <p className="label page__eyebrow">01 · Telemetry</p>
          <h2 className="feature-section__title" id="training-metrics-title">Current run</h2>
        </div>
        <div className="feature-header__actions">
          <StatusPill tone={socket.tone} pulse={connection === 'open'}>{socket.label}</StatusPill>
          <Button onClick={onRefresh} loading={status === 'loading'}>Refresh REST</Button>
        </div>
      </div>

      <div className="feature-status-strip" aria-label="Telemetry provenance">
        <div className="feature-status-cell">
          <span className="label">Source</span>
          <span className="feature-status-cell__value mono">{snapshot?.source ?? 'not received'}</span>
        </div>
        <div className="feature-status-cell">
          <span className="label">Received</span>
          <span className="feature-status-cell__value">{formatAge(toEpochMs(lastUpdatedAt))}</span>
        </div>
        <div className="feature-status-cell">
          <span className="label">Metrics file</span>
          <span className="feature-status-cell__value">{formatDateTime(snapshot?.updated_at)}</span>
        </div>
        <div className="feature-status-cell">
          <span className="label">Freshness</span>
          <span className="feature-status-cell__value">{freshness}</span>
        </div>
      </div>

      <div className="cluster">
        <StatusPill tone={trainer === true ? 'positive' : trainer === false ? 'warning' : 'neutral'}>
          {trainer === true ? 'Trainer alive' : trainer === false ? 'Trainer offline' : 'Trainer unknown'}
        </StatusPill>
        <StatusPill tone={gate === true ? 'info' : 'neutral'}>
          {gate === true ? 'Gate in progress' : gate === false ? 'No gate reported' : 'Gate unknown'}
        </StatusPill>
        {snapshot?.regime ? <StatusPill tone="info">Regime {snapshot.regime}</StatusPill> : null}
      </div>

      {error ? <p className="feature-error" role="alert">REST refresh failed: {error}. Showing the last socket snapshot if available.</p> : null}
      {unavailable && !error ? (
        <p className="feature-warning">No metrics file is available yet. Values stay blank rather than presenting fabricated zeroes.</p>
      ) : null}

      <div className="training-stat-grid">
        <Stat label="Reported Elo" value={formatMetric(value(snapshot?.elo))} hint="trainer headline" />
        <Stat label="Win rate" value={formatPercent(value(snapshot?.win_rate))} hint="latest reported rate" />
        <Stat label="Loss" value={formatMetric(value(snapshot?.loss), 3)} hint="lower is better" />
        <Stat label="Self-play games" value={formatMetric(value(snapshot?.games_played))} />
        <Stat label="Arena games" value={formatMetric(snapshot?.arena_games)} />
        <Stat label="Best streak" value={formatMetric(snapshot?.best_streak)} />
      </div>
    </section>
  );
}