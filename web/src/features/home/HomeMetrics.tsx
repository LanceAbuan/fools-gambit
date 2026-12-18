import { Button, EmptyState, Skeleton, StatusPill, type StatusTone } from '../../components/ui';
import type { HomeTelemetry } from './useHomeTelemetry';

function isNumber(value: number | null | undefined): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function formatElo(value: number | null | undefined): string {
  return isNumber(value) ? Math.round(value).toLocaleString() : '—';
}

function formatGames(value: number | null | undefined): string {
  return isNumber(value) ? Math.trunc(value).toLocaleString() : '—';
}

function formatWinRate(value: number | null | undefined): string {
  return isNumber(value) ? `${(value * 100).toFixed(1)}%` : '—';
}

function formatLoss(value: number | null | undefined): string {
  return isNumber(value) ? value.toFixed(3) : '—';
}

function stockfishMetric(telemetry: HomeTelemetry): { value: string; hint: string } {
  const sf = telemetry.metrics?.stockfish_elo;
  if (!sf) return { value: '—', hint: 'External benchmark' };
  if (isNumber(sf.elo)) {
    const games = isNumber(sf.games) ? ` · ${Math.trunc(sf.games)} games` : '';
    return { value: Math.round(sf.elo).toLocaleString(), hint: `vs Stockfish${games}` };
  }
  if (sf.bound && isNumber(sf.bound.elo)) {
    const arrow = sf.bound.kind === 'upper' ? '≤' : '≥';
    return { value: `${arrow} ${Math.round(sf.bound.elo).toLocaleString()}`, hint: 'Bounded estimate' };
  }
  if (sf.status === 'unmeasured') return { value: '—', hint: 'Benchmark pending' };
  if (sf.status === 'binary_missing') return { value: '—', hint: 'Stockfish unavailable' };
  return { value: '—', hint: 'External benchmark' };
}

function formatTime(value: number): string {
  return new Intl.DateTimeFormat(undefined, {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  }).format(value);
}

function Metric({
  label,
  value,
  hint,
}: {
  label: string;
  value: string;
  hint: string;
}) {
  return (
    <div className="home-metric">
      <p className="label home-metric__label">{label}</p>
      <p className="home-metric__value">{value}</p>
      <p className="home-metric__hint muted">{hint}</p>
    </div>
  );
}

function snapshotStatus(telemetry: HomeTelemetry): {
  label: string;
  tone: StatusTone;
} {
  const { metrics, metricsStatus, healthState, socketState } = telemetry;
  if (metricsStatus === 'loading') return { label: 'Refreshing', tone: 'info' };
  if (metricsStatus === 'error') {
    return metrics
      ? { label: 'Stale snapshot', tone: 'warning' }
      : { label: 'Fetch failed', tone: 'danger' };
  }
  if (healthState === 'offline' && socketState !== 'open' && metrics) {
    return { label: 'Stale snapshot', tone: 'warning' };
  }
  if (metrics?.available === false) return { label: 'No snapshot', tone: 'neutral' };
  if (metrics) return { label: 'Snapshot available', tone: 'positive' };
  return { label: 'Awaiting data', tone: 'neutral' };
}

export function HomeMetrics(telemetry: HomeTelemetry) {
  const { metrics, metricsStatus } = telemetry;
  const status = snapshotStatus(telemetry);
  const stockfish = stockfishMetric(telemetry);
  const showSkeleton =
    (metricsStatus === 'loading' || metricsStatus === 'idle') && !metrics;
  const hasRun = metrics !== null && metrics.available !== false;
  const reportedAt =
    metrics && isNumber(metrics.updated_at) && metrics.updated_at > 0
      ? metrics.updated_at * 1000
      : null;
  const receivedAt = telemetry.metricsUpdatedAt;

  return (
    <section className="home-section" aria-labelledby="home-metrics-title">
      <header className="home-section__header">
        <div>
          <p className="label home-section__eyebrow">01 · Telemetry</p>
          <h2 id="home-metrics-title">Current run</h2>
        </div>
        <StatusPill tone={status.tone}>{status.label}</StatusPill>
      </header>
      {showSkeleton ? (
        <div className="home-metrics__grid" aria-label="Loading metrics">
          {['Elo', 'Stockfish Elo', 'Games played', 'Win rate', 'Loss'].map((label) => (
            <div className="home-metric" key={label}>
              <p className="label home-metric__label">{label}</p>
              <Skeleton width="65%" height="2.75rem" />
              <Skeleton width="85%" height="0.75rem" />
            </div>
          ))}
        </div>
      ) : null}
      {!showSkeleton && !hasRun ? (
        <EmptyState
          title={
            metrics?.available === false
              ? 'No training run has reported'
              : 'Metrics unavailable'
          }
          description={
            metrics?.available === false
              ? 'The API is reachable, but no metrics snapshot exists yet. This is an empty state, not a zero-valued run.'
              : 'The backend did not return training metrics. Start the API and a training run, then retry.'
          }
          action={
            <Button
              variant="secondary"
              size="sm"
              onClick={() => {
                void telemetry.refreshMetrics();
                void telemetry.checkHealth();
              }}
            >
              Retry connection
            </Button>
          }
        />
      ) : null}
      {!showSkeleton && hasRun && metrics ? (
        <div className="home-metrics__grid">
          <Metric label="Elo" value={formatElo(metrics.elo)} hint="Arena rating" />
          <Metric
            label="Stockfish Elo"
            value={stockfish.value}
            hint={stockfish.hint}
          />
          <Metric
            label="Games played"
            value={formatGames(metrics.games_played)}
            hint="Self-play and gates"
          />
          <Metric
            label="Win rate"
            value={formatWinRate(metrics.win_rate)}
            hint="Latest reported window"
          />
          <Metric
            label="Loss"
            value={formatLoss(metrics.loss)}
            hint="Latest optimization"
          />
        </div>
      ) : null}
      <footer className="home-metrics__footer">
        <p className="label">
          Source · {metrics?.source ?? 'not connected'}
          {metrics?.champion ? ` · Champion ${metrics.champion}` : ''}
        </p>
        <p className="label muted">
          {reportedAt !== null
            ? `Reported ${formatTime(reportedAt)}`
            : receivedAt !== null
              ? `Received ${formatTime(receivedAt)}`
              : 'No snapshot received'}
          {' · '}An em dash means the run has not published that field.
        </p>
      </footer>
    </section>
  );
}