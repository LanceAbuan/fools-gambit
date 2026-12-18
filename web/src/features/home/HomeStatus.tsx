import type { ReactNode } from 'react';
import { Button, StatusPill, type StatusTone } from '../../components/ui';
import type { SocketState } from '../../lib/ws';
import type { HealthState, HomeTelemetry } from './useHomeTelemetry';

const HEALTH_STATUS: Record<HealthState, { label: string; tone: StatusTone }> = {
  checking: { label: 'Checking', tone: 'info' },
  online: { label: 'API online', tone: 'positive' },
  degraded: { label: 'API degraded', tone: 'warning' },
  offline: { label: 'API unreachable', tone: 'danger' },
};

const SOCKET_STATUS: Record<SocketState, { label: string; tone: StatusTone }> = {
  idle: { label: 'Idle', tone: 'neutral' },
  connecting: { label: 'Connecting', tone: 'info' },
  open: { label: 'Live', tone: 'live' },
  backoff: { label: 'Reconnecting', tone: 'warning' },
  disposed: { label: 'Closed', tone: 'neutral' },
};

function StatusRow({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="home-status__row">
      <dt className="home-status__term">{label}</dt>
      <dd className="home-status__value">{children}</dd>
    </div>
  );
}

function trainingStatus(telemetry: HomeTelemetry): {
  label: string;
  tone: StatusTone;
  pulse: boolean;
} {
  const { metrics, metricsStatus, healthState, socketState } = telemetry;
  if (healthState === 'offline' && socketState !== 'open') {
    return { label: 'Status unknown', tone: 'neutral', pulse: false };
  }
  if (metrics?.available === false) {
    return { label: 'No run reporting', tone: 'neutral', pulse: false };
  }
  if (metrics?.trainer_alive === true) {
    return {
      label: metrics.gate_in_progress === true ? 'Arena gate' : 'Trainer live',
      tone: 'live',
      pulse: true,
    };
  }
  if (metricsStatus === 'loading' && !metrics) {
    return { label: 'Checking', tone: 'info', pulse: false };
  }
  if (metricsStatus === 'error' && !metrics) {
    return { label: 'Metrics unavailable', tone: 'warning', pulse: false };
  }
  if (metrics?.trainer_alive === false) {
    return { label: 'Trainer idle', tone: 'neutral', pulse: false };
  }
  return { label: 'Awaiting telemetry', tone: 'neutral', pulse: false };
}

function formatTime(value: number | null): string {
  if (value === null) return 'Not checked yet';
  return new Intl.DateTimeFormat(undefined, {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  }).format(value);
}

export function HomeStatus(telemetry: HomeTelemetry) {
  const health = HEALTH_STATUS[telemetry.healthState];
  const connection = SOCKET_STATUS[telemetry.socketState];
  const training = trainingStatus(telemetry);
  const metricRunId = telemetry.metrics?.run_id;
  const runId =
    metricRunId && metricRunId.trim().length > 0
      ? metricRunId
      : telemetry.runId && telemetry.runId.trim().length > 0
        ? telemetry.runId
        : null;
  const checks = telemetry.health?.checks;

  return (
    <aside className="home-status" aria-label="Live system status">
      <div className="home-status__header">
        <h2 className="label">System status</h2>
        <div className="home-status__header-actions">
          <span className="label muted">{formatTime(telemetry.healthCheckedAt)}</span>
          <Button
            variant="ghost"
            size="sm"
            loading={telemetry.healthState === 'checking'}
            onClick={() => void telemetry.checkHealth()}
          >
            Retry health
          </Button>
        </div>
      </div>
      <dl className="home-status__list">
        <StatusRow label="Backend">
          <StatusPill tone={health.tone}>{health.label}</StatusPill>
        </StatusRow>
        <StatusRow label="Realtime">
          <StatusPill tone={connection.tone} pulse={telemetry.socketState === 'open'}>
            {connection.label}
          </StatusPill>
        </StatusRow>
        <StatusRow label="Training">
          <StatusPill tone={training.tone} pulse={training.pulse}>
            {training.label}
          </StatusPill>
        </StatusRow>
      </dl>
      {checks ? (
        <ul className="home-status__checks" aria-label="Backend health checks">
          <li>
            <span className="label">Database</span>
            <span className={checks.db ? 'home-status__ok' : 'home-status__bad'}>
              {checks.db ? 'Reachable' : 'Unavailable'}
            </span>
          </li>
          <li>
            <span className="label">Disk</span>
            <span>{checks.disk_free_gb.toFixed(1)} GB free</span>
          </li>
          <li>
            <span className="label">Champion</span>
            <span>{checks.champion ? 'Loaded' : 'Not loaded'}</span>
          </li>
          <li>
            <span className="label">Stockfish</span>
            <span className={checks.stockfish ? 'home-status__ok' : 'home-status__bad'}>
              {checks.stockfish ? 'Ready' : 'Missing'}
            </span>
          </li>
        </ul>
      ) : null}
      {telemetry.healthError ? (
        <p className="home-status__message" role="status">
          {telemetry.healthError}
        </p>
      ) : null}
      <div className="home-status__run">
        <p className="label">Run scope</p>
        <p className="home-status__run-id">{runId ?? 'No run id reported'}</p>
        <p className="home-status__message">
          {telemetry.socketState === 'open'
            ? `${telemetry.activeLiveGames} live boards · ${telemetry.activeLobbyGames} lobby games`
            : 'Live counts resume when the socket connects.'}
        </p>
        <p className="home-status__journal">
          {telemetry.socketState === 'open'
            ? (telemetry.latestLogMessage ?? 'No journal lines received yet.')
            : 'Journal stream offline.'}
        </p>
      </div>
    </aside>
  );
}
