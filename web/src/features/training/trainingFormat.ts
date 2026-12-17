import type { MetricsSnapshot } from '../../lib/api';
import type { LineChartPoint } from '../../components/charts';
import { checkpointOrdinal, shortCheckpoint, toEpochMs } from '../watch/time';

export function metricNumber(value: number | null | undefined): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function formatMetric(value: number | null | undefined, digits = 0): string {
  const number = metricNumber(value);
  if (number === null) return '—';
  return number.toLocaleString('en-US', {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });
}

export function formatPercent(value: number | null | undefined): string {
  const number = metricNumber(value);
  return number === null ? '—' : `${(number * 100).toFixed(1)}%`;
}

export function isMetricsUnavailable(snapshot: MetricsSnapshot | null): boolean {
  return !snapshot || snapshot.available === false;
}

export function checkpointElo(
  snapshot: MetricsSnapshot | null,
  regime?: string | null,
): { points: LineChartPoint[]; source: string } {
  if (!snapshot) return { points: [], source: 'No metrics snapshot' };
  if (regime && snapshot.elo_by_regime && regime in snapshot.elo_by_regime) {
    const entries = Object.entries(snapshot.elo_by_regime[regime] ?? {})
      .filter((entry): entry is [string, number] => typeof entry[1] === 'number' && Number.isFinite(entry[1]))
      .sort(([a], [b]) => checkpointOrdinal(a) - checkpointOrdinal(b))
      .map(([tag, value]) => ({
        label: shortCheckpoint(tag),
        value,
        detail: tag,
        highlight: tag === snapshot.champion,
      }));
    return { points: entries, source: `arena ledger replay · ${regime}` };
  }
  const direct = Object.entries(snapshot.checkpoints ?? {})
    .filter((entry): entry is [string, number] => typeof entry[1] === 'number' && Number.isFinite(entry[1]))
    .sort(([a], [b]) => checkpointOrdinal(a) - checkpointOrdinal(b))
    .map(([tag, value]) => ({
      label: shortCheckpoint(tag),
      value,
      detail: tag,
      highlight: tag === snapshot.champion,
    }));
  if (direct.length > 0) return { points: direct, source: 'metrics.checkpoints' };

  const regimes = snapshot.elo_by_regime ?? {};
  const tags = new Map<string, number>();
  for (const entries of Object.values(regimes)) {
    for (const [tag, value] of Object.entries(entries)) {
      if (typeof value === 'number' && Number.isFinite(value)) tags.set(tag, value);
    }
  }
  return {
    points: [...tags.entries()]
      .sort(([a], [b]) => checkpointOrdinal(a) - checkpointOrdinal(b))
      .map(([tag, value]) => ({
        label: shortCheckpoint(tag),
        value,
        detail: tag,
        highlight: tag === snapshot.champion,
      })),
    source: 'arena ledger replay (elo_by_regime)',
  };
}

export function regimeNames(snapshot: MetricsSnapshot | null): string[] {
  if (!snapshot) return [];
  return [
    ...new Set([
      ...Object.keys(snapshot.elo_by_regime ?? {}),
      ...Object.keys(snapshot.regime_elo ?? {}),
    ]),
  ]
    .filter((name) => name.trim().length > 0)
    .sort();
}

export function regimeBars(snapshot: MetricsSnapshot | null): { label: string; value: number }[] {
  if (!snapshot) return [];
  const direct = Object.entries(snapshot.regime_elo ?? {})
    .filter((entry): entry is [string, number] => typeof entry[1] === 'number' && Number.isFinite(entry[1]));
  if (direct.length > 0) return direct.map(([label, value]) => ({ label, value }));

  const bars: { label: string; value: number }[] = [];
  for (const [regime, entries] of Object.entries(snapshot.elo_by_regime ?? {})) {
    const values = Object.values(entries).filter(
      (value): value is number => typeof value === 'number' && Number.isFinite(value),
    );
    if (values.length > 0) bars.push({ label: regime, value: Math.max(...values) });
  }
  return bars.sort((a, b) => a.label.localeCompare(b.label));
}

export function lastArenaLabel(snapshot: MetricsSnapshot | null): string {
  const timestamp = toEpochMs(snapshot?.last_arena_ts);
  return timestamp === null ? 'no arena timestamp' : `arena ${new Date(timestamp).toLocaleString()}`;
}

export { formatDateTime, shortCheckpoint, toEpochMs } from '../watch/time';