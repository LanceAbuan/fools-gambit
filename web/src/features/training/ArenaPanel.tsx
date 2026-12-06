import { Button, EmptyState, Skeleton, StatusPill } from '../../components/ui';
import type { NormalizedArchiveEntry } from '../../lib/api';
import type { ResourceStatus } from './useTrainingResources';
import { formatDateTime, shortCheckpoint } from '../watch/time';

function raw(row: NormalizedArchiveEntry, key: string): unknown {
  return (row as unknown as Record<string, unknown>)[key];
}

function text(row: NormalizedArchiveEntry, key: string): string | null {
  const value = raw(row, key);
  return typeof value === 'string' && value.length > 0 ? value : null;
}

function number(row: NormalizedArchiveEntry, key: string): number | null {
  const value = raw(row, key);
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function score(wins: number, draws: number, losses: number): string {
  const total = wins + draws + losses;
  return total > 0 ? ((wins + draws * 0.5) / total).toFixed(3) : '—';
}

interface Props {
  rows: NormalizedArchiveEntry[];
  status: ResourceStatus;
  error: string | null;
  onRetry: () => void;
}

export function ArenaPanel({ rows, status, error, onRetry }: Props) {
  return (
    <section className="feature-section" aria-labelledby="training-arena-title">
      <div className="feature-section__header">
        <div>
          <p className="label page__eyebrow">04 · Arena</p>
          <h2 className="feature-section__title" id="training-arena-title">Gate ledger</h2>
        </div>
        <span className="label feature-section__meta">{rows.length} rows</span>
      </div>
      {status === 'loading' ? <Skeleton lines={5} /> : null}
      {status === 'error' ? (
        <div className="feature-error" role="alert">
          Arena ledger unavailable: {error}
          <div style={{ marginTop: 'var(--space-3)' }}><Button size="sm" onClick={onRetry}>Retry</Button></div>
        </div>
      ) : null}
      {status === 'ready' && rows.length === 0 ? (
        <EmptyState title="No arena rows" description="No gate matches have been recorded in the ledger." />
      ) : null}
      {status === 'ready' && rows.length > 0 ? (
        <ul className="feature-rule-list">
          {rows.map((row, index) => {
            const ckpt = text(row, 'ckpt') ?? text(row, 'checkpoint') ?? 'unknown checkpoint';
            const opponent = text(row, 'opponent') ?? 'unknown opponent';
            const wins = number(row, 'wins');
            const draws = number(row, 'draws');
            const games = number(row, 'games');
            const losses =
              number(row, 'losses') ??
              (wins !== null && draws !== null && games !== null
                ? Math.max(0, games - wins - draws)
                : null);
            const elo = number(row, 'elo');
            const rated = raw(row, 'promoted') === true;
            const ts = raw(row, 'ts');
            const scoreline =
              wins !== null && draws !== null && losses !== null
                ? `${wins}W ${draws}D ${losses}L · ${score(wins, draws, losses)}`
                : 'Score unavailable';
            return (
              <li className="training-arena-row" key={`${ckpt}-${opponent}-${String(ts)}-${index}`}>
                <div>
                  <div className="mono">{shortCheckpoint(ckpt)} vs {shortCheckpoint(opponent)}</div>
                  <div className="label feature-section__meta">
                    {formatDateTime(typeof ts === 'number' || typeof ts === 'string' ? ts : null)}
                    {text(row, 'regime') ? ` · ${text(row, 'regime')}` : ''}
                  </div>
                </div>
                <div className="training-arena-row__score mono">
                  {scoreline}
                  <span>{elo === null ? 'Elo —' : `Elo ${Math.round(elo)}`}</span>
                </div>
                <StatusPill tone={rated ? 'info' : 'neutral'}>{rated ? 'Rated' : 'No rating'}</StatusPill>
              </li>
            );
          })}
        </ul>
      ) : null}
    </section>
  );
}