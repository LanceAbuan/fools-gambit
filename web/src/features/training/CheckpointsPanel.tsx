import { Button, EmptyState, Skeleton, StatusPill } from '../../components/ui';
import type { ResourceStatus } from './useTrainingResources';
import { shortCheckpoint } from '../watch/time';
import type { CheckpointEntry, MetricsSnapshot } from '../../lib/api';

interface Props {
  checkpoints: CheckpointEntry[];
  status: ResourceStatus;
  error: string | null;
  snapshot: MetricsSnapshot | null;
  onRetry: () => void;
}

const MAX_FILES = 40;

export function CheckpointsPanel({ checkpoints, status, error, snapshot, onRetry }: Props) {
  const champion = snapshot?.champion?.replace(/\.pt$/i, '') ?? null;
  // The registry lists every published manifest bundle, so older generations
  // of the same checkpoint tag repeat. Keep one row per tag (channel head /
  // newest first, preserving the registry sort) so champion and history read
  // like a ladder instead of a wall of duplicates.
  const seen = new Set<string>();
  const unique = checkpoints.filter((entry) => {
    const key = (entry.tag || entry.name || entry.model_id || entry.checkpoint || 'unknown')
      .replace(/\.pt$/i, '')
      .toLowerCase();
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  return (
    <section className="feature-section" aria-labelledby="training-checkpoints-title">
      <div className="feature-section__header">
        <div>
          <p className="label page__eyebrow">04 · Artifacts</p>
          <h2 className="feature-section__title" id="training-checkpoints-title">Checkpoints</h2>
        </div>
        <span className="label feature-section__meta">{unique.length} models</span>
      </div>
      {status === 'loading' && checkpoints.length === 0 ? <Skeleton lines={4} /> : null}
      {status === 'error' ? (
        <div className="feature-error" role="alert">
          Checkpoint list unavailable: {error}
          <div style={{ marginTop: 'var(--space-3)' }}><Button size="sm" onClick={onRetry}>Retry</Button></div>
        </div>
      ) : null}
      {status === 'ready' && checkpoints.length === 0 ? (
        <EmptyState title="No checkpoint files" description="The checkpoint directory is empty or has not been created." />
      ) : null}
      {unique.length > 0 ? (
        <ul className="feature-rule-list training-checkpoint-list">
          {unique.slice(0, MAX_FILES).map((entry, index) => {
            const name = entry.tag || entry.name || entry.model_id || 'unknown';
            const normalized = name.replace(/\.pt$/i, '');
            const isChampion = entry.is_channel_head === true || champion === normalized;
            return (
              <li key={entry.model_id ?? entry.checkpoint ?? `${name}-${index}`} className="training-checkpoint-row">
                <span className="mono" title={entry.checkpoint ?? name}>{shortCheckpoint(name)}</span>
                {isChampion ? (
                  <StatusPill tone="positive">Champion</StatusPill>
                ) : (
                  <span className="label feature-section__meta">{entry.source ?? '.pt'}</span>
                )}
              </li>
            );
          })}
        </ul>
      ) : null}
      {unique.length > MAX_FILES ? <p className="feature-note">Showing {MAX_FILES} of {unique.length} models.</p> : null}
    </section>
  );
}