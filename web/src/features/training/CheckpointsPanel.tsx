import { Button, EmptyState, Skeleton, StatusPill } from '../../components/ui';
import type { ResourceStatus } from './useTrainingResources';
import { shortCheckpoint } from '../watch/time';
import type { MetricsSnapshot } from '../../lib/api';

interface Props {
  checkpoints: string[];
  status: ResourceStatus;
  error: string | null;
  snapshot: MetricsSnapshot | null;
  onRetry: () => void;
}

const MAX_FILES = 40;

export function CheckpointsPanel({ checkpoints, status, error, snapshot, onRetry }: Props) {
  const champion = snapshot?.champion?.replace(/\.pt$/i, '') ?? null;
  return (
    <section className="feature-section" aria-labelledby="training-checkpoints-title">
      <div className="feature-section__header">
        <div>
          <p className="label page__eyebrow">03 · Artifacts</p>
          <h2 className="feature-section__title" id="training-checkpoints-title">Checkpoints</h2>
        </div>
        <span className="label feature-section__meta">{checkpoints.length} files</span>
      </div>
      {status === 'loading' ? <Skeleton lines={4} /> : null}
      {status === 'error' ? (
        <div className="feature-error" role="alert">
          Checkpoint list unavailable: {error}
          <div style={{ marginTop: 'var(--space-3)' }}><Button size="sm" onClick={onRetry}>Retry</Button></div>
        </div>
      ) : null}
      {status === 'ready' && checkpoints.length === 0 ? (
        <EmptyState title="No checkpoint files" description="The checkpoint directory is empty or has not been created." />
      ) : null}
      {status === 'ready' && checkpoints.length > 0 ? (
        <ul className="feature-rule-list training-checkpoint-list">
          {checkpoints.slice(0, MAX_FILES).map((name) => {
            const normalized = name.replace(/\.pt$/i, '');
            const isChampion = champion === normalized;
            return (
              <li key={name} className="training-checkpoint-row">
                <span className="mono" title={name}>{shortCheckpoint(name)}</span>
                {isChampion ? <StatusPill tone="positive">Champion</StatusPill> : <span className="label feature-section__meta">.pt</span>}
              </li>
            );
          })}
        </ul>
      ) : null}
      {checkpoints.length > MAX_FILES ? <p className="feature-note">Showing {MAX_FILES} of {checkpoints.length} files.</p> : null}
    </section>
  );
}