import { BarChart3, RefreshCw, ShieldCheck } from 'lucide-react';
import { Button, Skeleton, StatusPill, type StatusTone } from '../../components/ui';
import { useStockfishElo } from './useStockfishElo';

function integer(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value)
    ? Math.round(value).toLocaleString()
    : '—';
}

function pct(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value)
    ? `${(value * 100).toFixed(1)}%`
    : '—';
}

function statusCopy(
  data: ReturnType<typeof useStockfishElo>['data'],
  status: ReturnType<typeof useStockfishElo>['status'],
  error: string | null,
): { label: string; tone: StatusTone; note: string } {
  if (status === 'loading' && !data) {
    return {
      label: 'Loading',
      tone: 'info',
      note: 'Checking the Stockfish calibration feed.',
    };
  }
  if (status === 'error' && !data) {
    return {
      label: 'Feed unavailable',
      tone: 'warning',
      note: error ?? 'The Stockfish Elo endpoint did not respond.',
    };
  }
  if (!data) {
    return {
      label: 'Pending',
      tone: 'neutral',
      note: 'No external benchmark has been reported yet.',
    };
  }
  if (data.status === 'estimated' && typeof data.elo === 'number') {
    return {
      label: 'Stockfish calibrated',
      tone: 'positive',
      note: data.note ?? 'Fitted from champion-vs-Stockfish games against a calibrated rung ladder.',
    };
  }
  if (data.status === 'estimated' && data.bound) {
    return {
      label: data.bound.kind === 'upper' ? 'Upper bound' : 'Lower bound',
      tone: 'info',
      note: data.note ?? 'Every game landed on one side of the ladder; the displayed value is an honest bound.',
    };
  }
  if (data.status === 'binary_missing') {
    return {
      label: 'Stockfish missing',
      tone: 'warning',
      note: data.note || 'No Stockfish binary is resolvable on the server.',
    };
  }
  if (data.status === 'unmeasured') {
    return {
      label: data.available ? 'Benchmark pending' : 'Stockfish missing',
      tone: data.available ? 'neutral' : 'warning',
      note:
        data.note ||
        (data.available
          ? 'Run the Stockfish benchmark to place the champion on an absolute Elo scale.'
          : 'Place stockfish.exe in tools/ or set FSG_STOCKFISH, then run the benchmark.'),
    };
  }
  return {
    label: 'Unavailable',
    tone: 'warning',
    note: data.note || 'The calibration feed could not be read.',
  };
}

export function StockfishPanel({ refreshKey }: { refreshKey: unknown }) {
  const { data, status, error, refresh } = useStockfishElo(refreshKey);
  const copy = statusCopy(data, status, error);
  const hasPoint = data?.status === 'estimated' && typeof data.elo === 'number';
  const hasBound = data?.status === 'estimated' && data.bound !== null && data.bound !== undefined;
  const headline = hasPoint
    ? integer(data?.elo)
    : hasBound
      ? `${data?.bound?.kind === 'upper' ? '≤' : '≥'} ${integer(data?.bound?.elo)}`
      : '—';
  const ci = data?.ci95;

  return (
    <section className="feature-section stockfish-panel" aria-labelledby="training-stockfish-title">
      <div className="feature-section__header">
        <div>
          <p className="label page__eyebrow">03 · External rating</p>
          <h2 className="feature-section__title" id="training-stockfish-title">
            Stockfish Elo
          </h2>
        </div>
        <StatusPill tone={copy.tone}>{copy.label}</StatusPill>
      </div>

      {status === 'loading' && !data ? <Skeleton lines={4} /> : null}

      {data ? (
        <>
          <div className="stockfish-panel__hero">
            <div className="stockfish-panel__mark" aria-hidden="true">
              <BarChart3 size={22} strokeWidth={1.7} />
            </div>
            <div className="stockfish-panel__readout">
              <span className="stockfish-panel__value">{headline}</span>
              <span className="stockfish-panel__unit">
                {hasPoint ? 'estimated Elo' : hasBound ? 'bound' : 'not measured'}
              </span>
            </div>
            {hasPoint && ci ? (
              <p className="stockfish-panel__ci">
                95% CI {integer(ci[0])}–{integer(ci[1])}
              </p>
            ) : null}
          </div>

          {typeof data.score_rate === 'number' || typeof data.games === 'number' ? (
            <dl className="stockfish-panel__facts">
              <div>
                <dt>Score</dt>
                <dd>{pct(data.score_rate)}</dd>
              </div>
              <div>
                <dt>Games</dt>
                <dd>{typeof data.games === 'number' ? data.games : '—'}</dd>
              </div>
              <div>
                <dt>Sims</dt>
                <dd>{typeof data.sims === 'number' ? data.sims : '—'}</dd>
              </div>
            </dl>
          ) : null}

          {data.rungs && data.rungs.length > 0 ? (
            <ul className="stockfish-panel__rungs" aria-label="Stockfish rung results">
              {data.rungs.map((rung) => (
                <li key={rung.preset}>
                  <div>
                    <span className="stockfish-panel__rung-name">{rung.preset}</span>
                    <span className="stockfish-panel__rung-elo">
                      opp {integer(rung.opponent_elo)}
                    </span>
                  </div>
                  <div className="stockfish-panel__rung-score">
                    <span>
                      {rung.wins}W {rung.draws}D {rung.losses}L
                    </span>
                    <span>{pct(rung.score_rate)}</span>
                  </div>
                </li>
              ))}
            </ul>
          ) : null}

          <p className="feature-note">{copy.note}</p>
          <div className="stockfish-panel__footer">
            <span className="feature-note mono">
              {data.checkpoint ? `checkpoint ${data.checkpoint}` : 'no checkpoint'}
              {data.updated_at ? ` · ${new Date(data.updated_at * 1000).toLocaleDateString()}` : ''}
            </span>
            <Button
              variant="ghost"
              size="sm"
              loading={status === 'loading'}
              onClick={() => void refresh()}
            >
              <RefreshCw size={13} aria-hidden="true" />
              Refresh
            </Button>
          </div>
        </>
      ) : (
        <>
          <div className="stockfish-panel__empty">
            <div className="stockfish-panel__mark" aria-hidden="true">
              <ShieldCheck size={22} strokeWidth={1.7} />
            </div>
            <p className="feature-note">{copy.note}</p>
          </div>
          <div className="stockfish-panel__footer">
            <span className="feature-note mono">
              {status === 'loading'
                ? 'checking Stockfish availability'
                : status === 'error'
                  ? 'Stockfish feed unreachable'
                  : 'awaiting first calibrated benchmark'}
            </span>
            <Button
              variant="ghost"
              size="sm"
              loading={status === 'loading'}
              onClick={() => void refresh()}
            >
              <RefreshCw size={13} aria-hidden="true" />
              Refresh
            </Button>
          </div>
        </>
      )}
    </section>
  );
}
