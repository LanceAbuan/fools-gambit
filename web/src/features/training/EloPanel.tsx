import { useMemo, useState } from 'react';
import { BarChart, LineChart } from '../../components/charts';
import { Select } from '../../components/ui';
import type { MetricsSnapshot } from '../../lib/api';
import { checkpointElo, regimeBars, regimeNames } from './trainingFormat';

export function EloPanel({ snapshot }: { snapshot: MetricsSnapshot | null }) {
  const regimes = useMemo(() => regimeNames(snapshot), [snapshot]);
  const [chosen, setChosen] = useState<string | null>(null);
  const regime = chosen && regimes.includes(chosen) ? chosen : regimes[0] ?? null;
  const chart = useMemo(() => checkpointElo(snapshot, regime), [snapshot, regime]);
  const bars = useMemo(() => regimeBars(snapshot), [snapshot]);

  return (
    <section className="feature-section" aria-labelledby="training-elo-title">
      <div className="feature-section__header">
        <div>
          <p className="label page__eyebrow">02 · Ratings</p>
          <h2 className="feature-section__title" id="training-elo-title">Elo history</h2>
        </div>
        {regimes.length > 1 ? (
          <Select
            ariaLabel="Elo regime"
            value={regime ?? regimes[0] ?? ''}
            onValueChange={setChosen}
            options={regimes.map((name) => ({ value: name, label: name }))}
          />
        ) : null}
      </div>
      <LineChart
        points={chart.points}
        title="Checkpoint Elo observations"
        valueFormatter={(value) => Math.round(value).toString()}
        emptyMessage="No checkpoint Elo observations"
      />
      <p className="feature-note mono">Source · {chart.source}{chart.regime ? ` · regime ${chart.regime}` : ''}</p>
      <BarChart
        points={bars}
        title="Best recorded checkpoint Elo by regime"
        valueFormatter={(value) => Math.round(value).toString()}
        emptyMessage="No per-regime ratings"
      />
      <p className="feature-note">Bars use regime_elo when supplied, otherwise the best non-null checkpoint rating in the ledger replay.</p>
    </section>
  );
}
