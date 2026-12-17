import { describe, expect, it } from 'vitest';
import type { MetricsSnapshot } from '../../lib/api';
import { checkpointElo, regimeBars } from './trainingFormat';

function metrics(overrides: Partial<MetricsSnapshot>): MetricsSnapshot {
  return { ...overrides } as MetricsSnapshot;
}

describe('trainingFormat regime filtering', () => {
  it('filters empty and whitespace regime labels from direct regime_elo bars', () => {
    const bars = regimeBars(
      metrics({
        regime_elo: { '': 100, '   ': 200, scratch: 1200 },
      }),
    );
    expect(bars).toEqual([{ label: 'scratch', value: 1200 }]);
  });

  it('filters empty and whitespace regime labels from elo_by_regime fallback bars', () => {
    const bars = regimeBars(
      metrics({
        regime_elo: { ' ': 1500 },
        elo_by_regime: {
          '': { 'ckpt-1': 999 },
          '  ': { 'ckpt-2': 1000 },
          scratch: { 'ckpt-1': 1100, 'ckpt-2': 1300 },
        },
      }),
    );
    expect(bars).toEqual([{ label: 'scratch', value: 1300 }]);
  });

  it('does not attach a regime label to a global checkpoints fallback', () => {
    const snapshot = metrics({
      regime_elo: { scratch: 1250 },
      elo_by_regime: { blitz: { 'ckpt-1': 1100 } },
      checkpoints: { 'ckpt-1': 1100, 'ckpt-2': 1200 },
    });
    const chart = checkpointElo(snapshot, 'scratch');
    expect(chart.points.map((point) => point.value)).toEqual([1100, 1200]);
    expect(chart.source).toBe('metrics.checkpoints');
    expect(chart.regime).toBeNull();
  });

  it('attaches the regime label only when regime-specific elo_by_regime points exist', () => {
    const snapshot = metrics({
      regime_elo: { scratch: 1111 },
      elo_by_regime: { scratch: { 'ckpt-1': 1111, 'ckpt-0': null } },
      checkpoints: { 'ckpt-1': 999, 'ckpt-2': 1000 },
    });
    const chart = checkpointElo(snapshot, 'scratch');
    expect(chart.points.map((point) => point.value)).toEqual([1111]);
    expect(chart.source).toBe('arena ledger replay');
    expect(chart.regime).toBe('scratch');
  });

  it('falls back without a regime label when the selected regime has no finite points', () => {
    const snapshot = metrics({
      regime_elo: { scratch: 1200 },
      elo_by_regime: { scratch: { 'ckpt-1': null } },
      checkpoints: { 'ckpt-1': 1000 },
    });
    const chart = checkpointElo(snapshot, 'scratch');
    expect(chart.points.map((point) => point.value)).toEqual([1000]);
    expect(chart.source).toBe('metrics.checkpoints');
    expect(chart.regime).toBeNull();
  });
});
