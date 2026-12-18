import { useId } from 'react';
import { ChartEmpty } from './ChartEmpty';
import './chart.css';

export interface LineChartPoint {
  label: string;
  value: number;
  detail?: string;
  highlight?: boolean;
}

export interface LineChartProps {
  points: LineChartPoint[];
  title: string;
  valueFormatter?: (value: number) => string;
  emptyMessage?: string;
}

const WIDTH = 640;
const HEIGHT = 250;
const MARGIN = { top: 18, right: 18, bottom: 38, left: 58 };

function defaultFormat(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

export function LineChart({
  points,
  title,
  valueFormatter = defaultFormat,
  emptyMessage = 'No numeric observations available',
}: LineChartProps) {
  const gradientId = useId().replace(/:/g, '');
  const valid = points.filter((point) => Number.isFinite(point.value));
  if (valid.length === 0) return <ChartEmpty message={emptyMessage} />;

  const plotWidth = WIDTH - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  const values = valid.map((point) => point.value);
  const rawMin = Math.min(...values);
  const rawMax = Math.max(...values);
  const padding = rawMin === rawMax ? Math.max(1, Math.abs(rawMin) * 0.04) : 0;
  const min = rawMin - padding;
  const max = rawMax + padding;
  const range = max - min || 1;
  const x = (index: number) =>
    MARGIN.left + (valid.length === 1 ? plotWidth / 2 : (index / (valid.length - 1)) * plotWidth);
  const y = (value: number) => MARGIN.top + ((max - value) / range) * plotHeight;
  const path = valid
    .map((point, index) => `${index === 0 ? 'M' : 'L'} ${x(index).toFixed(2)} ${y(point.value).toFixed(2)}`)
    .join(' ');
  const baseline = MARGIN.top + plotHeight;
  const areaPath = `${path} L ${x(valid.length - 1).toFixed(2)} ${baseline.toFixed(2)} L ${x(0).toFixed(2)} ${baseline.toFixed(2)} Z`;
  const ticks = [max, min + range / 2, min];
  const labelIndexes = [...new Set([0, Math.floor((valid.length - 1) / 2), valid.length - 1])];

  return (
    <div className="ui-chart">
      <svg
        className="ui-chart__svg"
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label={title}
        preserveAspectRatio="xMidYMid meet"
      >
        <title>{title}</title>
        <defs>
          <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--color-accent)" stopOpacity="0.26" />
            <stop offset="100%" stopColor="var(--color-accent)" stopOpacity="0" />
          </linearGradient>
        </defs>
        {ticks.map((tick, index) => (
          <g key={`${tick}-${index}`}>
            <line
              className="ui-chart__grid-line"
              x1={MARGIN.left}
              x2={WIDTH - MARGIN.right}
              y1={y(tick)}
              y2={y(tick)}
            />
            <text
              className="ui-chart__axis-label"
              x={MARGIN.left - 9}
              y={y(tick) + 3}
              textAnchor="end"
            >
              {valueFormatter(tick)}
            </text>
          </g>
        ))}
        <path className="ui-chart__area" fill={`url(#${gradientId})`} d={areaPath} />
        <path className="ui-chart__series" d={path} />
        {valid.map((point, index) => (
          <circle
            key={`${point.label}-${index}`}
            className={`ui-chart__point${point.highlight ? ' ui-chart__point--highlight' : ''}`}
            cx={x(index)}
            cy={y(point.value)}
            r={point.highlight ? 5 : 3.5}
          >
            <title>{`${point.label}: ${valueFormatter(point.value)}${point.detail ? ` · ${point.detail}` : ''}`}</title>
          </circle>
        ))}
        {labelIndexes.map((index) => {
          const point = valid[index];
          if (!point) return null;
          return (
            <text
              key={`${point.label}-${index}`}
              className="ui-chart__axis-label"
              x={x(index)}
              y={HEIGHT - 12}
              textAnchor={index === 0 ? 'start' : index === valid.length - 1 ? 'end' : 'middle'}
            >
              {point.label}
            </text>
          );
        })}
      </svg>
      <table className="sr-only">
        <caption>{title} data</caption>
        <thead>
          <tr>
            <th scope="col">Label</th>
            <th scope="col">Value</th>
            <th scope="col">Detail</th>
          </tr>
        </thead>
        <tbody>
          {valid.map((point, index) => (
            <tr key={`${point.label}-${index}`}>
              <th scope="row">{point.label}</th>
              <td>{valueFormatter(point.value)}</td>
              <td>{point.detail ?? ''}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}