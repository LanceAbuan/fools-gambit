import { ChartEmpty } from './ChartEmpty';
import './chart.css';

export interface BarChartPoint {
  label: string;
  value: number;
  detail?: string;
}

export interface BarChartProps {
  points: BarChartPoint[];
  title: string;
  valueFormatter?: (value: number) => string;
  emptyMessage?: string;
}

const WIDTH = 640;
const LEFT = 132;
const RIGHT = 62;
const ROW = 34;
const TOP = 12;

function defaultFormat(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

export function BarChart({
  points,
  title,
  valueFormatter = defaultFormat,
  emptyMessage = 'No numeric observations available',
}: BarChartProps) {
  const valid = points.filter((point) => Number.isFinite(point.value));
  if (valid.length === 0) return <ChartEmpty message={emptyMessage} />;

  const height = TOP * 2 + valid.length * ROW;
  const plotWidth = WIDTH - LEFT - RIGHT;
  const values = valid.map((point) => point.value);
  const min = Math.min(0, ...values);
  const max = Math.max(0, ...values);
  const range = max - min || 1;
  const x = (value: number) => LEFT + ((value - min) / range) * plotWidth;
  const zero = x(0);

  return (
    <div className="ui-chart">
      <svg
        className="ui-chart__svg"
        viewBox={`0 0 ${WIDTH} ${height}`}
        role="img"
        aria-label={title}
        preserveAspectRatio="xMidYMid meet"
      >
        <title>{title}</title>
        {valid.map((point, index) => {
          const y = TOP + index * ROW;
          const end = x(point.value);
          return (
            <g key={`${point.label}-${index}`}>
              <text className="ui-chart__axis-label" x={LEFT - 10} y={y + 18} textAnchor="end">
                {point.label}
              </text>
              <rect
                className="ui-chart__bar-track"
                x={LEFT}
                y={y + 4}
                width={plotWidth}
                height={16}
                rx={1}
              />
              <rect
                className="ui-chart__bar"
                x={Math.min(zero, end)}
                y={y + 4}
                width={Math.max(1, Math.abs(end - zero))}
                height={16}
                rx={1}
              >
                <title>{`${point.label}: ${valueFormatter(point.value)}${point.detail ? ` · ${point.detail}` : ''}`}</title>
              </rect>
              <text className="ui-chart__axis-label" x={WIDTH - RIGHT + 8} y={y + 17}>
                {valueFormatter(point.value)}
              </text>
            </g>
          );
        })}
        <line
          className="ui-chart__grid-line"
          x1={zero}
          x2={zero}
          y1={TOP}
          y2={height - TOP}
        />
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