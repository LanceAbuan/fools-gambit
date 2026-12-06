import './chart.css';

export function ChartEmpty({ message }: { message: string }) {
  return (
    <div className="ui-chart__empty" role="status">
      {message}
    </div>
  );
}