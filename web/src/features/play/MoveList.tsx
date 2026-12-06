import { useEffect, useMemo, useRef } from 'react';

interface MoveRow {
  number: number;
  white: string;
  black: string | null;
  whitePly: number;
  blackPly: number | null;
}

export interface MoveListProps {
  moves: string[];
}

export function MoveList({ moves }: MoveListProps) {
  const rows = useMemo<MoveRow[]>(() => {
    const result: MoveRow[] = [];
    for (let index = 0; index < moves.length; index += 2) {
      result.push({
        number: index / 2 + 1,
        white: moves[index] ?? '',
        black: moves[index + 1] ?? null,
        whitePly: index,
        blackPly: index + 1 < moves.length ? index + 1 : null,
      });
    }
    return result;
  }, [moves]);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: 'nearest' });
  }, [moves.length]);

  return (
    <section className="play-panel play-moves" aria-labelledby="move-list-heading">
      <div className="play-panel__header">
        <h2 id="move-list-heading" className="play-panel__title">Moves</h2>
        <span className="label muted">{moves.length} ply</span>
      </div>
      {rows.length === 0 ? (
        <p className="play-moves__empty muted">No moves yet.</p>
      ) : (
        <div className="play-moves__scroll" tabIndex={0} role="region" aria-label="Move list">
          <table className="play-moves__table">
            <caption className="play-moves__caption">Game moves in standard algebraic notation</caption>
            <thead>
              <tr>
                <th scope="col">#</th>
                <th scope="col">White</th>
                <th scope="col">Black</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.number}>
                  <th scope="row">{row.number}</th>
                  <td data-current={row.whitePly === moves.length - 1 || undefined}>
                    {row.white}
                  </td>
                  <td
                    data-current={
                      row.blackPly !== null && row.blackPly === moves.length - 1
                        ? true
                        : undefined
                    }
                  >
                    {row.black ?? ''}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div ref={endRef} />
        </div>
      )}
    </section>
  );
}