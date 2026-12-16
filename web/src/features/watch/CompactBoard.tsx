import type { CSSProperties } from 'react';
import './watch.css';

const GLYPHS: Record<string, string> = {
  k: '♚',
  q: '♛',
  r: '♜',
  b: '♝',
  n: '♞',
  p: '♟',
};

const PIECE_NAMES: Record<string, string> = {
  p: 'pawn',
  n: 'knight',
  b: 'bishop',
  r: 'rook',
  q: 'queen',
  k: 'king',
};

interface Square {
  name: string;
  piece: string | null;
  pieceType: string | null;
  color: 'white' | 'black' | null;
}

function parsePosition(fen: string): { squares: Square[]; turn: string } | null {
  const [placement, turn = ''] = fen.trim().split(/\s+/);
  if (!placement) return null;
  const ranks = placement.split('/');
  if (ranks.length !== 8) return null;
  const squares: Square[] = [];
  for (let row = 0; row < 8; row += 1) {
    const rank = ranks[row];
    if (!rank) return null;
    const rankSquares: Square[] = [];
    for (const char of rank) {
      if (/[1-8]/.test(char)) {
        for (let count = 0; count < Number(char); count += 1) {
          const file = rankSquares.length;
          rankSquares.push({
            name: `${String.fromCharCode(97 + file)}${8 - row}`,
            piece: null,
            pieceType: null,
            color: null,
          });
        }
        continue;
      }
      if (!/[prnbqkPRNBQK]/.test(char) || rankSquares.length > 7) return null;
      const file = rankSquares.length;
      rankSquares.push({
        name: `${String.fromCharCode(97 + file)}${8 - row}`,
        piece: GLYPHS[char.toLowerCase()] ?? null,
        pieceType: PIECE_NAMES[char.toLowerCase()] ?? null,
        color: char === char.toUpperCase() ? 'white' : 'black',
      });
    }
    if (rankSquares.length !== 8) return null;
    squares.push(...rankSquares);
  }
  return squares.length === 64 ? { squares, turn } : null;
}

export interface CompactBoardProps {
  fen: string | null;
  lastMove?: string | null;
  label?: string;
}

export function CompactBoard({ fen, lastMove, label }: CompactBoardProps) {
  if (!fen) {
    return <div className="compact-board compact-board--empty">No position received</div>;
  }
  const position = parsePosition(fen);
  if (!position) {
    return <div className="compact-board compact-board--empty">Position data unavailable</div>;
  }
  const from = lastMove?.slice(0, 2);
  const to = lastMove?.slice(2, 4);
  const turnLabel = position.turn === 'w' ? 'white to move' : position.turn === 'b' ? 'black to move' : 'side unknown';
  const piecesLabel =
    position.squares
      .filter((square) => square.piece && square.color && square.pieceType)
      .map((square) => `${square.color} ${square.pieceType} ${square.name}`)
      .join(', ') || 'none';

  return (
    <div
      className="compact-board"
      role="img"
      aria-label={`${label ? `${label}. ` : ''}Chess position, ${turnLabel}${lastMove ? `, last move ${lastMove}` : ''}. Pieces: ${piecesLabel}`}
    >
      <div className="compact-board__grid" aria-hidden="true">
        {position.squares.map((square, index) => {
          const row = Math.floor(index / 8);
          const file = index % 8;
          const dark = (row + file) % 2 === 1;
          const highlighted = square.name === from || square.name === to;
          const style = { '--board-index': index } as CSSProperties;
          return (
            <span
              key={square.name}
              className={`compact-board__square${dark ? ' compact-board__square--dark' : ''}${highlighted ? ' compact-board__square--last' : ''}`}
              style={style}
              data-square={square.name}
            >
              {square.piece ? (
                <span className={`compact-board__piece compact-board__piece--${square.color}`}>
                  {square.piece}
                </span>
              ) : null}
              {row === 7 ? <span className="compact-board__file">{square.name[0]}</span> : null}
              {file === 0 ? <span className="compact-board__rank">{square.name[1]}</span> : null}
            </span>
          );
        })}
      </div>
    </div>
  );
}