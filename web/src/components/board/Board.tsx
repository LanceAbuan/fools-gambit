import { motion } from 'motion/react';
import { useEffect, useMemo, useRef, useState, type DragEvent, type KeyboardEvent } from 'react';
import type { Color } from '../../lib/api';
import { buildBoard, type ChessColor, type LegalTarget } from '../../lib/chess';
import './Board.css';

const GLYPHS = {
  w: { k: '♔', q: '♕', r: '♖', b: '♗', n: '♘', p: '♙' },
  b: { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟' },
} as const;

const PIECE_NAMES = {
  k: 'king',
  q: 'queen',
  r: 'rook',
  b: 'bishop',
  n: 'knight',
  p: 'pawn',
} as const;

export interface LastMove {
  from: string;
  to: string;
}

export interface BoardProps {
  fen: string;
  orientation: Color;
  playerColor: ChessColor;
  selectedSquare?: string | null;
  legalTargets?: LegalTarget[];
  lastMove?: LastMove | null;
  checkSquare?: string | null;
  interactive?: boolean;
  readOnly?: boolean;
  onSquareSelect?: (square: string) => void;
  onMoveIntent?: (from: string, to: string) => void;
  onCancel?: () => void;
}

export function Board({
  fen,
  orientation,
  playerColor,
  selectedSquare = null,
  legalTargets = [],
  lastMove = null,
  checkSquare = null,
  interactive = false,
  readOnly = false,
  onSquareSelect,
  onMoveIntent,
  onCancel,
}: BoardProps) {
  const squares = useMemo(() => buildBoard(fen, orientation), [fen, orientation]);
  const [focusSquare, setFocusSquare] = useState(squares[0]?.square ?? 'a1');
  const [dragOver, setDragOver] = useState<string | null>(null);
  const dragFrom = useRef<string | null>(null);
  const buttonRefs = useRef(new Map<string, HTMLButtonElement>());
  const targets = useMemo(
    () => new Map(legalTargets.map((target) => [target.square, target])),
    [legalTargets],
  );

  useEffect(() => {
    if (!squares.some((entry) => entry.square === focusSquare)) {
      setFocusSquare(squares[0]?.square ?? 'a1');
    }
  }, [squares, focusSquare]);

  const moveFocus = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    let next = index;
    if (event.key === 'ArrowLeft') next = index % 8 === 0 ? index : index - 1;
    else if (event.key === 'ArrowRight') next = index % 8 === 7 ? index : index + 1;
    else if (event.key === 'ArrowUp') next = index < 8 ? index : index - 8;
    else if (event.key === 'ArrowDown') next = index > 55 ? index : index + 8;
    else if (event.key === 'Escape') {
      event.preventDefault();
      onCancel?.();
      return;
    } else return;

    event.preventDefault();
    const square = squares[next]?.square;
    if (!square) return;
    setFocusSquare(square);
    buttonRefs.current.get(square)?.focus();
  };

  const handleDrop = (event: DragEvent<HTMLButtonElement>, target: string) => {
    event.preventDefault();
    setDragOver(null);
    const from = event.dataTransfer.getData('text/plain') || dragFrom.current;
    dragFrom.current = null;
    if (from && from !== target) onMoveIntent?.(from, target);
  };

  if (readOnly) {
    const turn = fen.trim().split(/\s+/)[1];
    const turnLabel =
      turn === 'b' ? 'black to move' : turn === 'w' ? 'white to move' : 'side unknown';
    const piecesLabel =
      squares
        .filter((entry) => entry.piece)
        .map(
          (entry) =>
            `${entry.piece?.color === 'w' ? 'white' : 'black'} ${
              PIECE_NAMES[entry.piece?.type ?? 'p']
            } ${entry.square}`,
        )
        .join(', ') || 'none';
    const moveLabel = lastMove ? `, last move ${lastMove.from}${lastMove.to}` : '';
    const checkLabel = checkSquare ? `, ${checkSquare} in check` : '';
    return (
      <div className="board-scroll">
        <div
          className="board board--readonly"
          role="img"
          aria-label={`Chess position, ${turnLabel}${moveLabel}${checkLabel}. Pieces: ${piecesLabel}`}
          data-interactive={false}
        >
          {squares.map((entry, index) => {
            const isLastMove =
              entry.square === lastMove?.from || entry.square === lastMove?.to;
            const isCheck = entry.square === checkSquare;
            const showRank = index % 8 === 0;
            const showFile = index >= 56;
            return (
              <div
                key={entry.square}
                className="board-square"
                data-dark={entry.dark}
                data-last-move={isLastMove || undefined}
                data-check={isCheck || undefined}
                aria-hidden="true"
              >
                {showRank ? (
                  <span className="board-coord board-coord--rank">{entry.square[1]}</span>
                ) : null}
                {showFile ? (
                  <span className="board-coord board-coord--file">{entry.square[0]}</span>
                ) : null}
                {entry.piece ? (
                  <span className="board-piece" data-color={entry.piece.color}>
                    {GLYPHS[entry.piece.color][entry.piece.type]}
                  </span>
                ) : null}
              </div>
            );
          })}
        </div>
      </div>
    );
  }

  return (
    <div className="board-scroll">
      <div className="board" role="group" aria-label="Chess board" data-interactive={interactive}>
        {squares.map((entry, index) => {
          const target = targets.get(entry.square);
          const isSelected = entry.square === selectedSquare;
          const isLastMove = entry.square === lastMove?.from || entry.square === lastMove?.to;
          const isCheck = entry.square === checkSquare;
          const showRank = index % 8 === 0;
          const showFile = index >= 56;
          const pieceName = entry.piece
            ? `${entry.piece.color === 'w' ? 'white' : 'black'} ${PIECE_NAMES[entry.piece.type]}`
            : 'empty';
          const label = [
            entry.square,
            pieceName,
            isSelected ? 'selected' : '',
            target ? (target.capture ? 'capture available' : 'legal destination') : '',
            isCheck ? 'in check' : '',
          ]
            .filter(Boolean)
            .join(', ');

          return (
            <button
              key={entry.square}
              ref={(node) => {
                if (node) buttonRefs.current.set(entry.square, node);
                else buttonRefs.current.delete(entry.square);
              }}
              type="button"
              className="board-square"
              data-dark={entry.dark}
              data-selected={isSelected || undefined}
              data-last-move={isLastMove || undefined}
              data-check={isCheck || undefined}
              data-drag-over={dragOver === entry.square || undefined}
              aria-label={label}
              aria-pressed={interactive ? isSelected : undefined}
              tabIndex={interactive && entry.square === focusSquare ? 0 : -1}
              draggable={interactive && entry.piece?.color === playerColor}
              onFocus={() => setFocusSquare(entry.square)}
              onKeyDown={interactive ? (event) => moveFocus(event, index) : undefined}
              onClick={interactive ? () => onSquareSelect?.(entry.square) : undefined}
              onDragStart={(event) => {
                if (!interactive || entry.piece?.color !== playerColor) {
                  event.preventDefault();
                  return;
                }
                dragFrom.current = entry.square;
                event.dataTransfer.setData('text/plain', entry.square);
                event.dataTransfer.effectAllowed = 'move';
                onSquareSelect?.(entry.square);
              }}
              onDragOver={(event) => {
                if (!interactive) return;
                event.preventDefault();
                setDragOver(entry.square);
              }}
              onDragLeave={() => setDragOver(null)}
              onDrop={(event) => handleDrop(event, entry.square)}
              onDragEnd={() => {
                dragFrom.current = null;
                setDragOver(null);
              }}
            >
              {showRank ? <span className="board-coord board-coord--rank">{entry.square[1]}</span> : null}
              {showFile ? <span className="board-coord board-coord--file">{entry.square[0]}</span> : null}
              {target ? (
                <span
                  className={`board-target${target.capture ? ' board-target--capture' : ''}`}
                  aria-hidden="true"
                />
              ) : null}
              {entry.piece ? (
                <motion.span
                  key={`${entry.square}-${entry.piece.color}-${entry.piece.type}`}
                  className="board-piece"
                  data-color={entry.piece.color}
                  initial={{ opacity: 0, scale: 0.82 }}
                  animate={{ opacity: 1, scale: 1 }}
                  transition={{ duration: 0.14, ease: [0.2, 0, 0, 1] }}
                  aria-hidden="true"
                >
                  {GLYPHS[entry.piece.color][entry.piece.type]}
                </motion.span>
              ) : null}
            </button>
          );
        })}
      </div>
    </div>
  );
}