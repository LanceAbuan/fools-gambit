import { Chess, type Square } from 'chess.js';
import type { Color } from '../api/schemas';
import {
  FILES,
  RANKS,
  chessToColor,
  colorToChess,
  type BoardSquare,
  type ChessMoveInput,
  type LegalTarget,
  type PieceType,
  type PositionSnapshot,
} from './types';

export function createChess(fen?: string): Chess {
  if (!fen) return new Chess();
  try {
    return new Chess(fen);
  } catch {
    return new Chess();
  }
}

export function parseUci(uci: string | null | undefined): ChessMoveInput | null {
  if (!uci || !/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(uci)) return null;
  const promotion = uci.length === 5 ? (uci[4] as ChessMoveInput['promotion']) : undefined;
  return { from: uci.slice(0, 2), to: uci.slice(2, 4), promotion };
}

export function buildBoard(fen: string, orientation: Color): BoardSquare[] {
  const chess = createChess(fen);
  const files = orientation === 'white' ? [0, 1, 2, 3, 4, 5, 6, 7] : [7, 6, 5, 4, 3, 2, 1, 0];
  const ranks = orientation === 'white' ? [7, 6, 5, 4, 3, 2, 1, 0] : [0, 1, 2, 3, 4, 5, 6, 7];
  const squares: BoardSquare[] = [];

  for (const rankIndex of ranks) {
    for (const fileIndex of files) {
      const square = `${FILES[fileIndex]}${RANKS[rankIndex]}`;
      const piece = chess.get(square as Square);
      squares.push({
        square,
        fileIndex,
        rankIndex,
        dark: (fileIndex + rankIndex) % 2 === 0,
        piece: piece ? { type: piece.type as PieceType, color: piece.color } : null,
      });
    }
  }
  return squares;
}

export function readPosition(fen: string): PositionSnapshot {
  const chess = createChess(fen);
  const inCheck = chess.isCheck();
  let checkedKingSquare: string | null = null;

  if (inCheck) {
    const checkedColor = chess.turn();
    for (const row of chess.board()) {
      for (const piece of row) {
        if (piece && piece.type === 'k' && piece.color === checkedColor) {
          checkedKingSquare = piece.square;
        }
      }
    }
  }

  return {
    fen,
    turn: chessToColor(chess.turn()),
    inCheck,
    checkmate: chess.isCheckmate(),
    stalemate: chess.isStalemate(),
    draw: chess.isDraw(),
    gameOver: chess.isGameOver(),
    checkedKingSquare,
  };
}

export function getLegalTargets(fen: string, from: string): LegalTarget[] {
  const chess = createChess(fen);
  const moves = chess.moves({ square: from as Square, verbose: true });
  const targets = new Map<string, LegalTarget>();

  for (const move of moves) {
    const existing = targets.get(move.to);
    if (existing) {
      existing.promotion = existing.promotion || move.isPromotion();
      existing.capture = existing.capture || move.isCapture();
    } else {
      targets.set(move.to, {
        square: move.to,
        capture: move.isCapture(),
        promotion: move.isPromotion(),
      });
    }
  }
  return [...targets.values()];
}

export function getPiece(fen: string, square: string): BoardSquare['piece'] {
  const piece = createChess(fen).get(square as Square);
  return piece ? { type: piece.type as PieceType, color: piece.color } : null;
}

export function isPromotionTarget(fen: string, from: string, to: string): boolean {
  return getLegalTargets(fen, from).some((target) => target.square === to && target.promotion);
}

export function playerColor(orientation: Color): 'w' | 'b' {
  return colorToChess(orientation);
}