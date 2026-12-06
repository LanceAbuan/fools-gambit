import type { Color } from '../api/schemas';

export type ChessColor = 'w' | 'b';
export type PieceType = 'p' | 'n' | 'b' | 'r' | 'q' | 'k';
export type PromotionPiece = 'q' | 'r' | 'b' | 'n';

export interface ChessMoveInput {
  from: string;
  to: string;
  promotion?: PromotionPiece;
}

export interface BoardPiece {
  type: PieceType;
  color: ChessColor;
}

export interface BoardSquare {
  square: string;
  fileIndex: number;
  rankIndex: number;
  dark: boolean;
  piece: BoardPiece | null;
}

export interface LegalTarget {
  square: string;
  capture: boolean;
  promotion: boolean;
}

export interface PositionSnapshot {
  fen: string;
  turn: Color;
  inCheck: boolean;
  checkmate: boolean;
  stalemate: boolean;
  draw: boolean;
  gameOver: boolean;
  checkedKingSquare: string | null;
}

export interface LocalMoveResult {
  fen: string;
  san: string;
  uci: string;
}

export const FILES = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'] as const;
export const RANKS = ['1', '2', '3', '4', '5', '6', '7', '8'] as const;

export function colorToChess(color: Color): ChessColor {
  return color === 'white' ? 'w' : 'b';
}

export function chessToColor(color: ChessColor): Color {
  return color === 'w' ? 'white' : 'black';
}

export function oppositeColor(color: Color): Color {
  return color === 'white' ? 'black' : 'white';
}