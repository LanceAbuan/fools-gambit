import { Chess, type Move } from 'chess.js';
import type { Color, GameState, MoveRequest } from '../api/schemas';
import { getLegalTargets, readPosition } from './engine';
import { colorToChess, oppositeColor, type LocalMoveResult, type PromotionPiece } from './types';

const DEMO_GAME_ID = 'local-demo';

function lastVerboseMove(chess: Chess): Move | null {
  const history = chess.history({ verbose: true });
  return history.length > 0 ? history[history.length - 1] ?? null : null;
}

function toUci(move: Move): string {
  return `${move.from}${move.to}${move.promotion ?? ''}`;
}

/** Offline-only game. Never presented as live server state. */
export class LocalGame {
  readonly orientation: Color;
  private readonly chess = new Chess();
  private resigned = false;

  constructor(orientation: Color) {
    this.orientation = orientation;
  }

  get fen(): string {
    return this.chess.fen();
  }

  get humanTurn(): boolean {
    return this.chess.turn() === colorToChess(this.orientation);
  }

  get isOver(): boolean {
    return this.resigned || this.chess.isGameOver();
  }

  get thinking(): boolean {
    return !this.isOver && !this.humanTurn;
  }

  legalTargets(from: string) {
    return getLegalTargets(this.fen, from);
  }

  move(input: MoveRequest): LocalMoveResult | null {
    if (this.isOver || !this.humanTurn) return null;
    try {
      const move = this.chess.move({
        from: input.from,
        to: input.to,
        promotion: input.promotion as PromotionPiece | undefined,
      });
      return { fen: this.fen, san: move.san, uci: toUci(move) };
    } catch {
      return null;
    }
  }

  /** Random legal reply for the clearly labelled local demo opponent. */
  randomReply(): LocalMoveResult | null {
    if (this.isOver || this.humanTurn) return null;
    const moves = this.chess.moves({ verbose: true });
    if (moves.length === 0) return null;
    const move = moves[Math.floor(Math.random() * moves.length)];
    if (!move) return null;
    this.chess.move(move);
    return { fen: this.fen, san: move.san, uci: toUci(move) };
  }

  undo(): boolean {
    if (this.resigned) {
      this.resigned = false;
      return true;
    }
    if (this.chess.history().length === 0) return false;
    this.chess.undo();
    if (this.chess.history().length > 0 && !this.humanTurn) this.chess.undo();
    return true;
  }

  resign(): boolean {
    if (this.isOver) return false;
    this.resigned = true;
    return true;
  }

  pgn(): string {
    const human = this.orientation === 'white' ? 'You' : 'The Fool (local)';
    const opponent = this.orientation === 'white' ? 'The Fool (local)' : 'You';
    this.chess.header(
      'Event',
      'The Fool\'s Gambit — Local Demo',
      'Site',
      'Offline',
      'White',
      human,
      'Black',
      opponent,
    );
    return this.chess.pgn();
  }

  toGameState(): GameState {
    const position = readPosition(this.fen);
    const last = lastVerboseMove(this.chess);
    let winner: GameState['winner'] = null;
    let reason: string | null = null;

    if (this.resigned) {
      winner = oppositeColor(this.orientation);
      reason = 'resign';
    } else if (position.checkmate) {
      winner = position.turn === 'white' ? 'black' : 'white';
      reason = 'checkmate';
    } else if (position.stalemate) {
      winner = 'draw';
      reason = 'stalemate';
    } else if (position.draw) {
      winner = 'draw';
      if (this.chess.isInsufficientMaterial()) reason = 'insufficient_material';
      else if (this.chess.isThreefoldRepetition()) reason = 'threefold_repetition';
      else if (this.chess.isDrawByFiftyMoves()) reason = 'fifty_moves';
    }

    return {
      game_id: DEMO_GAME_ID,
      fen: this.fen,
      moves: this.chess.history(),
      status: this.isOver ? 'finished' : 'active',
      winner,
      in_check: position.inCheck,
      last_move: last ? toUci(last) : null,
      reason,
    };
  }
}