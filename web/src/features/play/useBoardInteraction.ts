import { useCallback, useEffect, useMemo, useState } from 'react';
import type { Color, GameState, MoveRequest } from '../../lib/api';
import {
  colorToChess,
  getLegalTargets,
  getPiece,
  parseUci,
  readPosition,
  type LegalTarget,
  type PromotionPiece,
} from '../../lib/chess';

interface PendingPromotion {
  from: string;
  to: string;
}

interface BoardInteractionArgs {
  game: GameState | null;
  playerOrientation: Color;
  interactive: boolean;
  submitMove: (input: MoveRequest) => Promise<boolean> | boolean;
}

export function useBoardInteraction({
  game,
  playerOrientation,
  interactive,
  submitMove,
}: BoardInteractionArgs) {
  const [selectedSquare, setSelectedSquare] = useState<string | null>(null);
  const [pendingPromotion, setPendingPromotion] = useState<PendingPromotion | null>(null);

  const position = useMemo(() => (game ? readPosition(game.fen) : null), [game]);
  const playerChessColor = colorToChess(playerOrientation);
  const isPlayerTurn =
    !!game && game.status === 'active' && position?.turn === playerOrientation;
  const boardInteractive = interactive && isPlayerTurn;

  useEffect(() => {
    setSelectedSquare(null);
    setPendingPromotion(null);
  }, [game?.fen, game?.game_id]);

  const legalTargets = useMemo<LegalTarget[]>(() => {
    if (!game || !selectedSquare || !boardInteractive) return [];
    return getLegalTargets(game.fen, selectedSquare);
  }, [game, selectedSquare, boardInteractive]);

  const submit = useCallback(
    async (from: string, to: string, promotion?: PromotionPiece) => {
      setSelectedSquare(null);
      setPendingPromotion(null);
      await submitMove({ from, to, promotion });
    },
    [submitMove],
  );

  const tryMove = useCallback(
    (from: string, to: string): boolean => {
      if (!game || !boardInteractive) return false;
      const target = getLegalTargets(game.fen, from).find((entry) => entry.square === to);
      if (!target) return false;
      if (target.promotion) {
        setPendingPromotion({ from, to });
        return true;
      }
      void submit(from, to);
      return true;
    },
    [game, boardInteractive, submit],
  );

  const onSquareSelect = useCallback(
    (square: string) => {
      if (!game || !boardInteractive) return;
      if (selectedSquare) {
        if (selectedSquare === square) {
          setSelectedSquare(null);
          return;
        }
        if (tryMove(selectedSquare, square)) return;
      }
      const piece = getPiece(game.fen, square);
      setSelectedSquare(piece && piece.color === playerChessColor ? square : null);
    },
    [game, boardInteractive, selectedSquare, tryMove, playerChessColor],
  );

  const onMoveIntent = useCallback(
    (from: string, to: string) => {
      if (!game || !boardInteractive) return;
      const piece = getPiece(game.fen, from);
      if (!piece || piece.color !== playerChessColor) return;
      tryMove(from, to);
    },
    [game, boardInteractive, playerChessColor, tryMove],
  );

  const choosePromotion = useCallback(
    (piece: PromotionPiece) => {
      if (!pendingPromotion) return;
      void submit(pendingPromotion.from, pendingPromotion.to, piece);
    },
    [pendingPromotion, submit],
  );

  const cancelPromotion = useCallback(() => setPendingPromotion(null), []);
  const clearSelection = useCallback(() => {
    setSelectedSquare(null);
    setPendingPromotion(null);
  }, []);

  const lastMove = useMemo(() => {
    const parsed = parseUci(game?.last_move);
    return parsed ? { from: parsed.from, to: parsed.to } : null;
  }, [game?.last_move]);

  return {
    selectedSquare,
    legalTargets,
    pendingPromotion,
    lastMove,
    checkSquare: position?.inCheck ? position.checkedKingSquare : null,
    boardInteractive,
    playerChessColor,
    onSquareSelect,
    onMoveIntent,
    choosePromotion,
    cancelPromotion,
    clearSelection,
  };
}