import { useEffect, useState } from 'react';
import { PromotionDialog } from '../../components/board';
import { BoardPanel } from './BoardPanel';
import { GameActions } from './GameActions';
import { GameStatus } from './GameStatus';
import { MoveList } from './MoveList';
import { NewGameControls } from './NewGameControls';
import { PgnDialog } from './PgnDialog';
import { PlayBanners } from './PlayBanners';
import { usePlayController } from './usePlayController';
import './play.css';

export function PlayView() {
  const controller = usePlayController();
  const { canUndo, undo, flip, pendingPromotion } = controller;
  const [pgnOpen, setPgnOpen] = useState(false);
  const [dismissedErrorSeq, setDismissedErrorSeq] = useState<number | null>(null);
  const { game } = controller;

  useEffect(() => {
    setDismissedErrorSeq(null);
  }, [controller.errorSeq]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey || pgnOpen) return;
      if (pendingPromotion) return;
      const target = event.target as HTMLElement | null;
      if (target?.closest('input, textarea, select, [contenteditable="true"]')) return;
      const key = event.key.toLowerCase();
      if (key === 'u' && canUndo) {
        event.preventDefault();
        void undo();
      } else if (key === 'f' && game) {
        event.preventDefault();
        flip();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [canUndo, undo, flip, pendingPromotion, pgnOpen, game]);

  const visibleError =
    controller.errorSeq === dismissedErrorSeq ? null : controller.error;

  return (
    <div className="page play-page">
      <header className="page__header">
        <span className="page__eyebrow label">01 · Play</span>
        <h1>Take a seat.</h1>
        <p className="page__lede">
          A server-authoritative game against The Fool, Stockfish, or the trained network.
        </p>
      </header>

      <PlayBanners
        mode={controller.mode}
        backend={controller.backend}
        checkingHealth={controller.checkingHealth}
        error={visibleError}
        onExitDemo={controller.exitDemo}
        onStartDemo={controller.startDemo}
        onRetryHealth={() => void controller.retryHealth()}
        onDismissError={() => setDismissedErrorSeq(controller.errorSeq)}
      />

      <div className="play-grid">
        <section className="play-grid__board" aria-label="Board">
          <BoardPanel
            mode={controller.mode}
            backend={controller.backend}
            hasGame={!!game}
            loading={controller.isLoading}
            boardProps={{
              fen: game?.fen ?? '',
              orientation: controller.viewOrientation,
              playerColor: controller.playerChessColor,
              selectedSquare: controller.selectedSquare,
              legalTargets: controller.legalTargets,
              lastMove: controller.lastMove,
              checkSquare: controller.checkSquare,
              interactive: controller.boardInteractive,
              onSquareSelect: controller.onSquareSelect,
              onMoveIntent: controller.onMoveIntent,
              onCancel: controller.clearSelection,
            }}
            onStartDemo={controller.startDemo}
          />
        </section>
        <section className="play-grid__status" aria-label="Game status">
          <GameStatus
            mode={controller.mode}
            game={game}
            opponent={controller.activeOpponent}
            playerOrientation={controller.playerOrientation}
            socketState={controller.socketState}
            thinking={controller.isBusy && controller.mode === 'demo'}
            submitting={controller.isSubmitting}
          />
        </section>
        <div className="play-grid__setup">
          <NewGameControls
            color={controller.color}
            opponent={controller.opponent}
            strength={controller.strength}
            backend={controller.backend}
            unavailable={controller.unavailable}
            loading={controller.isLoading}
            onColorChange={controller.setColor}
            onOpponentChange={controller.setOpponent}
            onStrengthChange={controller.setStrength}
            onRetryHealth={() => void controller.retryHealth()}
            onStart={() => void controller.startLive()}
          />
          <GameActions
            hasGame={!!game}
            canUndo={controller.canUndo}
            canResign={controller.canResign}
            flipped={controller.flipped}
            onUndo={() => void controller.undo()}
            onResign={() => void controller.resign()}
            onFlip={controller.flip}
            onExport={() => setPgnOpen(true)}
          />
        </div>
        <section className="play-grid__moves" aria-label="Move list">
          <MoveList moves={game?.moves ?? []} />
        </section>
      </div>

      <PromotionDialog
        open={!!controller.pendingPromotion}
        color={controller.playerChessColor}
        onChoose={controller.choosePromotion}
        onCancel={controller.cancelPromotion}
      />
      <PgnDialog
        open={pgnOpen}
        onOpenChange={setPgnOpen}
        loadPgn={controller.exportPgn}
        fileStem={game ? `fools-gambit-${game.game_id}` : 'fools-gambit'}
      />
    </div>
  );
}

export default PlayView;