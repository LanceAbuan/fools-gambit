import { Button } from '../../components/ui';

export interface GameActionsProps {
  hasGame: boolean;
  canUndo: boolean;
  canResign: boolean;
  flipped: boolean;
  onUndo: () => void;
  onResign: () => void;
  onFlip: () => void;
  onExport: () => void;
}

export function GameActions({
  hasGame,
  canUndo,
  canResign,
  flipped,
  onUndo,
  onResign,
  onFlip,
  onExport,
}: GameActionsProps) {
  return (
    <section className="play-panel play-actions" aria-label="Game actions">
      <Button variant="secondary" onClick={onUndo} disabled={!canUndo} aria-keyshortcuts="U">
        Undo
      </Button>
      <Button variant="danger" onClick={onResign} disabled={!canResign}>
        Resign
      </Button>
      <Button
        variant="ghost"
        onClick={onFlip}
        disabled={!hasGame}
        aria-pressed={flipped}
        aria-keyshortcuts="F"
      >
        Flip board
      </Button>
      <Button variant="ghost" onClick={onExport} disabled={!hasGame}>
        Export PGN
      </Button>
    </section>
  );
}