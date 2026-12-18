import { Crown } from 'lucide-react';
import type { ComponentProps } from 'react';
import { Board } from '../../components/board';
import { Button, EmptyState, Skeleton } from '../../components/ui';
import type { BackendStatus } from './useBackendAvailability';
import type { PlayMode } from './usePlayController';

interface BoardPanelProps {
  mode: PlayMode;
  backend: BackendStatus;
  hasGame: boolean;
  loading: boolean;
  canRetryLoad: boolean;
  onRetryLoad: () => void;
  boardProps: ComponentProps<typeof Board>;
  onStartDemo: () => void;
}

export function BoardPanel({
  mode,
  backend,
  hasGame,
  loading,
  canRetryLoad,
  onRetryLoad,
  boardProps,
  onStartDemo,
}: BoardPanelProps) {
  if (loading) {
    return (
      <div className="board-frame board-frame--loading" aria-busy="true" aria-live="polite">
        <Skeleton className="board-skeleton" />
        <p className="label muted">Setting up the board…</p>
      </div>
    );
  }

  if (!hasGame) {
    if (canRetryLoad) {
      return (
        <div className="board-frame board-frame--empty">
          <EmptyState
            icon={<span aria-hidden="true">!</span>}
            title="Game not loaded"
            description="The server game is preserved. Retry loading it instead of starting a new game."
            action={
              <Button variant="primary" onClick={onRetryLoad}>
                Retry loading game
              </Button>
            }
          />
        </div>
      );
    }
    const offline = backend === 'offline' || backend === 'degraded';
    return (
      <div className="board-frame board-frame--empty">
        <EmptyState
          icon={<Crown size={22} strokeWidth={1.7} aria-hidden="true" />}
          title={offline ? 'The backend is offline' : 'No game in progress'}
          description={
            offline
              ? 'Live play needs the server. You can still explore a clearly labelled local demo using chess.js.'
              : 'Choose your color and opponent, then select Start game. The server owns every move.'
          }
          action={
            <Button variant={offline ? 'primary' : 'secondary'} onClick={onStartDemo}>
              {offline ? 'Start local demo' : 'Play local demo'}
            </Button>
          }
        />
      </div>
    );
  }

  return (
    <div className="board-frame" data-mode={mode}>
      <Board {...boardProps} />
      <p className="board-hint label muted">
        Arrows move focus · Enter selects · Esc clears · U undoes · F flips
      </p>
    </div>
  );
}