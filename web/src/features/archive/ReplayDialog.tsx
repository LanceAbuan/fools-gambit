import { useEffect, useMemo, useState } from 'react';
import { Board } from '../../components/board';
import { Button, Dialog, DialogContent } from '../../components/ui';
import { api, type GameReplay } from '../../lib/api';
import { readPosition } from '../../lib/chess';

interface ReplayDialogProps {
  gameId: string | null;
  onOpenChange: (open: boolean) => void;
}

type Status = 'loading' | 'ready' | 'error';

export function ReplayDialog({ gameId, onOpenChange }: ReplayDialogProps) {
  const [replay, setReplay] = useState<GameReplay | null>(null);
  const [status, setStatus] = useState<Status>('loading');
  const [error, setError] = useState<string | null>(null);
  const [ply, setPly] = useState(0);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    setPly(0);
    setReplay(null);
    setError(null);
    // Reset status on close/target change so reopening never flashes the
    // previous ready/error view before the new load starts.
    setStatus('loading');
    if (!gameId) return;
    let active = true;
    setStatus('loading');
    api.getGameReplay(gameId)
      .then((record) => {
        if (!active) return;
        setReplay(record);
        setStatus('ready');
      })
      .catch((reason: unknown) => {
        if (!active) return;
        setError(reason instanceof Error ? reason.message : 'Replay unavailable.');
        setStatus('error');
      });
    return () => {
      active = false;
    };
  }, [gameId, attempt]);

  const moves = useMemo(() => replay?.moves ?? [], [replay]);
  const maxPly = moves.length;

  useEffect(() => {
    if (!gameId || status !== 'ready') return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const target = event.target as HTMLElement | null;
      if (target?.closest('input, textarea, select, [contenteditable="true"]')) return;
      if (event.key === 'ArrowLeft') {
        event.preventDefault();
        setPly((value) => Math.max(0, value - 1));
      }
      if (event.key === 'ArrowRight') {
        event.preventDefault();
        setPly((value) => Math.min(maxPly, value + 1));
      }
      if (event.key === 'Home') {
        event.preventDefault();
        setPly(0);
      }
      if (event.key === 'End') {
        event.preventDefault();
        setPly(maxPly);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [gameId, maxPly, status]);

  const currentFen = replay
    ? ply === 0
      ? replay.initial_fen
      : moves[ply - 1]?.fen_after ?? replay.initial_fen
    : null;
  const orientation = replay?.orientation === 'black' ? 'black' : 'white';
  const result = replay?.result ?? replay?.winner ?? 'Unknown result';
  const activeMove = ply > 0 ? moves[ply - 1] : undefined;
  const activeSan = activeMove?.san;
  const activeUci = activeMove?.uci;
  const lastMove = activeUci
    ? { from: activeUci.slice(0, 2), to: activeUci.slice(2, 4) }
    : null;
  const position = currentFen ? readPosition(currentFen) : null;
  const checkSquare = position?.checkedKingSquare ?? null;
  const turnLabel = position ? `${position.turn} to move` : 'side unknown';
  const announcement =
    ply === 0
      ? `Initial position. ${turnLabel}.`
      : `Ply ${ply} of ${maxPly}${activeSan ? `: ${activeSan}` : ''}. ${turnLabel}${
          checkSquare ? `, ${checkSquare} in check` : ''
        }.`;

  return (
    <Dialog open={gameId !== null} onOpenChange={onOpenChange}>
      {gameId ? (
        <DialogContent
          className="archive-replay-dialog"
          title={`Replay · ${gameId}`}
          description="Step through the recorded training game. Arrow keys also work."
        >
          {status === 'loading' ? <p className="feature-note" role="status">Loading replay…</p> : null}
          {status === 'error' ? (
            <>
              <div className="feature-error" role="alert">{error}</div>
              <div className="cluster">
                <Button size="sm" onClick={() => setAttempt((value) => value + 1)}>
                  Retry
                </Button>
              </div>
            </>
          ) : null}
          {status === 'ready' && replay && currentFen ? (
            <div className="archive-replay">
              <div className="archive-replay__board">
                <Board
                  fen={currentFen}
                  orientation={orientation}
                  playerColor="w"
                  interactive={false}
                  readOnly
                  lastMove={lastMove}
                  checkSquare={checkSquare}
                />
              </div>
              <div className="archive-replay__side">
                <p className="sr-only" role="status" aria-atomic="true">
                  {announcement}
                </p>
                <p className="feature-note">
                  <strong>{result}</strong>
                  {replay.termination ? ` · ${replay.termination}` : ''}
                </p>
                <div
                  className="archive-replay__controls"
                  role="group"
                  aria-label="Replay controls"
                >
                  <Button size="sm" variant="ghost" onClick={() => setPly(0)} disabled={ply === 0} aria-label="First move">
                    |◀
                  </Button>
                  <Button size="sm" variant="ghost" onClick={() => setPly((value) => Math.max(0, value - 1))} disabled={ply === 0} aria-label="Previous move">
                    ◀
                  </Button>
                  <span className="mono">{ply} / {maxPly}</span>
                  <Button size="sm" variant="ghost" onClick={() => setPly((value) => Math.min(maxPly, value + 1))} disabled={ply >= maxPly} aria-label="Next move">
                    ▶
                  </Button>
                  <Button size="sm" variant="ghost" onClick={() => setPly(maxPly)} disabled={ply >= maxPly} aria-label="Last move">
                    ▶|
                  </Button>
                </div>
                <label className="label" htmlFor="archive-replay-slider">Position</label>
                <input
                  id="archive-replay-slider"
                  className="archive-replay__slider"
                  type="range"
                  min={0}
                  max={maxPly}
                  value={ply}
                  aria-valuetext={
                    ply === 0
                      ? 'Initial position'
                      : `Ply ${ply} of ${maxPly}${activeSan ? `: ${activeSan}` : ''}`
                  }
                  onChange={(event) => setPly(Number(event.target.value))}
                />
                <ol className="archive-replay__moves" aria-label="Moves">
                  {moves.map((move, index) => (
                    <li key={move.ply}>
                      <button
                        type="button"
                        className="archive-replay__move"
                        data-active={ply === index + 1 || undefined}
                        aria-current={ply === index + 1 ? 'step' : undefined}
                        onClick={() => setPly(index + 1)}
                      >
                        <span className="mono">{index % 2 === 0 ? `${Math.floor(index / 2) + 1}.` : ''}</span>
                        <span>{move.san}</span>
                      </button>
                    </li>
                  ))}
                </ol>
              </div>
            </div>
          ) : null}
        </DialogContent>
      ) : null}
    </Dialog>
  );
}
