import { useEffect, useState } from 'react';
import { Button, Dialog, DialogContent } from '../../components/ui';
import { ApiError, NetworkError, TimeoutError, api } from '../../lib/api';

export interface PgnTarget {
  gameId: string;
  token: string | null;
}

interface PgnDialogProps {
  target: PgnTarget | null;
  onOpenChange: (open: boolean) => void;
}

type Status = 'loading' | 'ready' | 'error';

function describeError(error: unknown): { message: string; capability: boolean } {
  if (error instanceof ApiError) {
    if (error.status === 401 || error.status === 403) {
      return {
        message: 'This PGN is private. A valid play capability for this game is required.',
        capability: true,
      };
    }
    if (error.status === 404) {
      return {
        message: 'No replay is available for this id. Arena ledger rows and evicted sessions cannot be exported.',
        capability: false,
      };
    }
    return { message: `Server refused the export (${error.status}): ${error.message}`, capability: false };
  }
  if (error instanceof TimeoutError) {
    return { message: 'The export timed out. The backend may be busy; retry when it is reachable.', capability: false };
  }
  if (error instanceof NetworkError) {
    return { message: 'The backend is unreachable. Reconnect before requesting this PGN.', capability: false };
  }
  return {
    message: error instanceof Error ? error.message : 'PGN export failed.',
    capability: false,
  };
}

export function PgnDialog({ target, onOpenChange }: PgnDialogProps) {
  const [pgn, setPgn] = useState('');
  const [status, setStatus] = useState<Status>('loading');
  const [error, setError] = useState<{ message: string; capability: boolean } | null>(null);
  const [tokenInput, setTokenInput] = useState('');
  const [tokenOverride, setTokenOverride] = useState<{
    target: PgnTarget;
    token: string | null;
  } | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    setTokenInput(target?.token ?? '');
    setPgn('');
    setError(null);
    // Reset status on close/target change so reopening never flashes the
    // previous ready/error view before the new load starts.
    setStatus('loading');
  }, [target]);

  const effectiveToken = target
    ? tokenOverride && tokenOverride.target === target
      ? tokenOverride.token
      : target.token
    : null;

  useEffect(() => {
    if (!target) return;
    let active = true;
    setStatus('loading');
    setError(null);
    api.getGamePgn(target.gameId, effectiveToken)
      .then((text) => {
        if (!active) return;
        setPgn(text);
        setStatus('ready');
      })
      .catch((reason: unknown) => {
        if (!active) return;
        setError(describeError(reason));
        setStatus('error');
      });
    return () => {
      active = false;
    };
  }, [target, effectiveToken, attempt]);

  const download = () => {
    if (!target || !pgn) return;
    const url = URL.createObjectURL(new Blob([pgn], { type: 'application/x-chess-pgn' }));
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `${target.gameId}.pgn`;
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <Dialog open={target !== null} onOpenChange={onOpenChange}>
      {target ? (
        <DialogContent
          className="archive-pgn-dialog"
          title={`PGN · ${target.gameId}`}
          description="Export is authorized by the game capability cookie or an explicit token. Tokens stay in memory."
        >
          {status === 'loading' ? <p className="feature-note" role="status">Requesting the game record…</p> : null}
          {status === 'error' && error ? (
            <div className="feature-error" role="alert">{error.message}</div>
          ) : null}
          {status === 'error' && error && !error.capability ? (
            <div className="cluster">
              <Button size="sm" onClick={() => setAttempt((value) => value + 1)}>
                Retry
              </Button>
            </div>
          ) : null}
          {status === 'error' && error?.capability ? (
            <div className="archive-capability">
              <label className="label" htmlFor="archive-pgn-token">Play capability</label>
              <input
                id="archive-pgn-token"
                className="archive-input mono"
                type="password"
                autoComplete="off"
                spellCheck={false}
                value={tokenInput}
                onChange={(event) => setTokenInput(event.target.value)}
                placeholder="Paste this game's capability"
              />
              <Button
                size="sm"
                onClick={() => {
                  setTokenOverride({ target, token: tokenInput.trim() || null });
                  setAttempt((value) => value + 1);
                }}
              >
                Retry with capability
              </Button>
            </div>
          ) : null}
          {status === 'ready' ? (
            <>
              <pre className="archive-pgn__content mono" tabIndex={0}>{pgn || 'The server returned an empty PGN.'}</pre>
              <div className="cluster">
                <Button onClick={download} disabled={!pgn}>Download .pgn</Button>
                <Button variant="ghost" onClick={() => setAttempt((value) => value + 1)}>Refresh</Button>
              </div>
            </>
          ) : null}
        </DialogContent>
      ) : null}
    </Dialog>
  );
}
