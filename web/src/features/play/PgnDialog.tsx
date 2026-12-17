import { useEffect, useState } from 'react';
import { Button, Dialog, DialogContent } from '../../components/ui';

interface PgnDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  loadPgn: () => Promise<string>;
  fileStem: string;
}

export function PgnDialog({ open, onOpenChange, loadPgn, fileStem }: PgnDialogProps) {
  const [pgn, setPgn] = useState('');
  const [status, setStatus] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [copyError, setCopyError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (!open) {
      setPgn('');
      setStatus('idle');
      setError(null);
      setCopied(false);
      setCopyError(null);
      return;
    }
    let active = true;
    setStatus('loading');
    setError(null);
    setCopied(false);
    setCopyError(null);
    loadPgn()
      .then((text) => {
        if (!active) return;
        setPgn(text);
        setStatus('ready');
      })
      .catch((reason: unknown) => {
        if (!active) return;
        setError(reason instanceof Error ? reason.message : 'Could not load PGN.');
        setStatus('error');
      });
    return () => {
      active = false;
    };
  }, [open, loadPgn, attempt]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(pgn);
      setCopied(true);
      setCopyError(null);
    } catch {
      setCopied(false);
      setCopyError('Clipboard access failed. Select the text below and copy it manually.');
    }
  };

  const download = () => {
    const url = URL.createObjectURL(new Blob([pgn], { type: 'application/x-chess-pgn' }));
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `${fileStem}.pgn`;
    anchor.click();
    // Revoke on the next tick so Safari has time to start the download.
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent title="Export PGN" description="Portable game notation for this board.">
        {status === 'loading' ? <p className="muted">Loading notation…</p> : null}
        {status === 'error' ? (
          <>
            <p className="play-error" role="alert">{error}</p>
            <div className="cluster">
              <Button size="sm" onClick={() => setAttempt((value) => value + 1)}>
                Retry
              </Button>
            </div>
          </>
        ) : null}
        {status === 'ready' ? (
          <>
            <textarea
              className="play-pgn__text"
              aria-label="PGN notation"
              readOnly
              value={pgn}
              rows={12}
              onFocus={(event) => event.currentTarget.select()}
            />
            <div className="play-pgn__actions">
              <Button variant="secondary" onClick={() => void copy()}>
                {copied ? 'Copied' : 'Copy PGN'}
              </Button>
              <Button variant="primary" onClick={download}>
                Download .pgn
              </Button>
            </div>
            {copyError ? <p className="play-error" role="alert">{copyError}</p> : null}
          </>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}
