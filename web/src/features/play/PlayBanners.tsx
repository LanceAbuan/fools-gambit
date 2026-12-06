import { Button, StatusPill } from '../../components/ui';
import type { BackendStatus } from './useBackendAvailability';
import type { PlayMode } from './usePlayController';

interface ModeBannerProps {
  mode: PlayMode;
  backend: BackendStatus;
  error: string | null;
  onExitDemo: () => void;
  onStartDemo: () => void;
  onRetryHealth: () => void;
  onDismissError: () => void;
}

export function PlayBanners({
  mode,
  backend,
  error,
  onExitDemo,
  onStartDemo,
  onRetryHealth,
  onDismissError,
}: ModeBannerProps) {
  return (
    <div className="play-banners">
      {mode === 'demo' ? (
        <div className="play-banner play-banner--demo" role="note">
          <StatusPill tone="warning">Local demo</StatusPill>
          <p>
            <strong>Not live.</strong> Moves run locally with chess.js against a random Fool;
            nothing is saved to the server.
          </p>
          <Button variant="secondary" size="sm" onClick={onStartDemo}>
            Restart demo
          </Button>
          <Button variant="ghost" size="sm" onClick={onExitDemo}>
            Exit demo
          </Button>
        </div>
      ) : null}

      {mode === 'live' && backend === 'offline' ? (
        <div className="play-banner play-banner--offline" role="alert">
          <StatusPill tone="danger">Offline</StatusPill>
          <p>The backend is unreachable. Live games are paused; a local demo is available.</p>
          <div className="play-banner__actions">
            <Button variant="secondary" size="sm" onClick={onRetryHealth}>
              Retry connection
            </Button>
            <Button variant="primary" size="sm" onClick={onStartDemo}>
              Start local demo
            </Button>
          </div>
        </div>
      ) : null}

      {error ? (
        <div className="play-banner play-banner--error" role="alert">
          <p>{error}</p>
          <Button variant="ghost" size="sm" onClick={onDismissError} aria-label="Dismiss error">
            Dismiss
          </Button>
        </div>
      ) : null}
    </div>
  );
}

export default PlayBanners;