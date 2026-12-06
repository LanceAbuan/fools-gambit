import { StatusPill, type StatusTone } from '../../components/ui';
import type { Color, GameState, Opponent } from '../../lib/api';
import { readPosition } from '../../lib/chess';
import type { SocketState } from '../../lib/ws';
import type { PlayMode } from './usePlayController';

const OPPONENT_LABELS: Record<Opponent, string> = {
  fool: 'The Fool',
  stockfish: 'Stockfish',
  nn: 'Neural net',
};

const CONNECTION_LABELS: Record<SocketState, string> = {
  idle: 'Not connected',
  connecting: 'Connecting',
  open: 'Connected',
  backoff: 'Reconnecting',
  disposed: 'Closed',
};

const REASON_LABELS: Record<string, string> = {
  resign: 'resignation',
  checkmate: 'checkmate',
  stalemate: 'stalemate',
  insufficient_material: 'insufficient material',
  threefold_repetition: 'threefold repetition',
  fifty_moves: 'fifty-move rule',
  abandoned: 'abandonment',
};

function resultText(game: GameState, orientation: Color): string {
  const reason = game.reason
    ? REASON_LABELS[game.reason] ?? game.reason.replace(/_/g, ' ')
    : null;
  if (game.winner === 'draw') return reason ? `Draw by ${reason}` : 'Draw';
  if (!game.winner) return 'Game finished';
  const won = game.winner === orientation;
  return `${won ? 'You won' : 'You lost'}${reason ? ` by ${reason}` : ''}`;
}

export interface GameStatusProps {
  mode: PlayMode;
  game: GameState | null;
  opponent: Opponent;
  playerOrientation: Color;
  socketState: SocketState;
  thinking: boolean;
  submitting: boolean;
}

export function GameStatus({
  mode,
  game,
  opponent,
  playerOrientation,
  socketState,
  thinking,
  submitting,
}: GameStatusProps) {
  let tone: StatusTone = 'neutral';
  let label = mode === 'demo' ? 'Local demo' : 'Live server';
  let headline = 'No game in progress';

  if (game) {
    if (game.status === 'finished') {
      headline = resultText(game, playerOrientation);
      tone =
        game.winner === 'draw' || !game.winner
          ? 'neutral'
          : game.winner === playerOrientation
            ? 'positive'
            : 'danger';
    } else {
      const position = readPosition(game.fen);
      const yourTurn = position.turn === playerOrientation;
      headline = submitting
        ? 'Submitting move…'
        : thinking
          ? 'The local Fool is thinking…'
          : yourTurn
            ? 'Your turn'
            : 'Opponent to move';
      tone = mode === 'demo' ? 'warning' : socketState === 'open' ? 'live' : 'info';
    }
    if (game.status === 'finished') label = 'Finished';
  }

  return (
    <section className="play-panel play-status" aria-labelledby="game-status-heading">
      <div className="play-panel__header">
        <h2 id="game-status-heading" className="play-panel__title">Status</h2>
        <StatusPill tone={tone} pulse={tone === 'live'}>
          {label}
        </StatusPill>
      </div>
      <p className="play-status__headline" role="status" aria-live="polite">
        {headline}
      </p>
      <dl className="play-status__meta">
        <div>
          <dt className="label muted">You play</dt>
          <dd>{playerOrientation === 'white' ? 'White' : 'Black'}</dd>
        </div>
        <div>
          <dt className="label muted">Opponent</dt>
          <dd>{mode === 'demo' ? 'The Fool (local)' : OPPONENT_LABELS[opponent]}</dd>
        </div>
        <div>
          <dt className="label muted">Connection</dt>
          <dd>{mode === 'demo' ? 'Local only' : CONNECTION_LABELS[socketState]}</dd>
        </div>
      </dl>
    </section>
  );
}