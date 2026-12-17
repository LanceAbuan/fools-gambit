import { EmptyState } from '../../components/ui';
import type { LobbyGame, LiveSlot } from '../../lib/live';
import type { SocketState } from '../../lib/ws';
import { formatClock, toEpochMs } from './time';

export function LobbyPanel({
  games,
  total,
  connection,
}: {
  games: LobbyGame[];
  total: number;
  connection: SocketState;
}) {
  return (
    <section className="feature-section" aria-labelledby="watch-lobby-title">
      <div className="feature-section__header">
        <div>
          <p className="label page__eyebrow">02 · Players</p>
          <h2 className="feature-section__title" id="watch-lobby-title">Active lobby</h2>
        </div>
        <span className="label feature-section__meta">{total} active</span>
      </div>
      {games.length === 0 ? (
        <EmptyState
          title={connection === 'open' ? 'No active player games' : 'Lobby unavailable'}
          description={
            connection === 'open'
              ? 'The lobby is live and currently empty.'
              : 'The last lobby snapshot is withheld while the socket is disconnected.'
          }
        />
      ) : (
        <ul className="feature-rule-list">
          {games.map((game) => (
            <li className="watch-lobby-row" key={game.game_id}>
              <div className="watch-lobby-row__id">
                <div className="mono">{game.game_id}</div>
                <div className="label feature-section__meta">
                  {[game.opponent, game.strength, game.orientation].filter(Boolean).join(' · ') || 'unrated'}
                </div>
              </div>
              <span className="label">{game.status}</span>
            </li>
          ))}
        </ul>
      )}
      {total > games.length ? <p className="feature-note mono">Showing {games.length} of {total} games.</p> : null}
    </section>
  );
}

export function FinishesPanel({
  finishes,
  connection,
}: {
  finishes: LiveSlot[];
  connection: SocketState;
}) {
  return (
    <section className="feature-section" aria-labelledby="watch-finishes-title">
      <div className="feature-section__header">
        <div>
          <p className="label page__eyebrow">03 · Results</p>
          <h2 className="feature-section__title" id="watch-finishes-title">Recent finishes</h2>
        </div>
        <span className="label feature-section__meta">this session</span>
      </div>
      {finishes.length === 0 ? (
        <EmptyState
          title={connection === 'open' ? 'No finishes received' : 'Results unavailable'}
          description={
            connection === 'open'
              ? 'Completed run-scoped games will appear here when game_end arrives.'
              : 'Session finishes are cleared on disconnect so old runs are not mistaken for current results.'
          }
        />
      ) : (
        <ul className="feature-rule-list">
          {finishes.map((slot) => (
            <li className="watch-finish-row" key={slot.key}>
              <span className="label feature-section__meta">{formatClock(toEpochMs(slot.endedAt))}</span>
              <span className="mono">
                Game {slot.game} · {slot.runId ? `run ${slot.runId}` : 'legacy run'}
              </span>
              <span className="watch-finish-row__result mono">
                {slot.result ?? 'finished'}{typeof slot.plies === 'number' ? ` · ${slot.plies} plies` : ''}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
