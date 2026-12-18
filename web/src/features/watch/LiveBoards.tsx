import { useState } from 'react';
import { Button, EmptyState, StatusPill } from '../../components/ui';
import type { MetricsSnapshot } from '../../lib/api';
import type { LiveSlot } from '../../lib/live';
import type { SocketState } from '../../lib/ws';
import { CompactBoard } from './CompactBoard';
import { MAX_LIVE_BOARDS } from './useWatchFeed';

const INITIAL_BOARDS = 12;

function LiveBoardCard({ slot }: { slot: LiveSlot }) {
  return (
    <article className="watch-board-card" aria-label={`Live game ${slot.game}`}>
      <div className="watch-board-card__header">
        <h3 className="label">Game {slot.game}</h3>
        <span className="label feature-section__meta">Ply {slot.ply}</span>
      </div>
      <CompactBoard fen={slot.fen} lastMove={slot.move} label={`Game ${slot.game}`} />
      <div className="watch-board-card__footer mono">
        <span>{slot.move || 'awaiting move'}</span>
        <span title={slot.runId ?? undefined}>
          {slot.runId ? `run ${slot.runId}` : 'legacy run'}
        </span>
      </div>
    </article>
  );
}

export interface LiveBoardsProps {
  active: LiveSlot[];
  activeTotal: number;
  staleHidden: number;
  connection: SocketState;
  runId: string | null;
  metrics: MetricsSnapshot | null;
  onReconnect: () => void;
}

export function LiveBoards({
  active,
  activeTotal,
  staleHidden,
  connection,
  runId,
  metrics,
  onReconnect,
}: LiveBoardsProps) {
  const trainerAlive = metrics?.trainer_alive;
  const gate = metrics?.gate_in_progress === true;
  const offline = connection !== 'open';
  const [showAll, setShowAll] = useState(false);
  const collapsible = active.length > INITIAL_BOARDS;
  const visible = collapsible && !showAll ? active.slice(0, INITIAL_BOARDS) : active;

  return (
    <section className="feature-section" aria-labelledby="watch-live-title">
      <div className="feature-section__header">
        <div>
          <p className="label page__eyebrow">01 · Self-play</p>
          <h2 className="feature-section__title" id="watch-live-title">Live boards</h2>
        </div>
        <span className="label feature-section__meta">
          {runId ? `run ${runId} · ` : ''}
          {activeTotal} active
        </span>
      </div>

      {offline ? (
        <EmptyState
          title="Live feed offline"
          description="Current positions are withheld while the socket is disconnected. Reconnect to receive a fresh run-scoped snapshot."
          action={<Button onClick={onReconnect}>Reconnect now</Button>}
        />
      ) : active.length === 0 ? (
        <EmptyState
          title={gate ? 'Arena gate in progress' : 'No live boards'}
          description={
            gate
              ? 'Gate games are not streamed move by move. Self-play boards resume when the arena match ends.'
              : trainerAlive === true
                ? 'The trainer is alive, but no current self-play frame is available. This page will update when the next game starts.'
                : trainerAlive === false
                  ? 'No trainer process is reported. There are no live positions to show.'
                  : 'Connected and waiting for the first self-play frame. No sample or placeholder games are shown.'
          }
        />
      ) : (
        <>
          <div className="watch-board-grid">
            {visible.map((slot) => <LiveBoardCard key={slot.key} slot={slot} />)}
          </div>
          {collapsible || activeTotal > MAX_LIVE_BOARDS || staleHidden > 0 ? (
            <div className="watch-boards-toggle">
              <p className="feature-note mono">
                Rendering {visible.length} of {activeTotal} active boards.
                {staleHidden > 0 ? ` ${staleHidden} stale board${staleHidden === 1 ? '' : 's'} hidden.` : ''}
              </p>
              {collapsible ? (
                <Button size="sm" variant="secondary" onClick={() => setShowAll((value) => !value)}>
                  {showAll ? 'Show fewer boards' : `Show all ${active.length} boards`}
                </Button>
              ) : null}
            </div>
          ) : null}
        </>
      )}
      {!offline && active.length > 0 && trainerAlive === false ? (
        <p className="feature-warning">The trainer is reported offline; these positions may be from the end of its run.</p>
      ) : null}
      {!offline ? (
        <div className="cluster">
          <StatusPill tone={connection === 'open' ? 'live' : 'neutral'} pulse={connection === 'open'}>
            {connection === 'open' ? 'Socket live' : connection}
          </StatusPill>
          {staleHidden > 0 ? <StatusPill tone="warning">{staleHidden} stale hidden</StatusPill> : null}
        </div>
      ) : null}
    </section>
  );
}
