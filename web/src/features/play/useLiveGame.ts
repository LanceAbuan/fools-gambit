import { useCallback, useEffect, useRef } from 'react';
import type { MoveRequest, NewGameRequest } from '../../lib/api';
import {
  playStore,
  sessionStore,
  usePlayStore,
  useSessionStore,
  watchGameTopic,
  type PlayStatus,
} from '../../lib/stores';
import { socket } from '../../lib/ws';

export interface LiveGameApi {
  game: ReturnType<typeof playStore.getState>['game'];
  gameId: string | null;
  status: PlayStatus;
  error: string | null;
  errorSeq: number;
  orientation: ReturnType<typeof sessionStore.getState>['orientation'];
  playToken: string | null;
  socketState: ReturnType<typeof sessionStore.getState>['socketState'];
  newGame: (input: NewGameRequest) => Promise<unknown>;
  loadGame: (gameId: string) => Promise<unknown>;
  syncGame: (gameId: string) => Promise<boolean>;
  move: (input: MoveRequest) => Promise<boolean>;
  undo: () => Promise<boolean>;
  resign: () => Promise<boolean>;
  dismissError: () => void;
  reset: () => void;
}

/** Store-backed, server-authoritative game plus topic/reconnect handling. */
export function useLiveGame(enabled: boolean, onError: (message: string) => void): LiveGameApi {
  const game = usePlayStore((state) => state.game);
  const gameId = usePlayStore((state) => state.gameId);
  const status = usePlayStore((state) => state.status);
  const error = usePlayStore((state) => state.error);
  const errorSeq = usePlayStore((state) => state.errorSeq);
  const newGame = usePlayStore((state) => state.newGame);
  const loadGame = usePlayStore((state) => state.loadGame);
  const syncGame = usePlayStore((state) => state.syncGame);
  const move = usePlayStore((state) => state.move);
  const undo = usePlayStore((state) => state.undo);
  const resign = usePlayStore((state) => state.resign);
  const dismissError = usePlayStore((state) => state.dismissError);
  const reset = usePlayStore((state) => state.reset);
  const autoRetriedFor = useRef<string | null>(null);
  const sessionGameId = useSessionStore((state) => state.gameId);
  const playToken = useSessionStore((state) => state.playToken);
  const orientation = useSessionStore((state) => state.orientation);
  const socketState = useSessionStore((state) => state.socketState);

  useEffect(() => {
    if (error) onError(error);
  }, [error, errorSeq, onError]);

  useEffect(() => {
    if (!enabled || !sessionGameId || game?.game_id === sessionGameId) return;
    const current = playStore.getState();
    // newGame()/loadGame() set status=loading while their authoritative fetch
    // is in flight; avoid issuing a duplicate request for the same identity.
    if (current.status === 'loading' || current.status === 'submitting') return;
    if (current.status === 'error' && autoRetriedFor.current !== sessionGameId) {
      // One automatic retry on the loading -> error transition recovers a
      // transient failed/timed-out fetch without looping; explicit Retry
      // loading game remains available afterwards.
      autoRetriedFor.current = sessionGameId;
      void loadGame(sessionGameId);
      return;
    }
    if (current.status === 'error') return;
    void loadGame(sessionGameId);
  }, [enabled, sessionGameId, game, loadGame, status, errorSeq]);

  useEffect(() => {
    if (!enabled || !gameId) return;
    socket.start();
    return watchGameTopic(gameId, playToken);
  }, [enabled, gameId, playToken]);

  useEffect(() => {
    if (!enabled || !gameId) return;
    let previous = socket.state;
    return socket.onStatus((state) => {
      if (state === 'open' && previous !== 'open') {
        if (playStore.getState().game) void syncGame(gameId);
        else void loadGame(gameId);
      }
      previous = state;
    });
  }, [enabled, gameId, loadGame, syncGame]);

  // Position frames omit SAN history. The binding applies the position
  // immediately; fetch the authoritative snapshot so the move list, check,
  // and result never drift from the server.
  useEffect(() => {
    if (!enabled || !gameId) return;
    let timer: number | undefined;
    const off = socket.onMessage((message) => {
      if (message.topic !== `game:${gameId}` || message.type !== 'position') return;
      if (timer !== undefined) window.clearTimeout(timer);
      // Silent refresh: do not flip the board to a loading skeleton or bump
      // the generation while a move/undo response may still be in flight.
      timer = window.setTimeout(() => void syncGame(gameId), 60);
    });
    return () => {
      off();
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [enabled, gameId, syncGame]);

  const load = useCallback((id: string) => loadGame(id), [loadGame]);

  return {
    game,
    gameId,
    status,
    error,
    errorSeq,
    orientation,
    playToken,
    socketState,
    newGame,
    loadGame: load,
    syncGame,
    move,
    undo,
    resign,
    dismissError,
    reset,
  };
}