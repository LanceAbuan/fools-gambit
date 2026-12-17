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
  const autoRetryLoad = usePlayStore((state) => state.autoRetryLoad);
  const syncGame = usePlayStore((state) => state.syncGame);
  const move = usePlayStore((state) => state.move);
  const undo = usePlayStore((state) => state.undo);
  const resign = usePlayStore((state) => state.resign);
  const dismissError = usePlayStore((state) => state.dismissError);
  const reset = usePlayStore((state) => state.reset);
  const sessionGameId = useSessionStore((state) => state.gameId);
  const playToken = useSessionStore((state) => state.playToken);
  const orientation = useSessionStore((state) => state.orientation);
  const socketState = useSessionStore((state) => state.socketState);
  const pendingSyncRef = useRef(false);

  useEffect(() => {
    if (error) onError(error);
  }, [error, errorSeq, onError]);

  useEffect(() => {
    if (!enabled || !sessionGameId || game?.game_id === sessionGameId) return;
    const current = playStore.getState();
    // newGame()/loadGame() set status=loading while their authoritative fetch
    // is in flight; avoid issuing a duplicate request for the same identity.
    if (current.status === 'loading' || current.status === 'submitting') return;
    if (current.status === 'error') {
      // The one automatic retry is persisted in the store per gameId, so a
      // remount after dismissal cannot resurrect the error or retry again.
      void autoRetryLoad(sessionGameId);
      return;
    }
    void loadGame(sessionGameId);
  }, [enabled, sessionGameId, game, loadGame, autoRetryLoad, status, errorSeq]);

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
        const activeId = sessionStore.getState().gameId;
        if (activeId) {
          const current = playStore.getState();
          if (current.gameId === activeId && current.game?.game_id === activeId) {
            void syncGame(activeId);
          } else if (current.status === 'error') {
            void autoRetryLoad(activeId);
          }
        }
      }
      previous = state;
    });
  }, [enabled, gameId, autoRetryLoad, syncGame]);

  // Position frames omit SAN history. The binding applies the position
  // immediately; fetch the authoritative snapshot so the move list, check,
  // and result never drift from the server. If the frame arrives while a
  // load/mutation is in flight, queue one refresh for when it settles.
  useEffect(() => {
    if (!enabled || !gameId) return;
    let timer: number | undefined;
    const requestSync = () => {
      const current = playStore.getState();
      if (current.gameId !== gameId || !current.game) return;
      if (current.status === 'loading' || current.status === 'submitting') {
        pendingSyncRef.current = true;
        return;
      }
      pendingSyncRef.current = false;
      void syncGame(gameId);
    };
    const off = socket.onMessage((message) => {
      if (message.topic !== `game:${gameId}` || message.type !== 'position') return;
      if (timer !== undefined) window.clearTimeout(timer);
      // Silent refresh: do not flip the board to a loading skeleton or bump
      // the generation while a move/undo response may still be in flight.
      timer = window.setTimeout(requestSync, 60);
    });
    return () => {
      off();
      if (timer !== undefined) window.clearTimeout(timer);
      pendingSyncRef.current = false;
    };
  }, [enabled, gameId, syncGame]);

  useEffect(() => {
    if (!enabled || !gameId || !pendingSyncRef.current) return;
    const current = playStore.getState();
    if (current.gameId !== gameId || !current.game) {
      pendingSyncRef.current = false;
      return;
    }
    if (current.status === 'loading' || current.status === 'submitting') return;
    pendingSyncRef.current = false;
    void syncGame(gameId);
  }, [enabled, gameId, status, syncGame]);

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