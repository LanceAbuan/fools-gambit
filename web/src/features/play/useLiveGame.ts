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
  orientation: ReturnType<typeof sessionStore.getState>['orientation'];
  playToken: string | null;
  socketState: ReturnType<typeof sessionStore.getState>['socketState'];
  newGame: (input: NewGameRequest) => Promise<unknown>;
  loadGame: (gameId: string) => Promise<unknown>;
  move: (input: MoveRequest) => Promise<boolean>;
  undo: () => Promise<boolean>;
  resign: () => Promise<boolean>;
  reset: () => void;
}

/** Store-backed, server-authoritative game plus topic/reconnect handling. */
export function useLiveGame(enabled: boolean, onError: (message: string) => void): LiveGameApi {
  const game = usePlayStore((state) => state.game);
  const gameId = usePlayStore((state) => state.gameId);
  const status = usePlayStore((state) => state.status);
  const error = usePlayStore((state) => state.error);
  const newGame = usePlayStore((state) => state.newGame);
  const loadGame = usePlayStore((state) => state.loadGame);
  const move = usePlayStore((state) => state.move);
  const undo = usePlayStore((state) => state.undo);
  const resign = usePlayStore((state) => state.resign);
  const reset = usePlayStore((state) => state.reset);
  const sessionGameId = useSessionStore((state) => state.gameId);
  const playToken = useSessionStore((state) => state.playToken);
  const orientation = useSessionStore((state) => state.orientation);
  const socketState = useSessionStore((state) => state.socketState);
  const attemptedLoad = useRef<string | null>(null);

  useEffect(() => {
    if (error) onError(error);
  }, [error, onError]);

  useEffect(() => {
    if (!enabled || !sessionGameId || game || attemptedLoad.current === sessionGameId) return;
    attemptedLoad.current = sessionGameId;
    void loadGame(sessionGameId);
  }, [enabled, sessionGameId, game, loadGame]);

  useEffect(() => {
    if (!enabled || !gameId) return;
    socket.start();
    return watchGameTopic(gameId, playToken);
  }, [enabled, gameId, playToken]);

  useEffect(() => {
    if (!enabled || !gameId) return;
    let previous = socket.state;
    return socket.onStatus((state) => {
      if (state === 'open' && previous !== 'open') void loadGame(gameId);
      previous = state;
    });
  }, [enabled, gameId, loadGame]);

  // Position frames omit SAN history. The binding applies the position
  // immediately; fetch the authoritative snapshot so the move list, check,
  // and result never drift from the server.
  useEffect(() => {
    if (!enabled || !gameId) return;
    let timer: number | undefined;
    const off = socket.onMessage((message) => {
      if (message.topic !== `game:${gameId}` || message.type !== 'position') return;
      if (timer !== undefined) window.clearTimeout(timer);
      timer = window.setTimeout(() => void loadGame(gameId), 60);
    });
    return () => {
      off();
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [enabled, gameId, loadGame]);

  const load = useCallback((id: string) => loadGame(id), [loadGame]);

  return {
    game,
    gameId,
    status,
    error,
    orientation,
    playToken,
    socketState,
    newGame,
    loadGame: load,
    move,
    undo,
    resign,
    reset,
  };
}