import { useCallback, useEffect, useMemo, useState } from 'react';
import { api, type ColorOrRandom, type GameState, type MoveRequest, type Opponent, type Strength } from '../../lib/api';
import { oppositeColor } from '../../lib/chess';
import { useBackendAvailability } from './useBackendAvailability';
import { useBoardInteraction } from './useBoardInteraction';
import { useDemoGame } from './useDemoGame';
import { useLiveGame } from './useLiveGame';

export type PlayMode = 'live' | 'demo';

export function usePlayController() {
  const [mode, setMode] = useState<PlayMode>('live');
  const [color, setColor] = useState<ColorOrRandom>('white');
  const [opponent, setOpponent] = useState<Opponent>('fool');
  const [strength, setStrength] = useState<Strength>('curious');
  const [flipped, setFlipped] = useState(false);
  const availability = useBackendAvailability();
  const live = useLiveGame(mode === 'live', availability.noteError);
  const demo = useDemoGame();

  const game: GameState | null = mode === 'live' ? live.game : demo.game;
  const playerOrientation = mode === 'live' ? live.orientation : demo.orientation;
  const viewOrientation = flipped ? oppositeColor(playerOrientation) : playerOrientation;
  const isSubmitting = mode === 'live' ? live.status === 'submitting' : false;
  const isLoading = mode === 'live' && live.status === 'loading' && !game;
  const isBusy = isSubmitting || (mode === 'demo' && demo.thinking);
  const { move: liveMove, undo: liveUndo, resign: liveResign, reset: resetLive, newGame } = live;
  const {
    move: demoMove,
    undo: demoUndo,
    resign: demoResign,
    start: beginDemo,
    stop: stopDemo,
    pgn: demoPgn,
  } = demo;

  useEffect(() => {
    if (opponent !== 'fool' && availability.unavailable[opponent]) setOpponent('fool');
  }, [availability.unavailable, opponent]);

  useEffect(() => {
    setFlipped(false);
  }, [game?.game_id]);

  const submitMove = useCallback(
    async (input: MoveRequest): Promise<boolean> => {
      if (mode === 'demo') return demoMove(input);
      return liveMove(input);
    },
    [mode, demoMove, liveMove],
  );

  const board = useBoardInteraction({
    game,
    playerOrientation,
    interactive: !isBusy && (mode === 'demo' || live.status !== 'loading'),
    submitMove,
  });

  const flip = useCallback(() => setFlipped((value) => !value), []);

  const startLive = useCallback(async () => {
    stopDemo();
    resetLive();
    setMode('live');
    setFlipped(false);
    await newGame({ color, opponent, strength });
  }, [color, opponent, strength, stopDemo, resetLive, newGame]);

  const startDemo = useCallback(() => {
    resetLive();
    beginDemo(color);
    setMode('demo');
    setFlipped(false);
  }, [color, beginDemo, resetLive]);

  const exitDemo = useCallback(() => {
    stopDemo();
    setMode('live');
  }, [stopDemo]);

  const undo = useCallback(async () => {
    if (mode === 'demo') return demoUndo();
    return liveUndo();
  }, [mode, demoUndo, liveUndo]);

  const resign = useCallback(async () => {
    if (mode === 'demo') return demoResign();
    return liveResign();
  }, [mode, demoResign, liveResign]);

  const exportPgn = useCallback(async (): Promise<string> => {
    if (mode === 'demo') return demoPgn();
    if (!live.gameId) throw new Error('No game is available to export.');
    return api.getGamePgn(live.gameId, live.playToken);
  }, [mode, demoPgn, live.gameId, live.playToken]);

  const canUndo = useMemo(() => {
    if (!game || isBusy) return false;
    if (mode === 'demo' && demo.thinking) return false;
    return game.status === 'finished' || game.moves.length > 0;
  }, [game, isBusy, mode, demo.thinking]);

  const canResign = !!game && game.status === 'active' && !isBusy;

  return {
    mode,
    game,
    color,
    setColor,
    opponent,
    setOpponent,
    strength,
    setStrength,
    playerOrientation,
    viewOrientation,
    flipped,
    flip,
    backend: availability.backend,
    unavailable: availability.unavailable,
    retryHealth: availability.checkHealth,
    socketState: live.socketState,
    error: mode === 'live' ? live.error : null,
    isSubmitting,
    isLoading,
    isBusy,
    canUndo,
    canResign,
    startLive,
    startDemo,
    exitDemo,
    undo,
    resign,
    exportPgn,
    ...board,
  };
}