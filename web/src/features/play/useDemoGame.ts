import { useCallback, useEffect, useRef, useState } from 'react';
import type { Color, ColorOrRandom, GameState, MoveRequest } from '../../lib/api';
import { LocalGame } from '../../lib/chess';

export interface DemoGameApi {
  game: GameState | null;
  orientation: Color;
  thinking: boolean;
  start: (color: ColorOrRandom) => void;
  stop: () => void;
  move: (input: MoveRequest) => boolean;
  undo: () => boolean;
  resign: () => boolean;
  pgn: () => string;
}

/** Offline practice against a random local Fool. Always labelled as demo. */
export function useDemoGame(): DemoGameApi {
  const [game, setGame] = useState<GameState | null>(null);
  const [orientation, setOrientation] = useState<Color>('white');
  const [thinking, setThinking] = useState(false);
  const localRef = useRef<LocalGame | null>(null);

  const start = useCallback((color: ColorOrRandom) => {
    const resolved: Color =
      color === 'random' ? (Math.random() < 0.5 ? 'white' : 'black') : color;
    const local = new LocalGame(resolved);
    localRef.current = local;
    setOrientation(resolved);
    setThinking(false);
    if (resolved === 'black') local.randomReply();
    setGame(local.toGameState());
  }, []);

  const stop = useCallback(() => {
    localRef.current = null;
    setThinking(false);
    setGame(null);
  }, []);

  const move = useCallback((input: MoveRequest): boolean => {
    const local = localRef.current;
    if (!local) return false;
    const result = local.move(input);
    if (!result) return false;
    setGame(local.toGameState());
    return true;
  }, []);

  const undo = useCallback((): boolean => {
    const local = localRef.current;
    if (!local || !local.undo()) return false;
    setThinking(false);
    setGame(local.toGameState());
    return true;
  }, []);

  const resign = useCallback((): boolean => {
    const local = localRef.current;
    if (!local || !local.resign()) return false;
    setThinking(false);
    setGame(local.toGameState());
    return true;
  }, []);

  const pgn = useCallback((): string => localRef.current?.pgn() ?? '', []);

  useEffect(() => {
    const local = localRef.current;
    if (!local || !game || game.status !== 'active' || local.humanTurn) return;
    setThinking(true);
    const timer = window.setTimeout(() => {
      if (localRef.current !== local) return;
      local.randomReply();
      setGame(local.toGameState());
      setThinking(false);
    }, 380);
    return () => window.clearTimeout(timer);
  }, [game]);

  return { game, orientation, thinking, start, stop, move, undo, resign, pgn };
}