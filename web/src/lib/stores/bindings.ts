import { socket as defaultSocket, type GambitSocket } from '../ws/socket';
import { metricsStore } from './metrics';
import { playStore } from './play';
import { sessionStore } from './session';
import { watchStore } from './watch';

/** Wire the shared socket into the stores. Returns an idempotent teardown. */
export function bindSocketToStores(socket: GambitSocket = defaultSocket): () => void {
  const offStatus = socket.onStatus((state) => {
    sessionStore.getState().setSocketState(state);
    watchStore.getState().setConnection(state);
  });
  const offMessage = socket.onMessage((message) => {
    watchStore.getState().ingest(message);
    if (message.type === 'metrics') metricsStore.getState().ingest(message.payload);

    if (message.type === 'error') {
      const text =
        typeof message.payload.message === 'string'
          ? message.payload.message
          : 'WebSocket request was rejected.';
      const activeGameId = sessionStore.getState().gameId;
      // Only game-topic errors belong on the Play surface; Watch/Training
      // errors must not leak into a stale Play banner.
      if (activeGameId && message.topic === `game:${activeGameId}`) {
        playStore.getState().reportError(text);
      }
      return;
    }
    const gameId = sessionStore.getState().gameId;
    if (!gameId || message.topic !== `game:${gameId}`) return;
    if (message.type === 'state') playStore.getState().applyRemoteState(message.payload);
    if (message.type === 'position') playStore.getState().applyPosition(message.payload);
  });
  return () => {
    offStatus();
    offMessage();
  };
}

/** Subscribe the shared socket to a game topic. Returns an unsubscribe fn. */
export function watchGameTopic(gameId: string, token?: string | null): () => void {
  const topic = `game:${gameId}`;
  defaultSocket.subscribe(topic, { token });
  return () => defaultSocket.unsubscribe(topic);
}