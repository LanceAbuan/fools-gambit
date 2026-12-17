import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { FakeWebSocket } from '../../test/FakeWebSocket';
import { nextSocketState } from './machine';
import { GambitSocket, type GambitSocketOptions } from './socket';

function createSocket(options: GambitSocketOptions = {}): GambitSocket {
  return new GambitSocket('ws://test/ws', {
    WebSocketImpl: FakeWebSocket as unknown as typeof WebSocket,
    ...options,
  });
}

describe('socket state machine', () => {
  it('has explicit lifecycle transitions', () => {
    expect(nextSocketState('idle', 'START')).toBe('connecting');
    expect(nextSocketState('connecting', 'OPEN')).toBe('open');
    expect(nextSocketState('open', 'CLOSE')).toBe('backoff');
    expect(nextSocketState('backoff', 'RETRY')).toBe('connecting');
    expect(nextSocketState('backoff', 'STOP')).toBe('idle');
    expect(nextSocketState('disposed', 'START')).toBe('disposed');
  });
});

describe('GambitSocket lifecycle', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    FakeWebSocket.reset();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('connects, subscribes with a redacted registry, tracks seq, and tears down twice safely', () => {
    const socket = createSocket();
    const states: string[] = [];
    socket.onStatus((state) => states.push(state));

    socket.subscribe('game:abc123', { token: 'play-secret' });
    socket.start();
    expect(socket.state).toBe('connecting');

    const ws = FakeWebSocket.instances[0]!;
    ws.open();
    expect(socket.state).toBe('open');

    const subscribe = ws.frames().find((frame) => frame.type === 'subscribe');
    expect(subscribe).toMatchObject({
      type: 'subscribe',
      topic: 'game:abc123',
      last_seq: 0,
      token: 'play-secret',
    });
    expect(socket.getTopics()).toEqual([
      { topic: 'game:abc123', lastSeq: 0, hasToken: true },
    ]);
    expect(JSON.stringify(socket.getTopics())).not.toContain('play-secret');

    ws.message({ seq: 4, topic: 'game:abc123', type: 'state', payload: {}, ts: 'now' });
    expect(socket.getLastSeq('game:abc123')).toBe(4);

    socket.stop();
    socket.stop();
    expect(socket.state).toBe('idle');
    vi.advanceTimersByTime(60_000);
    expect(FakeWebSocket.instances).toHaveLength(1);

    socket.destroy();
    socket.destroy();
    expect(socket.state).toBe('disposed');
    expect(states).toEqual(['connecting', 'open', 'idle', 'disposed']);
  });

  it('unsubscribes and removes the topic from the registry', () => {
    const socket = createSocket();
    socket.subscribe('lobby');
    socket.start();
    const ws = FakeWebSocket.instances[0]!;
    ws.open();

    socket.unsubscribe('lobby');
    expect(socket.topicCount).toBe(0);
    expect(ws.frames().at(-1)).toMatchObject({ type: 'unsubscribe', topic: 'lobby' });
    socket.destroy();
  });

  it('does not let seq-0 control frames reset lastSeq', () => {
    const socket = createSocket();
    socket.subscribe('train');
    socket.start();
    const ws = FakeWebSocket.instances[0]!;
    ws.open();
    ws.message({ seq: 7, topic: 'train', type: 'metrics', payload: {}, ts: 'now' });
    expect(socket.getLastSeq('train')).toBe(7);
    ws.message({ seq: 0, topic: 'train', type: 'error', payload: { message: 'no' }, ts: 'now' });
    ws.message({ seq: 0, topic: 'train', type: 'unsubscribed', payload: {}, ts: 'now' });
    expect(socket.getLastSeq('train')).toBe(7);
    socket.destroy();
  });

  it('rejects invalid topics without opening a socket', () => {
    const socket = createSocket();
    expect(() => socket.subscribe('game:bad id')).toThrow('Invalid topic');
    expect(() => socket.subscribe('unknown')).toThrow('Invalid topic');
    expect(socket.topicCount).toBe(0);
  });
});