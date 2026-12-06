import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { FakeWebSocket } from '../../test/FakeWebSocket';
import { GambitSocket, type GambitSocketOptions } from './socket';

function createSocket(options: GambitSocketOptions = {}): GambitSocket {
  return new GambitSocket('ws://test/ws', {
    WebSocketImpl: FakeWebSocket as unknown as typeof WebSocket,
    ...options,
  });
}

describe('GambitSocket reconnect', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    FakeWebSocket.reset();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('backs off 1s then 2s and resubscribes with last seq and token', () => {
    const socket = createSocket();
    socket.subscribe('game:abc123', { token: 'play-secret' });
    socket.start();

    const first = FakeWebSocket.instances[0]!;
    first.open();
    first.message({ seq: 5, topic: 'game:abc123', type: 'state', payload: {}, ts: 'now' });
    first.serverClose();
    expect(socket.state).toBe('backoff');

    vi.advanceTimersByTime(999);
    expect(FakeWebSocket.instances).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(FakeWebSocket.instances).toHaveLength(2);

    const second = FakeWebSocket.instances[1]!;
    second.serverClose();
    vi.advanceTimersByTime(1_999);
    expect(FakeWebSocket.instances).toHaveLength(2);
    vi.advanceTimersByTime(1);
    expect(FakeWebSocket.instances).toHaveLength(3);

    const third = FakeWebSocket.instances[2]!;
    third.open();
    const subscribe = third.frames().find((frame) => frame.type === 'subscribe');
    expect(subscribe).toMatchObject({
      topic: 'game:abc123',
      last_seq: 5,
      token: 'play-secret',
    });
    socket.destroy();
  });

  it('reconnects when the train heartbeat goes stale', () => {
    const socket = createSocket({
      heartbeat: { tickMs: 1_000, staleMs: 2_500, refocusStaleMs: 1_500 },
    });
    socket.subscribe('train');
    socket.start();
    FakeWebSocket.instances[0]!.open();

    vi.advanceTimersByTime(3_000);
    expect(socket.state).toBe('backoff');
    vi.advanceTimersByTime(1_000);
    expect(FakeWebSocket.instances).toHaveLength(2);
    socket.destroy();
  });

  it('does not reconnect after an intentional stop', () => {
    const socket = createSocket();
    socket.start();
    FakeWebSocket.instances[0]!.open();
    socket.stop();

    vi.advanceTimersByTime(60_000);
    expect(FakeWebSocket.instances).toHaveLength(1);
    expect(socket.state).toBe('idle');
    socket.destroy();
  });
});