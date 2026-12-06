export type SocketState = 'idle' | 'connecting' | 'open' | 'backoff' | 'disposed';

export type SocketEvent = 'START' | 'OPEN' | 'CLOSE' | 'RETRY' | 'STOP' | 'DISPOSE';

const TRANSITIONS: Record<SocketState, Partial<Record<SocketEvent, SocketState>>> = {
  idle: { START: 'connecting', STOP: 'idle', DISPOSE: 'disposed' },
  connecting: {
    OPEN: 'open',
    CLOSE: 'backoff',
    STOP: 'idle',
    DISPOSE: 'disposed',
  },
  open: {
    CLOSE: 'backoff',
    STOP: 'idle',
    DISPOSE: 'disposed',
  },
  backoff: {
    OPEN: 'open',
    RETRY: 'connecting',
    STOP: 'idle',
    DISPOSE: 'disposed',
  },
  disposed: {},
};

/** Pure transition function: unknown events leave the state unchanged. */
export function nextSocketState(state: SocketState, event: SocketEvent): SocketState {
  return TRANSITIONS[state][event] ?? state;
}