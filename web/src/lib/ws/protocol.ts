export type ServerEventType =
  | 'position'
  | 'state'
  | 'metrics'
  | 'log'
  | 'live'
  | 'game_end'
  | 'lobby'
  | 'error'
  | 'unsubscribed'
  | 'resync';

export interface ServerMessage<T = Record<string, unknown>> {
  seq: number;
  topic: string;
  type: ServerEventType;
  payload: T;
  ts: string;
}

export interface SubscribeFrame {
  seq: number;
  type: 'subscribe';
  topic: string;
  last_seq: number;
  token?: string;
}

export interface UnsubscribeFrame {
  seq: number;
  type: 'unsubscribe';
  topic: string;
}

const TOPIC_PATTERN = /^(lobby|train|game:[A-Za-z0-9]+)$/;

export function isValidTopic(topic: string): boolean {
  return TOPIC_PATTERN.test(topic);
}

export function isGameTopic(topic: string): topic is `game:${string}` {
  return topic.startsWith('game:') && isValidTopic(topic);
}

export function gameIdFromTopic(topic: string): string | null {
  return isGameTopic(topic) ? topic.slice('game:'.length) : null;
}

/** Parse one server frame; malformed or non-object frames are ignored. */
export function parseServerMessage(data: string): ServerMessage | null {
  let raw: unknown;
  try {
    raw = JSON.parse(data);
  } catch {
    return null;
  }
  if (typeof raw !== 'object' || raw === null) return null;
  const frame = raw as Record<string, unknown>;
  if (typeof frame.topic !== 'string' || typeof frame.type !== 'string') return null;
  if (typeof frame.seq !== 'number' || !Number.isFinite(frame.seq)) return null;
  const payload =
    typeof frame.payload === 'object' && frame.payload !== null
      ? (frame.payload as Record<string, unknown>)
      : {};
  return {
    seq: frame.seq,
    topic: frame.topic,
    type: frame.type as ServerEventType,
    payload,
    ts: typeof frame.ts === 'string' ? frame.ts : '',
  };
}

export function serializeFrame(frame: SubscribeFrame | UnsubscribeFrame): string {
  const serialized = JSON.stringify(frame);
  return typeof serialized === 'string' ? serialized : '{}';
}