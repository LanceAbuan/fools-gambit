import { wsUrlFromBase } from '../api/config';
import { SocketConnection } from './connection';
import {
  HeartbeatMonitor,
  TRAIN_STALE_MS,
  TRAIN_STALE_ON_REFOCUS_MS,
  WATCHDOG_TICK_MS,
} from './heartbeat';
import { nextSocketState, type SocketEvent, type SocketState } from './machine';
import { isValidTopic, parseServerMessage, type ServerMessage } from './protocol';
import { ReconnectController } from './reconnect';
import { TopicRegistry, type SubscribeOptions, type TopicSnapshot } from './topics';

export type MessageHandler = (message: ServerMessage) => void;
export type StatusHandler = (state: SocketState) => void;

export interface GambitSocketOptions {
  WebSocketImpl?: typeof WebSocket;
  now?: () => number;
  backoffBaseMs?: number;
  backoffMaxMs?: number;
  forceCloseGraceMs?: number;
  heartbeat?: {
    tickMs?: number;
    staleMs?: number;
    refocusStaleMs?: number;
  };
}

const DEFAULT_FORCE_CLOSE_GRACE_MS = 2_000;

/** One reconnecting WebSocket with a topic registry and stale-peer detection. */
export class GambitSocket {
  private currentState: SocketState = 'idle';
  private outboundSeq = 0;
  private readonly registry = new TopicRegistry();
  private readonly messageHandlers = new Set<MessageHandler>();
  private readonly statusHandlers = new Set<StatusHandler>();
  private readonly heartbeat: HeartbeatMonitor;
  private readonly reconnect: ReconnectController;
  private readonly connection: SocketConnection;
  private readonly WebSocketImpl: typeof WebSocket | null;

  constructor(
    url: string,
    options: GambitSocketOptions = {},
  ) {
    this.WebSocketImpl =
      options.WebSocketImpl ??
      (typeof globalThis.WebSocket === 'function' ? globalThis.WebSocket : null);
    const now = options.now ?? Date.now;
    this.heartbeat = new HeartbeatMonitor({
      now,
      tickMs: options.heartbeat?.tickMs ?? WATCHDOG_TICK_MS,
      staleMs: options.heartbeat?.staleMs ?? TRAIN_STALE_MS,
      refocusStaleMs: options.heartbeat?.refocusStaleMs ?? TRAIN_STALE_ON_REFOCUS_MS,
      onStale: () => this.connection.forceReconnect(),
    });
    this.reconnect = new ReconnectController({
      baseMs: options.backoffBaseMs ?? 1_000,
      maxMs: options.backoffMaxMs ?? 15_000,
      isAllowed: () => this.currentState === 'backoff',
      onRetry: () => {
        this.transition('RETRY');
        this.connection.open();
      },
    });
    this.connection = new SocketConnection({
      url,
      WebSocketImpl: this.WebSocketImpl,
      forceCloseGraceMs: options.forceCloseGraceMs ?? DEFAULT_FORCE_CLOSE_GRACE_MS,
      onOpen: () => this.handleOpen(),
      onMessage: (data) => this.handleMessage(data),
      onClose: () => this.handleClose(),
      onFailure: () => this.handleConnectFailure(),
    });
  }

  get state(): SocketState {
    return this.currentState;
  }

  get status(): SocketState {
    return this.currentState;
  }

  get topicCount(): number {
    return this.registry.size;
  }

  getTopics(): TopicSnapshot[] {
    return this.registry.snapshot();
  }

  getLastSeq(topic: string): number {
    return this.registry.get(topic)?.lastSeq ?? 0;
  }

  onMessage(handler: MessageHandler): () => void {
    this.messageHandlers.add(handler);
    return () => this.messageHandlers.delete(handler);
  }

  onStatus(handler: StatusHandler): () => void {
    this.statusHandlers.add(handler);
    return () => this.statusHandlers.delete(handler);
  }

  subscribe(topic: string, options: SubscribeOptions = {}): void {
    if (!isValidTopic(topic)) throw new Error(`Invalid topic: ${topic}`);
    if (this.currentState === 'disposed') return;
    this.registry.subscribe(topic, options);
    this.heartbeat.markSeen(topic);
    if (this.currentState === 'open') this.sendSubscribe(topic);
  }

  unsubscribe(topic: string): void {
    if (!isValidTopic(topic)) throw new Error(`Invalid topic: ${topic}`);
    if (this.currentState === 'disposed') return;
    if (!this.registry.unsubscribe(topic)) return;
    this.heartbeat.forget(topic);
    if (this.currentState === 'open') this.sendUnsubscribe(topic);
  }

  start(): void {
    if (this.currentState !== 'idle') return;
    this.transition('START');
    this.reconnect.reset();
    this.heartbeat.start(this.registry.topics());
    this.connection.open();
  }

  stop(): void {
    if (this.currentState === 'disposed') return;
    this.transition('STOP');
    this.reconnect.cancel();
    this.reconnect.reset();
    this.heartbeat.stop();
    this.connection.close();
  }

  destroy(): void {
    if (this.currentState === 'disposed') return;
    this.stop();
    this.transition('DISPOSE');
    this.messageHandlers.clear();
    this.statusHandlers.clear();
    this.registry.clear();
    this.heartbeat.clear();
  }

  private transition(event: SocketEvent): void {
    const next = nextSocketState(this.currentState, event);
    if (next === this.currentState) return;
    this.currentState = next;
    for (const handler of this.statusHandlers) handler(next);
  }

  private handleOpen(): void {
    this.reconnect.reset();
    this.heartbeat.start(this.registry.topics());
    this.transition('OPEN');
    for (const topic of this.registry.topics()) this.sendSubscribe(topic);
  }

  private handleMessage(data: string): void {
    const message = parseServerMessage(data);
    if (!message) return;
    // Control frames (error/unsubscribed) use seq 0 and are not evidence that
    // the server is feeding the topic; never reset lastSeq or the heartbeat.
    const dataBearing =
      message.seq > 0 && message.type !== 'error' && message.type !== 'unsubscribed';
    if (dataBearing && this.registry.has(message.topic)) {
      this.registry.setLastSeq(message.topic, message.seq);
      this.heartbeat.markSeen(message.topic);
    }
    for (const handler of this.messageHandlers) handler(message);
  }

  private handleClose(): void {
    if (this.currentState === 'idle' || this.currentState === 'disposed') return;
    this.transition('CLOSE');
    this.reconnect.schedule();
  }

  private handleConnectFailure(): void {
    if (this.currentState === 'idle' || this.currentState === 'disposed') return;
    this.transition('CLOSE');
    this.reconnect.schedule();
  }

  private sendSubscribe(topic: string): void {
    const registration = this.registry.get(topic);
    if (!registration || !this.connection.isOpen) return;
    this.outboundSeq += 1;
    this.connection.send({
      seq: this.outboundSeq,
      type: 'subscribe',
      topic,
      last_seq: registration.lastSeq,
      ...(registration.token ? { token: registration.token } : {}),
    });
  }

  private sendUnsubscribe(topic: string): void {
    if (!this.connection.isOpen) return;
    this.outboundSeq += 1;
    this.connection.send({ seq: this.outboundSeq, type: 'unsubscribe', topic });
  }
}

export const socket = new GambitSocket(wsUrlFromBase());