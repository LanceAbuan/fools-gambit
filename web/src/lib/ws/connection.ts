import { serializeFrame, type SubscribeFrame, type UnsubscribeFrame } from './protocol';

const CONNECTING = 0;
const OPEN = 1;
const CLOSING = 2;
const CLOSED = 3;

export interface SocketConnectionOptions {
  url: string;
  WebSocketImpl: typeof WebSocket | null;
  forceCloseGraceMs: number;
  onOpen: () => void;
  onMessage: (data: string) => void;
  onClose: () => void;
  onFailure: () => void;
}

/**
 * Owns one WebSocket at a time. Intentional closes are marked in a WeakSet so
 * their `onclose` can never trigger reconnect; teardown is idempotent.
 */
export class SocketConnection {
  private ws: WebSocket | null = null;
  private forceCloseTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly closedSockets = new WeakSet<WebSocket>();

  constructor(private readonly options: SocketConnectionOptions) {}

  get isOpen(): boolean {
    return this.ws !== null && this.ws.readyState === OPEN;
  }

  get hasSocket(): boolean {
    return this.ws !== null;
  }

  open(): void {
    const Impl = this.options.WebSocketImpl;
    if (!Impl) {
      this.options.onFailure();
      return;
    }
    let ws: WebSocket;
    try {
      ws = new Impl(this.options.url);
    } catch {
      this.options.onFailure();
      return;
    }
    this.ws = ws;
    ws.onopen = () => {
      if (this.ws === ws) this.options.onOpen();
    };
    ws.onmessage = (event: MessageEvent) => {
      if (this.ws === ws && typeof event.data === 'string') {
        this.options.onMessage(event.data);
      }
    };
    ws.onerror = () => undefined;
    ws.onclose = () => this.handleClose(ws);
  }

  send(frame: SubscribeFrame | UnsubscribeFrame): boolean {
    const ws = this.ws;
    if (!ws || ws.readyState !== OPEN) return false;
    try {
      ws.send(serializeFrame(frame));
      return true;
    } catch {
      this.handleClose(ws);
      return false;
    }
  }

  /** Intentional close: no reconnect callback, safe to call repeatedly. */
  close(): void {
    this.clearForceCloseTimer();
    const ws = this.ws;
    this.ws = null;
    if (!ws) return;
    this.closedSockets.add(ws);
    this.detach(ws);
    try {
      ws.close();
    } catch {
      // Already closing.
    }
  }

  /** Ask the peer to close; escalate if the close handshake never completes. */
  forceReconnect(): void {
    const ws = this.ws;
    if (!ws || ws.readyState === CLOSING || ws.readyState === CLOSED) return;
    if (this.forceCloseTimer !== null) return;
    try {
      ws.close();
    } catch {
      // Already closing.
    }
    if (this.ws !== ws) return;
    this.forceCloseTimer = setTimeout(() => {
      this.forceCloseTimer = null;
      this.handleClose(ws);
    }, this.options.forceCloseGraceMs);
  }

  private handleClose(ws: WebSocket): void {
    if (this.closedSockets.has(ws)) return;
    this.closedSockets.add(ws);
    this.clearForceCloseTimer();
    this.detach(ws);
    try {
      if (ws.readyState === CONNECTING || ws.readyState === OPEN) ws.close();
    } catch {
      // Already closing.
    }
    if (this.ws === ws) this.ws = null;
    else if (this.ws !== null) return;
    this.options.onClose();
  }

  private detach(ws: WebSocket): void {
    ws.onopen = null;
    ws.onmessage = null;
    ws.onerror = null;
    ws.onclose = null;
  }

  private clearForceCloseTimer(): void {
    if (this.forceCloseTimer !== null) {
      clearTimeout(this.forceCloseTimer);
      this.forceCloseTimer = null;
    }
  }
}