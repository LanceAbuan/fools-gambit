export const WATCHDOG_TOPIC = 'train';
export const WATCHDOG_TICK_MS = 10_000;
export const TRAIN_STALE_MS = 25_000;
export const TRAIN_STALE_ON_REFOCUS_MS = 15_000;

export interface HeartbeatOptions {
  now: () => number;
  onStale: () => void;
  tickMs?: number;
  staleMs?: number;
  refocusStaleMs?: number;
}

/**
 * Staleness watchdog for the one topic with a server heartbeat (`train`
 * metrics every 10s). Hidden tabs are ignored; refocus checks immediately.
 */
export class HeartbeatMonitor {
  private timer: ReturnType<typeof setInterval> | null = null;
  private listening = false;
  private lastSeen = new Map<string, number>();
  private readonly tickMs: number;
  private readonly staleMs: number;
  private readonly refocusStaleMs: number;

  constructor(private readonly options: HeartbeatOptions) {
    this.tickMs = options.tickMs ?? WATCHDOG_TICK_MS;
    this.staleMs = options.staleMs ?? TRAIN_STALE_MS;
    this.refocusStaleMs = options.refocusStaleMs ?? TRAIN_STALE_ON_REFOCUS_MS;
  }

  start(topics: Iterable<string>): void {
    const now = this.options.now();
    for (const topic of topics) this.lastSeen.set(topic, now);
    if (this.timer === null) {
      this.timer = setInterval(() => this.tick(), this.tickMs);
    }
    if (!this.listening && typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.handleVisibility);
      this.listening = true;
    }
  }

  stop(): void {
    if (this.timer !== null) {
      clearInterval(this.timer);
      this.timer = null;
    }
    if (this.listening && typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.handleVisibility);
    }
    this.listening = false;
  }

  markSeen(topic: string, at: number = this.options.now()): void {
    this.lastSeen.set(topic, at);
  }

  forget(topic: string): void {
    this.lastSeen.delete(topic);
  }

  clear(): void {
    this.lastSeen.clear();
  }

  silentFor(topic: string): number | null {
    const last = this.lastSeen.get(topic);
    return last === undefined ? null : this.options.now() - last;
  }

  private tick(): void {
    if (typeof document !== 'undefined' && document.visibilityState !== 'visible') return;
    this.check(this.staleMs);
  }

  private check(thresholdMs: number): void {
    if (!this.lastSeen.has(WATCHDOG_TOPIC)) return;
    const silent = this.silentFor(WATCHDOG_TOPIC);
    if (silent !== null && silent > thresholdMs) this.options.onStale();
  }

  private readonly handleVisibility = (): void => {
    if (typeof document === 'undefined' || document.visibilityState !== 'visible') return;
    this.check(this.refocusStaleMs);
  };
}