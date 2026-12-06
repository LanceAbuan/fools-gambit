import { isValidTopic } from './protocol';

export interface TopicRegistration {
  topic: string;
  lastSeq: number;
  token: string | null;
}

export interface TopicSnapshot {
  topic: string;
  lastSeq: number;
  hasToken: boolean;
}

export interface SubscribeOptions {
  /** Undefined keeps an existing token; null clears it. Never persisted. */
  token?: string | null;
}

/** In-memory topic registry. Raw tokens never appear in snapshots or JSON. */
export class TopicRegistry {
  private registrations = new Map<string, TopicRegistration>();

  subscribe(topic: string, options: SubscribeOptions = {}): TopicRegistration {
    if (!isValidTopic(topic)) throw new Error(`Invalid topic: ${topic}`);
    const existing = this.registrations.get(topic);
    const token =
      options.token === undefined ? (existing?.token ?? null) : options.token;
    const registration: TopicRegistration = {
      topic,
      lastSeq: existing?.lastSeq ?? 0,
      token: token || null,
    };
    this.registrations.set(topic, registration);
    return { ...registration };
  }

  unsubscribe(topic: string): boolean {
    return this.registrations.delete(topic);
  }

  has(topic: string): boolean {
    return this.registrations.has(topic);
  }

  get(topic: string): TopicRegistration | undefined {
    const registration = this.registrations.get(topic);
    return registration ? { ...registration } : undefined;
  }

  setLastSeq(topic: string, seq: number): void {
    const registration = this.registrations.get(topic);
    if (registration) registration.lastSeq = seq;
  }

  entries(): TopicRegistration[] {
    return [...this.registrations.values()].map((registration) => ({ ...registration }));
  }

  topics(): string[] {
    return [...this.registrations.keys()];
  }

  get size(): number {
    return this.registrations.size;
  }

  clear(): void {
    this.registrations.clear();
  }

  snapshot(): TopicSnapshot[] {
    return this.entries().map(({ topic, lastSeq, token }) => ({
      topic,
      lastSeq,
      hasToken: token !== null,
    }));
  }

  toJSON(): TopicSnapshot[] {
    return this.snapshot();
  }
}