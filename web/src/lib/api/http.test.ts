import { describe, expect, it } from 'vitest';
import { z } from 'zod';
import { createHttpClient, DEFAULT_REQUEST_TIMEOUT_MS } from './http';

describe('http client timeouts', () => {
  it('applies a default timeout signal and combines a caller abort signal', async () => {
    const signals: Array<AbortSignal | null | undefined> = [];
    const fetchImpl = async (_url: RequestInfo | URL, init?: RequestInit) => {
      signals.push(init?.signal);
      return {
        ok: true,
        status: 200,
        statusText: 'OK',
        json: async () => ({ ok: true }),
        text: async () => '',
      } as unknown as Response;
    };
    const client = createHttpClient({
      baseUrl: 'http://api.test',
      fetchImpl: fetchImpl as typeof fetch,
    });
    const schema = z.object({ ok: z.boolean() });
    expect(DEFAULT_REQUEST_TIMEOUT_MS).toBeGreaterThan(0);

    await client.request('/x', schema);
    expect(signals[0]).toBeInstanceOf(AbortSignal);

    const caller = new AbortController();
    await client.request('/x', schema, { signal: caller.signal });
    expect(signals[1]).toBeInstanceOf(AbortSignal);
    expect(signals[1]).not.toBe(caller.signal);
    caller.abort();
    expect(signals[1]?.aborted).toBe(true);
  });
});
