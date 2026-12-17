import { describe, expect, it, vi } from 'vitest';
import { z } from 'zod';
import { createHttpClient, DEFAULT_REQUEST_TIMEOUT_MS, PLAY_ACTION_TIMEOUT_MS } from './http';
import { ResponseValidationError, TimeoutError } from './errors';

function jsonResponse(body: unknown): Response {
  return {
    ok: true,
    status: 200,
    statusText: 'OK',
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as unknown as Response;
}

describe('http client timeouts', () => {
  it('applies a default timeout signal and combines a caller abort signal', async () => {
    const signals: Array<AbortSignal | null | undefined> = [];
    const fetchImpl = async (_url: RequestInfo | URL, init?: RequestInit) => {
      signals.push(init?.signal);
      return jsonResponse({ ok: true });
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

  it('maps a timeout during JSON body read to client TimeoutError instead of invalid_json', async () => {
    const fetchImpl = async () =>
      ({
        ok: true,
        status: 200,
        statusText: 'OK',
        json: async () => {
          throw new DOMException('The operation was aborted due to timeout', 'TimeoutError');
        },
        text: async () => '',
      }) as unknown as Response;
    const client = createHttpClient({
      baseUrl: 'http://api.test',
      fetchImpl: fetchImpl as typeof fetch,
    });
    const error = await client
      .request('/x', z.object({ ok: z.boolean() }))
      .catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(TimeoutError);
    expect(error).not.toBeInstanceOf(ResponseValidationError);
  });

  it('maps a timeout during text body read to client TimeoutError', async () => {
    const fetchImpl = async () =>
      ({
        ok: true,
        status: 200,
        statusText: 'OK',
        json: async () => ({}),
        text: async () => {
          throw new DOMException('The operation was aborted due to timeout', 'TimeoutError');
        },
      }) as unknown as Response;
    const client = createHttpClient({
      baseUrl: 'http://api.test',
      fetchImpl: fetchImpl as typeof fetch,
    });
    await expect(client.text('/games/g1/pgn')).rejects.toBeInstanceOf(TimeoutError);
  });

  it('keeps non-abort malformed JSON as ResponseValidationError', async () => {
    const fetchImpl = async () =>
      ({
        ok: true,
        status: 200,
        statusText: 'OK',
        json: async () => {
          throw new SyntaxError('Unexpected token');
        },
        text: async () => '',
      }) as unknown as Response;
    const client = createHttpClient({
      baseUrl: 'http://api.test',
      fetchImpl: fetchImpl as typeof fetch,
    });
    await expect(client.request('/x', z.object({ ok: z.boolean() }))).rejects.toBeInstanceOf(
      ResponseValidationError,
    );
  });

  it('fallback combined signal cleans up listeners after the request settles', async () => {
    const signalClass = AbortSignal as unknown as { any?: unknown };
    const originalAny = signalClass.any;
    signalClass.any = undefined;
    try {
      let captured: AbortSignal | null | undefined;
      const caller = new AbortController();
      const removeSpy = vi.spyOn(caller.signal, 'removeEventListener');
      const fetchImpl = async (_url: RequestInfo | URL, init?: RequestInit) => {
        captured = init?.signal;
        return jsonResponse({ ok: true });
      };
      const client = createHttpClient({
        baseUrl: 'http://api.test',
        fetchImpl: fetchImpl as typeof fetch,
      });
      await client.request('/x', z.object({ ok: z.boolean() }), {
        signal: caller.signal,
        timeoutMs: 10_000,
      });
      expect(captured?.aborted).toBe(false);
      expect(removeSpy).toHaveBeenCalled();
      caller.abort('late');
      expect(captured?.aborted).toBe(false);
      removeSpy.mockRestore();
    } finally {
      signalClass.any = originalAny;
    }
  });

  it('fallback combined signal preserves the caller abort reason', async () => {
    const signalClass = AbortSignal as unknown as { any?: unknown };
    const originalAny = signalClass.any;
    signalClass.any = undefined;
    try {
      const caller = new AbortController();
      const reason = new Error('cancelled by caller');
      let captured: AbortSignal | null | undefined;
      const fetchImpl = (_url: RequestInfo | URL, init?: RequestInit) =>
        new Promise<Response>((_resolve, reject) => {
          captured = init?.signal;
          const signal = init?.signal;
          if (signal?.aborted) {
            reject(signal.reason);
            return;
          }
          signal?.addEventListener('abort', () => reject(signal.reason), { once: true });
        });
      const client = createHttpClient({
        baseUrl: 'http://api.test',
        fetchImpl: fetchImpl as typeof fetch,
      });
      const pending = client.request('/x', z.object({ ok: z.boolean() }), {
        signal: caller.signal,
        timeoutMs: 10_000,
      });
      caller.abort(reason);
      expect(captured?.reason).toBe(reason);
      await expect(pending).rejects.toBe(reason);
    } finally {
      signalClass.any = originalAny;
    }
  });
});

describe('play action timeout budget', () => {
  it('exceeds the server action budget', () => {
    expect(PLAY_ACTION_TIMEOUT_MS).toBeGreaterThanOrEqual(35_000);
  });
});
