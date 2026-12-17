import type { z } from 'zod';
import { API_BASE, apiUrl } from './config';
import {
  ApiError,
  NetworkError,
  ResponseValidationError,
  TimeoutError,
  type ValidationIssue,
} from './errors';

export interface HttpClientOptions {
  baseUrl?: string;
  fetchImpl?: typeof fetch;
}

export interface RequestOptions extends RequestInit {
  /** Sent as X-Play-Token. Memory-only; never persisted or logged. */
  token?: string | null;
  timeoutMs?: number;
}

export interface HttpClient {
  readonly baseUrl: string;
  request<S extends z.ZodTypeAny>(
    path: string,
    schema: S,
    options?: RequestOptions,
  ): Promise<z.infer<S>>;
  text(path: string, options?: RequestOptions): Promise<string>;
}

// Every request gets a timeout even when the caller omits timeoutMs, so a
// half-open connection cannot leave Play/Archive/Training actions pending
// forever. Callers can override (health uses 6s) or disable with <= 0.
export const DEFAULT_REQUEST_TIMEOUT_MS = 10_000;
// Play actions can wait on a 30s Stockfish search or a cold NN model load on
// the server; keep the client budget above the server's worst-case action.
export const PLAY_ACTION_TIMEOUT_MS = 45_000;

interface CombinedSignal {
  signal: AbortSignal | undefined;
  cleanup: () => void;
}

function combineSignals(
  signal: AbortSignal | null | undefined,
  timeoutSignal: AbortSignal | undefined,
): CombinedSignal {
  if (!signal) return { signal: timeoutSignal, cleanup: () => {} };
  if (!timeoutSignal) return { signal, cleanup: () => {} };
  if (typeof AbortSignal.any === 'function') {
    return { signal: AbortSignal.any([signal, timeoutSignal]), cleanup: () => {} };
  }

  const controller = new AbortController();
  const candidates = [signal, timeoutSignal];
  const removers: Array<() => void> = [];
  const cleanup = () => {
    for (const remove of removers.splice(0)) remove();
  };
  const abortFrom = (source: AbortSignal) => {
    cleanup();
    if (!controller.signal.aborted) controller.abort(source.reason);
  };

  for (const candidate of candidates) {
    if (candidate.aborted) {
      abortFrom(candidate);
      return { signal: controller.signal, cleanup };
    }
    const listener = () => abortFrom(candidate);
    candidate.addEventListener('abort', listener, { once: true });
    removers.push(() => candidate.removeEventListener('abort', listener));
  }
  return { signal: controller.signal, cleanup };
}

function isNamedError(error: unknown, name: string): boolean {
  return (
    typeof error === 'object' &&
    error !== null &&
    'name' in error &&
    (error as { name?: unknown }).name === name
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function safeStringify(value: unknown): string {
  try {
    const serialized = JSON.stringify(value);
    return typeof serialized === 'string' ? serialized : String(value);
  } catch {
    return String(value);
  }
}

async function toApiError(
  response: Response,
  timeoutSignal: AbortSignal | undefined,
  signal: AbortSignal | undefined,
): Promise<ApiError> {
  let detail: unknown;
  let message = response.statusText || `HTTP ${response.status}`;
  try {
    const body: unknown = await response.json();
    if (isRecord(body) && 'detail' in body) {
      detail = body.detail;
      if (typeof detail === 'string') message = detail;
      else if (detail !== undefined) message = safeStringify(detail);
    }
  } catch (error) {
    if (timeoutSignal?.aborted || isNamedError(error, 'TimeoutError')) throw new TimeoutError();
    if (signal?.aborted) throw signal.reason ?? error;
    if (isNamedError(error, 'AbortError')) throw error;
    // Non-JSON error body: keep the status text.
  }
  return new ApiError(response.status, message, detail);
}

interface TimeoutSignal {
  signal: AbortSignal | undefined;
  cleanup: () => void;
}

function createTimeoutSignal(timeoutMs: number): TimeoutSignal {
  if (timeoutMs <= 0) return { signal: undefined, cleanup: () => {} };
  if (typeof AbortSignal.timeout === 'function') {
    return { signal: AbortSignal.timeout(timeoutMs), cleanup: () => {} };
  }
  const controller = new AbortController();
  const timer = setTimeout(() => {
    if (!controller.signal.aborted) {
      controller.abort(
        new DOMException('The operation was aborted due to timeout', 'TimeoutError'),
      );
    }
  }, timeoutMs);
  return {
    signal: controller.signal,
    cleanup: () => clearTimeout(timer),
  };
}

function validationIssues(error: z.ZodError): ValidationIssue[] {
  return error.issues.map((issue) => ({
    path: issue.path.join('.'),
    code: issue.code,
    message: issue.message,
  }));
}

interface SentResponse {
  response: Response;
  timeoutSignal: AbortSignal | undefined;
  signal: AbortSignal | undefined;
  cleanup: () => void;
}

export function createHttpClient(options: HttpClientOptions = {}): HttpClient {
  const baseUrl = (options.baseUrl ?? API_BASE).replace(/\/+$/, '');
  const fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);

  async function send(path: string, requestOptions: RequestOptions): Promise<SentResponse> {
    const { token, timeoutMs, headers: initHeaders, signal, ...init } = requestOptions;
    const headers = new Headers(initHeaders);
    if (!headers.has('Accept')) headers.set('Accept', 'application/json');
    if (init.body !== undefined && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }
    if (token && !headers.has('X-Play-Token')) headers.set('X-Play-Token', token);

    const effectiveTimeout = timeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS;
    const timeout = createTimeoutSignal(effectiveTimeout);
    const timeoutSignal = timeout.signal;
    const { signal: combinedSignal, cleanup: cleanupCombined } = combineSignals(
      signal,
      timeoutSignal,
    );
    const cleanup = () => {
      cleanupCombined();
      timeout.cleanup();
    };

    let response: Response;
    try {
      response = await fetchImpl(apiUrl(path, baseUrl), {
        ...init,
        credentials: 'include',
        headers,
        signal: combinedSignal,
      });
    } catch (error) {
      cleanup();
      if (timeoutSignal?.aborted) throw new TimeoutError();
      if (combinedSignal?.aborted) throw combinedSignal.reason ?? error;
      if (isNamedError(error, 'TimeoutError')) throw new TimeoutError();
      if (isNamedError(error, 'AbortError')) throw error;
      if (error instanceof NetworkError) throw error;
      throw new NetworkError(`${baseUrl || 'same-origin backend'} unreachable`);
    }

    if (!response.ok) {
      try {
        throw await toApiError(response, timeoutSignal, combinedSignal);
      } finally {
        cleanup();
      }
    }
    return { response, timeoutSignal, signal: combinedSignal, cleanup };
  }

  return {
    baseUrl,
    async request(path, schema, requestOptions = {}) {
      const sent = await send(path, requestOptions);
      try {
        const { response, timeoutSignal, signal } = sent;
        if (response.status === 204) return undefined as z.infer<typeof schema>;
        let body: unknown;
        try {
          body = await response.json();
        } catch (error) {
          if (timeoutSignal?.aborted || isNamedError(error, 'TimeoutError')) {
            throw new TimeoutError();
          }
          if (signal && signal.aborted) throw signal.reason ?? error;
          if (isNamedError(error, 'AbortError')) throw error;
          throw new ResponseValidationError(path, [
            { path: '', code: 'invalid_json', message: 'Response body is not valid JSON' },
          ]);
        }
        const parsed = schema.safeParse(body);
        if (!parsed.success) {
          throw new ResponseValidationError(path, validationIssues(parsed.error));
        }
        return parsed.data;
      } finally {
        sent.cleanup();
      }
    },
    async text(path, requestOptions = {}) {
      const sent = await send(path, requestOptions);
      try {
        return await sent.response.text();
      } catch (error) {
        if (sent.timeoutSignal?.aborted || isNamedError(error, 'TimeoutError')) {
          throw new TimeoutError();
        }
        const signal = sent.signal;
        if (signal && signal.aborted) {
          throw signal.reason ?? error;
        }
        throw error;
      } finally {
        sent.cleanup();
      }
    },
  };
}
