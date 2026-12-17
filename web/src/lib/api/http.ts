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

function combineSignals(
  signal: AbortSignal | null | undefined,
  timeoutSignal: AbortSignal | undefined,
): AbortSignal | undefined {
  if (!signal) return timeoutSignal;
  if (!timeoutSignal) return signal;
  if (typeof AbortSignal.any === 'function') {
    return AbortSignal.any([signal, timeoutSignal]);
  }
  const controller = new AbortController();
  const abort = () => controller.abort();
  for (const candidate of [signal, timeoutSignal]) {
    if (candidate.aborted) {
      controller.abort();
      break;
    }
    candidate.addEventListener('abort', abort, { once: true });
  }
  return controller.signal;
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

async function toApiError(response: Response): Promise<ApiError> {
  let detail: unknown;
  let message = response.statusText || `HTTP ${response.status}`;
  try {
    const body: unknown = await response.json();
    if (isRecord(body) && 'detail' in body) {
      detail = body.detail;
      if (typeof detail === 'string') message = detail;
      else if (detail !== undefined) message = safeStringify(detail);
    }
  } catch {
    // Non-JSON error body: keep the status text.
  }
  return new ApiError(response.status, message, detail);
}

function validationIssues(error: z.ZodError): ValidationIssue[] {
  return error.issues.map((issue) => ({
    path: issue.path.join('.'),
    code: issue.code,
    message: issue.message,
  }));
}

export function createHttpClient(options: HttpClientOptions = {}): HttpClient {
  const baseUrl = (options.baseUrl ?? API_BASE).replace(/\/+$/, '');
  const fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);

  async function send(path: string, requestOptions: RequestOptions): Promise<Response> {
    const { token, timeoutMs, headers: initHeaders, signal, ...init } = requestOptions;
    const headers = new Headers(initHeaders);
    if (!headers.has('Accept')) headers.set('Accept', 'application/json');
    if (init.body !== undefined && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }
    if (token && !headers.has('X-Play-Token')) headers.set('X-Play-Token', token);

    const effectiveTimeout = timeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS;
    const timeoutSignal =
      effectiveTimeout > 0 && typeof AbortSignal.timeout === 'function'
        ? AbortSignal.timeout(effectiveTimeout)
        : undefined;
    const combinedSignal = combineSignals(signal, timeoutSignal);

    let response: Response;
    try {
      response = await fetchImpl(apiUrl(path, baseUrl), {
        ...init,
        credentials: 'include',
        headers,
        signal: combinedSignal,
      });
    } catch (error) {
      if (timeoutSignal?.aborted) throw new TimeoutError();
      if (error instanceof Error && error.name === 'AbortError') throw error;
      if (error instanceof Error && error.name === 'TimeoutError') {
        throw new TimeoutError();
      }
      if (error instanceof NetworkError) throw error;
      throw new NetworkError(`${baseUrl || 'same-origin backend'} unreachable`);
    }

    if (!response.ok) throw await toApiError(response);
    return response;
  }

  return {
    baseUrl,
    async request(path, schema, requestOptions = {}) {
      const response = await send(path, requestOptions);
      if (response.status === 204) return undefined as z.infer<typeof schema>;
      let body: unknown;
      try {
        body = await response.json();
      } catch {
        throw new ResponseValidationError(path, [
          { path: '', code: 'invalid_json', message: 'Response body is not valid JSON' },
        ]);
      }
      const parsed = schema.safeParse(body);
      if (!parsed.success) {
        throw new ResponseValidationError(path, validationIssues(parsed.error));
      }
      return parsed.data;
    },
    async text(path, requestOptions = {}) {
      const response = await send(path, requestOptions);
      return response.text();
    },
  };
}