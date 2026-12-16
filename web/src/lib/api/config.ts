/**
 * Resolve the REST/WS base URL. Empty string means same-origin: in dev Vite
 * proxies `/api` and `/ws` to 127.0.0.1:8000, in production FastAPI serves the
 * built client from the same origin. Only an explicit VITE_API_URL overrides.
 */
export function resolveApiBase(
  fromEnv: string | undefined = import.meta.env.VITE_API_URL as string | undefined,
): string {
  const trimmed = fromEnv?.trim();
  if (trimmed) return trimmed.replace(/\/+$/, '');
  return '';
}

/** Resolved once at module load. Empty string means same-origin. */
export const API_BASE = resolveApiBase();

export function apiUrl(path: string, base: string = API_BASE): string {
  const suffix = path.startsWith('/') ? path : `/${path}`;
  return `${base}/api${suffix}`;
}

export function wsUrlFromBase(base: string = API_BASE): string {
  if (base === '') {
    if (typeof window === 'undefined') return '/ws';
    const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
    return `${protocol}://${window.location.host}/ws`;
  }
  return `${base.replace(/^http/, 'ws').replace(/\/+$/, '')}/ws`;
}