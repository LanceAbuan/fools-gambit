export function resolveApiBase(): string {
  const fromEnv = (import.meta.env.VITE_API_URL as string | undefined)?.trim();
  if (fromEnv) return fromEnv.replace(/\/+$/, '');
  if (typeof window !== 'undefined' && window.location.port === '5173') {
    return 'http://127.0.0.1:8000';
  }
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