/** Epoch seconds (server) or milliseconds (client) → milliseconds. */
export function toEpochMs(value: number | string | null | undefined): number | null {
  if (typeof value === 'string') {
    const parsed = Date.parse(value);
    return Number.isNaN(parsed) ? null : parsed;
  }
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) return null;
  return value < 1_000_000_000_000 ? value * 1000 : value;
}

export function formatClock(value: number | string | null | undefined): string {
  const ms = toEpochMs(value);
  if (ms === null) return '--:--:--';
  return new Date(ms).toLocaleTimeString('en-GB', { hour12: false });
}

export function formatDateTime(value: number | string | null | undefined): string {
  const ms = toEpochMs(value);
  if (ms === null) return '—';
  return new Date(ms).toLocaleString('en-GB', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  });
}

export function formatAge(ms: number | null, now = Date.now()): string {
  if (ms === null) return 'never';
  const seconds = Math.max(0, Math.round((now - ms) / 1000));
  if (seconds < 5) return 'just now';
  if (seconds < 60) return `${seconds}s ago`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 48) return `${hours}h ago`;
  return `${Math.floor(hours / 24)}d ago`;
}

export function shortCheckpoint(tag: string | null | undefined): string {
  if (!tag) return '—';
  const clean = tag.replace(/\.pt$/i, '');
  const match = /^ckpt-0*(\d+)-0*(\d+)$/.exec(clean);
  return match ? `${match[1]}·${match[2]}` : clean;
}

export function checkpointOrdinal(tag: string): number {
  const match = /(\d+)/.exec(tag);
  return match ? Number(match[1]) : 0;
}