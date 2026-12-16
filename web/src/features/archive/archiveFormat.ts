import type { NormalizedArchiveEntry } from '../../lib/api';
import { formatDateTime } from '../watch/time';

function raw(entry: NormalizedArchiveEntry, key: string): unknown {
  return (entry as unknown as Record<string, unknown>)[key];
}

function stringField(entry: NormalizedArchiveEntry, ...keys: string[]): string | null {
  for (const key of keys) {
    const value = raw(entry, key);
    if (typeof value === 'string' && value.trim()) return value;
  }
  return null;
}

function numberField(entry: NormalizedArchiveEntry, ...keys: string[]): number | null {
  for (const key of keys) {
    const value = raw(entry, key);
    if (typeof value === 'number' && Number.isFinite(value)) return value;
  }
  return null;
}

export function archiveKind(entry: NormalizedArchiveEntry): string {
  return stringField(entry, 'kind') ?? 'play';
}

export function archiveDate(entry: NormalizedArchiveEntry): string {
  const keys = ['ended_at', 'updated_at', 'started_at', 'created_at', 'ts'];
  for (const key of keys) {
    const value = raw(entry, key);
    if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
      return formatDateTime(value);
    }
    if (typeof value === 'string' && value.trim() && !Number.isNaN(Date.parse(value))) {
      return formatDateTime(value);
    }
  }
  return '—';
}

export function archiveResult(entry: NormalizedArchiveEntry): string {
  if (archiveKind(entry) === 'arena') {
    const wins = numberField(entry, 'wins');
    const draws = numberField(entry, 'draws');
    const games = numberField(entry, 'games');
    const losses =
      numberField(entry, 'losses') ??
      (wins !== null && draws !== null && games !== null
        ? Math.max(0, games - wins - draws)
        : null);
    if (wins === null || draws === null || losses === null) return '—';
    return `${wins}W · ${draws}D · ${losses}L`;
  }
  const result = stringField(entry, 'result');
  if (result) return result;
  const winner = stringField(entry, 'winner');
  if (winner === 'white') return 'White won';
  if (winner === 'black') return 'Black won';
  if (winner === 'draw') return 'Draw';
  return stringField(entry, 'status') ?? '—';
}

export function archiveTermination(entry: NormalizedArchiveEntry): string {
  if (archiveKind(entry) === 'arena') return '—';
  return stringField(entry, 'termination', 'reason') ?? '—';
}

export function archivePlayers(entry: NormalizedArchiveEntry): string {
  if (archiveKind(entry) === 'arena') {
    const ckpt = stringField(entry, 'ckpt', 'checkpoint') ?? 'unknown';
    const opponent = stringField(entry, 'opponent') ?? 'unknown';
    return `${ckpt} vs ${opponent}`;
  }
  if (archiveKind(entry) === 'champion') {
    const candidate = stringField(entry, 'model_id') ?? 'candidate';
    const champion = stringField(entry, 'opponent') ?? 'champion';
    return `${candidate} vs ${champion}`;
  }
  const white = stringField(entry, 'white_name');
  const black = stringField(entry, 'black_name');
  if (white || black) return `${white ?? '?'} vs ${black ?? '?'}`;
  const opponent = stringField(entry, 'opponent');
  return opponent ? `vs ${opponent}` : 'Players not recorded';
}

export function archivePlies(entry: NormalizedArchiveEntry): number | null {
  return numberField(entry, 'ply_count', 'plies');
}

export function canRequestPgn(entry: NormalizedArchiveEntry): boolean {
  return archiveKind(entry) === 'play' && entry.game_id.length > 0;
}

export function canReplay(entry: NormalizedArchiveEntry): boolean {
  const kind = archiveKind(entry);
  return (kind === 'selfplay' || kind === 'champion') && entry.game_id.length > 0;
}

export { raw as archiveRaw, stringField as archiveString, numberField as archiveNumber };