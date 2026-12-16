import { describe, expect, it } from 'vitest';
import { journalIdentity } from './journal';

describe('journalIdentity', () => {
  it('dedupes the same server journal line across replay and live', () => {
    expect(journalIdentity({ id: 'log-1', lineId: 'file:42' })).toBe(
      journalIdentity({ id: 'log-2', lineId: 'file:42' }),
    );
  });

  it('keeps distinct same-text lines when no stable id is supplied', () => {
    expect(journalIdentity({ id: 'log-1', lineId: null })).not.toBe(
      journalIdentity({ id: 'log-2', lineId: null }),
    );
    expect(journalIdentity({ id: 'log-1', lineId: 'file:42' })).not.toBe(
      journalIdentity({ id: 'log-2', lineId: 'file:43' }),
    );
  });
});
