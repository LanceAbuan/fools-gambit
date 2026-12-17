import { describe, expect, it } from 'vitest';
import { persistTheme, readStoredTheme } from './theme';

describe('theme storage access', () => {
  it('falls back safely when accessing localStorage throws SecurityError', () => {
    const target = globalThis as unknown as Record<string, unknown>;
    const descriptor = Object.getOwnPropertyDescriptor(target, 'localStorage');
    try {
      Object.defineProperty(target, 'localStorage', {
        configurable: true,
        get() {
          throw new DOMException('blocked', 'SecurityError');
        },
      });
      expect(readStoredTheme()).toBe('system');
      expect(() => persistTheme('dark')).not.toThrow();
    } finally {
      if (descriptor) Object.defineProperty(target, 'localStorage', descriptor);
      else Reflect.deleteProperty(target, 'localStorage');
    }
  });
});
