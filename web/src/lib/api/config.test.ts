import { describe, expect, it } from 'vitest';
import { apiUrl, resolveApiBase, wsUrlFromBase } from './config';

describe('API base resolution', () => {
  it('defaults to same-origin so the Vite dev proxy is used', () => {
    expect(resolveApiBase(undefined)).toBe('');
    expect(resolveApiBase('   ')).toBe('');
    expect(apiUrl('/health')).toBe('/api/health');
  });

  it('honors an explicit VITE_API_URL override without trailing slashes', () => {
    expect(resolveApiBase('http://api.test///')).toBe('http://api.test');
    expect(apiUrl('health', resolveApiBase('http://api.test/'))).toBe(
      'http://api.test/api/health',
    );
    expect(wsUrlFromBase('https://api.test/')).toBe('wss://api.test/ws');
  });
});
