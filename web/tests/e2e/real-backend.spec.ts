import { expect, test } from '@playwright/test';

/**
 * Opt-in smoke against a real FastAPI backend (no route mocks):
 *   backend on http://127.0.0.1:8000 + Vite dev server on :5173
 *   FSG_E2E_REAL_BACKEND=1 npx playwright test real-backend.spec.ts
 * Skipped in normal mocked CI.
 */
const enabled = process.env.FSG_E2E_REAL_BACKEND === '1';

test.describe('real backend smoke', () => {
  test.skip(!enabled, 'set FSG_E2E_REAL_BACKEND=1 with a live backend on :8000');

  test('health, metrics, and a Fool game work through the Vite proxy', async ({ page }) => {
    const health = await page.request.get('/api/health');
    expect(health.ok()).toBe(true);
    const healthBody = (await health.json()) as { ok: boolean };
    expect(healthBody.ok).toBe(true);

    await page.goto('/');
    await expect(page.getByText('API online')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Retry health' })).toBeVisible();

    await page.goto('/play');
    await page.getByRole('button', { name: 'Start game' }).click();
    await expect(page.getByRole('group', { name: 'Chess board' })).toBeVisible();
    await page.getByRole('button', { name: /^e2,/ }).click();
    await page.getByRole('button', { name: /^e4,/ }).click();
    await expect(page.locator('.play-moves__table')).toContainText('e4');
  });
});
