import { expect, test } from '@playwright/test';

/**
 * Placeholder smoke spec. Intentionally not run by the foundation task.
 * Feature agents should replace this with real end-to-end coverage once the
 * Play/Watch surfaces exist.
 */
test('app shell loads and shows the product name', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
  await expect(page.getByText("The Fool's Gambit").first()).toBeVisible();
});