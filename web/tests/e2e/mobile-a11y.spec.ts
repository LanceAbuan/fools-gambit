import { expect, test, type Page } from '@playwright/test';

const HEALTHY = {
  ok: true,
  checks: { db: true, disk_free_gb: 42.5, champion: true, stockfish: true },
};

async function mockBackend(page: Page) {
  await page.route('**/api/health', (route) => route.fulfill({ json: HEALTHY }));
  await page.route('**/api/metrics', (route) =>
    route.fulfill({
      json: {
        elo: 812.4,
        loss: 0.423,
        win_rate: 0.58,
        games_played: 1280,
        available: true,
        source: 'metrics_file',
        champion: 'fool-001',
        trainer_alive: false,
        run_id: 'second-light',
      },
    }),
  );
  await page.routeWebSocket(/\/ws$/, (socket) => {
    socket.onMessage(() => undefined);
  });
}

test('mobile layout keeps navigation usable and avoids horizontal overflow', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await mockBackend(page);
  await page.goto('/');

  await expect(page).toHaveTitle("The Fool's Gambit");
  const menuToggle = page.getByRole('button', { name: 'Menu' });
  await expect(menuToggle).toBeVisible();
  await menuToggle.click();

  const nav = page.getByRole('navigation', { name: 'Primary' });
  await expect(nav).toBeVisible();
  await nav.getByRole('link', { name: 'Play', exact: true }).click();
  await expect(page).toHaveURL('/play');
  await expect(page.getByRole('heading', { level: 1, name: 'Take a seat.' })).toBeVisible();
  await expect(page).toHaveTitle(/^Play /);
  await expect(page.locator('main')).toBeFocused();

  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - window.innerWidth,
  );
  expect(overflow).toBeLessThanOrEqual(1);
});

test('mobile menu closes on Escape and same-route links with focus preserved', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await mockBackend(page);
  await page.goto('/');
  const toggle = page.locator('.app-nav-toggle');
  const nav = page.getByRole('navigation', { name: 'Primary' });
  const home = nav.getByRole('link', { name: 'Home', exact: true });

  await toggle.click();
  await expect(toggle).toHaveAttribute('aria-expanded', 'true');
  await expect(nav).toBeVisible();
  await home.focus();
  await page.keyboard.press('Escape');
  await expect(toggle).toHaveAttribute('aria-expanded', 'false');
  await expect(nav).toBeHidden();
  await expect(toggle).toBeFocused();

  await toggle.click();
  await expect(nav).toBeVisible();
  await home.click();
  await expect(page).toHaveURL('/');
  await expect(toggle).toHaveAttribute('aria-expanded', 'false');
  await expect(nav).toBeHidden();
  await expect(toggle).toBeFocused();
});

test('keyboard users can focus the skip link and active navigation is announced', async ({
  page,
}) => {
  await mockBackend(page);
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
  await page.evaluate(() => {
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
  });

  await page.keyboard.press('Tab');
  await expect(page.getByRole('link', { name: 'Skip to content' })).toBeFocused();
  const active = page
    .getByRole('navigation', { name: 'Primary' })
    .getByRole('link', { name: 'Home', exact: true });
  await expect(active).toHaveAttribute('aria-current', 'page');
});
