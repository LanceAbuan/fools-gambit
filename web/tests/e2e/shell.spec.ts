import { expect, test, type Page } from '@playwright/test';

const HEALTHY = {
  ok: true,
  checks: { db: true, disk_free_gb: 42.5, champion: true },
};

const METRICS = {
  elo: 812.4,
  loss: 0.423,
  win_rate: 0.58,
  games_played: 1280,
  available: true,
  source: 'metrics_file',
  champion: 'fool-001',
  trainer_alive: false,
  run_id: 'second-light',
};

async function mockTelemetry(page: Page) {
  await page.route('**/api/health', (route) =>
    route.fulfill({ json: HEALTHY }),
  );
  await page.route('**/api/metrics', (route) =>
    route.fulfill({ json: METRICS }),
  );
}

test.beforeEach(async ({ page }) => {
  // The Vite dev server proxies /ws to a live backend when one is running
  // locally. Keep shell tests hermetic by stubbing the socket so live
  // metrics frames cannot overwrite REST mocks or offline states.
  await page.routeWebSocket(/\/ws$/, (socket) => {
    socket.onMessage(() => undefined);
  });
});

test('shell renders the hero, primary navigation, and backend telemetry', async ({
  page,
}) => {
  await mockTelemetry(page);
  await page.goto('/');

  await expect(page.getByRole('banner')).toBeVisible();
  await expect(page.getByRole('navigation', { name: 'Primary' })).toBeVisible();
  await expect(
    page.getByRole('heading', { level: 1, name: "The Fool's Gambit" }),
  ).toBeVisible();
  await expect(
    page.getByRole('link', { name: /Play the champion/ }),
  ).toBeVisible();
  await expect(page.getByRole('link', { name: /Watch training/ })).toBeVisible();
  await expect(page.getByText('API online')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Retry health' })).toBeVisible();
  await expect(page.getByText('812', { exact: true })).toBeVisible();
  await expect(page.getByText('58.0%', { exact: true })).toBeVisible();
  await expect(page.getByText('second-light', { exact: true })).toBeVisible();
});

test('home shows honest offline and empty states', async ({ page }) => {
  await page.route('**/api/health', (route) => route.abort());
  await page.route('**/api/metrics', (route) => route.abort());
  await page.goto('/');

  await expect(page.getByText('API unreachable')).toBeVisible();
  await expect(
    page.getByRole('heading', { name: 'Metrics unavailable' }),
  ).toBeVisible();
  await expect(page.getByText('No run id reported')).toBeVisible();
  await expect(
    page.getByRole('button', { name: 'Retry connection' }),
  ).toBeVisible();
});

test('activating the brand while the mobile menu is closed keeps focus on it', async ({
  page,
}) => {
  await mockTelemetry(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  const brand = page.getByRole('link', { name: "The Fool's Gambit home" });
  await brand.focus();
  await page.keyboard.press('Enter');
  await expect(brand).toBeFocused();
});

test('primary navigation reaches every route and marks the active link', async ({
  page,
}) => {
  const destinations = [
    { label: 'Play', path: '/play' },
    { label: 'Watch', path: '/watch' },
    { label: 'Training', path: '/training' },
    { label: 'Archive', path: '/archive' },
    { label: 'About', path: '/about' },
    { label: 'Home', path: '/' },
  ];

  await page.goto('/');
  const navigation = page.getByRole('navigation', { name: 'Primary' });

  for (const destination of destinations) {
    const link = navigation.getByRole('link', {
      name: destination.label,
      exact: true,
    });
    await link.click();
    await expect(page).toHaveURL(destination.path);
    await expect(link).toHaveAttribute('aria-current', 'page');
    await expect(page.locator('main h1')).toBeVisible();
    if (destination.label === 'Home') {
      await expect(page).toHaveTitle("The Fool's Gambit");
    } else {
      await expect(page).toHaveTitle(new RegExp(`^${destination.label} `));
      await expect(page.locator('main')).toBeFocused();
    }
  }
});

test('theme toggle cycles preference and applies the resolved theme', async ({
  page,
}) => {
  await page.goto('/');
  const toggle = page.getByRole('button', { name: /^Theme:/ });

  await expect(toggle).toHaveAttribute('data-theme-preference', 'system');
  await toggle.click();
  await expect(toggle).toHaveAttribute('data-theme-preference', 'light');
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  await toggle.click();
  await expect(toggle).toHaveAttribute('data-theme-preference', 'dark');
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
});

test('about documents the stack, limitations, and feature links', async ({
  page,
}) => {
  await page.goto('/about');

  await expect(
    page.getByRole('heading', { level: 1, name: 'A fool, and a gambit.' }),
  ).toBeVisible();
  const stack = page.locator('.about-stack__list');
  for (const name of ['React', 'FastAPI', 'Python', 'Rust', 'PyTorch']) {
    await expect(stack.getByRole('heading', { name, exact: true })).toBeVisible();
  }
  await expect(
    page.getByRole('heading', { name: 'What this build does not pretend to be.' }),
  ).toBeVisible();

  const links = page.locator('.about-links');
  for (const [name, path] of [
    ['Play', '/play'],
    ['Watch', '/watch'],
    ['Training', '/training'],
    ['Archive', '/archive'],
  ] as const) {
    await expect(links.getByRole('link', { name: new RegExp(name) })).toHaveAttribute(
      'href',
      path,
    );
  }
});