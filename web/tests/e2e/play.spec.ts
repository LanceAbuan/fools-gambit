import { expect, test, type Page } from '@playwright/test';

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const AFTER_E4 = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1';
const AFTER_E4_E5 = 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2';

function gameState(overrides: Record<string, unknown> = {}) {
  return {
    game_id: 'g1',
    fen: START_FEN,
    moves: [],
    status: 'active',
    winner: null,
    in_check: false,
    last_move: null,
    reason: null,
    ...overrides,
  };
}

async function mockHealth(page: Page, champion = true) {
  await page.route('**/api/health', (route) =>
    route.fulfill({
      json: { ok: true, checks: { db: true, disk_free_gb: 12, champion } },
    }),
  );
}

async function mockSocket(page: Page) {
  await page.routeWebSocket(/\/ws$/, (socket) => {
    socket.onMessage(() => undefined);
  });
}

async function mockNewGame(page: Page, state = gameState()) {
  await page.route('**/api/play/new', (route) => {
    const body = route.request().postDataJSON() as { color: string };
    return route.fulfill({
      json: {
        game_id: 'g1',
        fen: state.fen,
        orientation: body.color === 'black' ? 'black' : 'white',
        play_token: 'test-token',
      },
    });
  });
  await page.route('**/api/play/g1', (route) => route.fulfill({ json: state }));
}

async function startGame(page: Page) {
  await page.goto('/play');
  await page.getByRole('button', { name: 'Start game' }).click();
  await expect(page.getByRole('group', { name: 'Chess board' })).toBeVisible();
}

test('live game: move, undo, flip, and export PGN', async ({ page }) => {
  await mockHealth(page);
  await mockSocket(page);
  await mockNewGame(page);
  let moveBody: Record<string, unknown> | null = null;
  let moveToken: string | undefined;
  await page.route('**/api/play/g1/move', (route) => {
    moveBody = route.request().postDataJSON() as Record<string, unknown>;
    moveToken = route.request().headers()['x-play-token'];
    return route.fulfill({
      json: gameState({ fen: AFTER_E4_E5, moves: ['e4', 'e5'], last_move: 'e7e5' }),
    });
  });
  await page.route('**/api/play/g1/undo', (route) => route.fulfill({ json: gameState() }));
  await page.route('**/api/games/g1/pgn', (route) =>
    route.fulfill({ body: '[Event "The Fool\'s Gambit"]\n\n1. e4 e5 *\n' }),
  );

  await startGame(page);
  await expect(page.getByText('Your turn')).toBeVisible();
  await page.getByRole('button', { name: /^e2, white pawn/ }).click();
  await page.getByRole('button', { name: /^e4, empty/ }).click();
  await expect(page.getByRole('cell', { name: 'e4', exact: true })).toBeVisible();
  await expect(page.getByRole('cell', { name: 'e5', exact: true })).toBeVisible();
  expect(moveBody).toMatchObject({ from: 'e2', to: 'e4' });
  expect(moveToken).toBe('test-token');

  await page.getByRole('button', { name: 'Undo' }).click();
  await expect(page.getByText('No moves yet.')).toBeVisible();

  await page.getByRole('button', { name: 'Flip board' }).click();
  await expect(page.locator('.board-square').first()).toHaveAccessibleName(/^h1,/);

  await page.getByRole('button', { name: 'Export PGN' }).click();
  await expect(page.getByRole('textbox', { name: 'PGN notation' })).toHaveValue(/\[Event/);
  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download .pgn' }).click();
  expect((await download).suggestedFilename()).toBe('fools-gambit-g1.pgn');
});

test('board keeps all eight ranks uniform when ranks are empty', async ({ page }) => {
  await mockHealth(page);
  await mockSocket(page);
  await mockNewGame(page);
  await startGame(page);

  const boxes = await page.locator('.board-square').evaluateAll((nodes) =>
    nodes.map((node) => {
      const rect = node.getBoundingClientRect();
      return { width: rect.width, height: rect.height, top: rect.top };
    }),
  );
  expect(boxes).toHaveLength(64);
  const heights = boxes.map((box) => box.height);
  const widths = boxes.map((box) => box.width);
  expect(Math.max(...heights) - Math.min(...heights)).toBeLessThan(1);
  expect(Math.max(...widths) - Math.min(...widths)).toBeLessThan(1);

  // The starting position has empty ranks 3-6: every one of the eight rows
  // must still occupy the same square height instead of collapsing.
  const rowTops = [...new Set(boxes.map((box) => Math.round(box.top)))];
  expect(rowTops).toHaveLength(8);
  for (const top of rowTops) {
    const rowHeights = boxes.filter((box) => Math.round(box.top) === top).map((box) => box.height);
    expect(rowHeights).toHaveLength(8);
    expect(Math.max(...rowHeights) - Math.min(...rowHeights)).toBeLessThan(1);
  }
});

test('black ownership uses the server orientation and opening reply', async ({ page }) => {
  await mockHealth(page);
  await mockSocket(page);
  await mockNewGame(
    page,
    gameState({ fen: AFTER_E4, moves: ['e4'], last_move: 'e2e4' }),
  );
  await page.goto('/play');
  await page.getByRole('button', { name: 'Black', exact: true }).click();
  await page.getByRole('button', { name: 'Start game' }).click();
  await expect(page.locator('.board-square').first()).toHaveAccessibleName(/^h1,/);
  await expect(page.getByText('You play')).toBeVisible();
  await expect(page.locator('.play-status__meta').getByText('Black', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: /^e7, black pawn/ })).toBeVisible();
});

test('failed state fetch preserves the created game and offers explicit reload', async ({ page }) => {
  await mockHealth(page);
  await mockSocket(page);
  let newCalls = 0;
  let stateCalls = 0;
  const tokens: Array<string | undefined> = [];
  await page.route('**/api/play/new', (route) => {
    newCalls += 1;
    return route.fulfill({
      json: {
        game_id: 'g1',
        fen: START_FEN,
        orientation: 'white',
        play_token: 'test-token',
      },
    });
  });
  await page.route('**/api/play/g1', (route) => {
    stateCalls += 1;
    tokens.push(route.request().headers()['x-play-token']);
    if (stateCalls <= 2) {
      return route.fulfill({ status: 503, json: { detail: 'state temporarily unavailable' } });
    }
    return route.fulfill({ json: gameState() });
  });

  await page.goto('/play');
  await page.getByRole('button', { name: 'Start game' }).click();
  const retryButton = page.getByRole('button', { name: 'Retry loading game' });
  await expect(retryButton).toBeVisible();
  await retryButton.click();
  await expect(page.getByRole('group', { name: 'Chess board' })).toBeVisible();
  expect(newCalls).toBe(1);
  expect(stateCalls).toBeGreaterThanOrEqual(3);
  expect(tokens.every((token) => token === 'test-token')).toBe(true);
});

test('dismissed error stays dismissed after navigating away and back', async ({ page }) => {
  await mockHealth(page);
  await mockSocket(page);
  await page.route('**/api/play/new', (route) =>
    route.fulfill({ status: 503, json: { detail: 'stockfish binary not found' } }),
  );
  await page.goto('/play');
  await page.getByRole('button', { name: 'Stockfish' }).click();
  await page.getByRole('button', { name: 'Start game' }).click();
  await expect(page.getByText(/stockfish binary not found/i)).toBeVisible();
  await page.getByRole('button', { name: 'Dismiss error' }).click();
  await expect(page.getByText(/stockfish binary not found/i)).toHaveCount(0);
  await page.getByRole('navigation', { name: 'Primary' }).getByRole('link', { name: 'Home', exact: true }).click();
  await page.getByRole('navigation', { name: 'Primary' }).getByRole('link', { name: 'Play', exact: true }).click();
  await expect(page.getByText(/stockfish binary not found/i)).toHaveCount(0);
});

test('unavailable opponents are disabled from health and API errors', async ({ page }) => {
  await mockHealth(page, false);
  await mockSocket(page);
  await page.goto('/play');
  await expect(page.getByRole('button', { name: 'Neural net' })).toBeDisabled();
  await page.unroute('**/api/health');
  await mockHealth(page, true);
  await page.getByRole('button', { name: 'Retry health' }).click();
  await expect(page.getByRole('button', { name: 'Neural net' })).toBeEnabled();
  await page.route('**/api/play/new', (route) =>
    route.fulfill({ status: 503, json: { detail: 'stockfish binary not found' } }),
  );
  await page.getByRole('button', { name: 'Stockfish' }).click();
  await page.getByRole('button', { name: 'Start game' }).click();
  await expect(page.getByRole('button', { name: 'Stockfish' })).toBeDisabled();
  await expect(page.getByText(/stockfish binary not found/i)).toBeVisible();
});

test('offline backend offers a clearly labelled local demo', async ({ page }) => {
  await page.route('**/api/health', (route) => route.abort());
  await page.goto('/play');
  await expect(page.getByText('The backend is unreachable')).toBeVisible();
  await page.getByRole('button', { name: 'Black', exact: true }).click();
  await page.getByRole('button', { name: 'Start local demo' }).first().click();
  await expect(page.getByText('Not live.')).toBeVisible();
  await expect(page.getByText('The Fool (local)')).toBeVisible();
  await expect(page.locator('.board-square').first()).toHaveAccessibleName(/^h1,/);
  await page.getByRole('button', { name: /^e7, black pawn/ }).click();
  await page.getByRole('button', { name: /^e5, empty/ }).click();
  // Wait for the local Fool's reply (3 plies), not the transient 2-ply state.
  await expect(page.getByText('3 ply')).toBeVisible();
});

test('promotion requires an explicit piece choice', async ({ page }) => {
  const promotionFen = '4k3/P6r/8/8/8/8/8/4K2R w K - 0 1';
  await mockHealth(page);
  await mockSocket(page);
  await mockNewGame(page, gameState({ fen: promotionFen }));
  let promotion: string | undefined;
  await page.route('**/api/play/g1/move', (route) => {
    promotion = (route.request().postDataJSON() as { promotion?: string }).promotion;
    return route.fulfill({ json: gameState({ fen: promotionFen, moves: ['a8=Q'] }) });
  });
  await startGame(page);
  await page.getByRole('button', { name: /^a7, white pawn/ }).click();
  await page.getByRole('button', { name: /^a8, empty/ }).click();
  const dialog = page.getByRole('dialog', { name: 'Choose a promotion' });
  await expect(dialog).toBeVisible();
  await dialog.getByRole('button', { name: 'Promote to Queen' }).click();
  await expect.poll(() => promotion).toBe('q');
});