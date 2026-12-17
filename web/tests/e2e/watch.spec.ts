import { expect, test, type Page } from '@playwright/test';

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const AFTER_E4 = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1';

async function installFakeSocket(page: Page) {
  await page.addInitScript(`
    (() => {
      const Native = window.WebSocket;
      function FakeWebSocket(url, protocols) {
        if (!String(url).endsWith('/ws')) return new Native(url, protocols);
        const api = {
          url: String(url), readyState: 0, sent: [], onopen: null, onmessage: null, onerror: null, onclose: null,
          send(data) {
            this.sent.push(data);
            const frame = JSON.parse(data);
            if (frame.type !== 'subscribe') return;
            const emit = (topic, type, payload, seq) => this.onmessage?.({
              data: JSON.stringify({ seq, topic, type, payload, ts: new Date().toISOString() })
            });
            if (frame.topic === 'lobby') {
              emit('lobby', 'lobby', { active_games: [{ game_id: 'lobby123', status: 'active', opponent: 'fool', strength: 'curious', orientation: 'white' }] }, 1);
            }
            if (frame.topic === 'train') {
              emit('train', 'metrics', { elo: 1234, loss: 0.25, win_rate: 0.5, games_played: 12, available: true, source: 'metrics_file', trainer_alive: true, gate_in_progress: false }, 2);
              emit('train', 'live', { game: 1, ply: 1, move: 'e2e4', fen: '${AFTER_E4}', run_id: '20260101-000000', ts: Date.now() / 1000 }, 3);
              emit('train', 'live', { game: 2, ply: 4, move: 'g1f3', fen: '${START_FEN}', run_id: '20260101-000000', ts: Date.now() / 1000 }, 4);
              emit('train', 'game_end', { game: 2, result: '1-0', plies: 4, run_id: '20260101-000000', ts: Date.now() / 1000 }, 5);
              emit('train', 'game_end', { game: 9, result: '0-1', plies: 9, run_id: '20251231-235959', ts: Date.now() / 1000 }, 6);
              const line = { level: 'info', message: 'dedupe-marker', line_id: 'journal-1' };
              emit('train', 'log', { ...line, replayed: true }, 7);
              emit('train', 'log', line, 8);
              emit('train', 'log', { level: 'info', message: 'dedupe-marker', line_id: 'journal-2' }, 9);
            }
          },
          close() { this.readyState = 3; },
          addEventListener() {}, removeEventListener() {}, dispatchEvent() { return true; }
        };
        setTimeout(() => { api.readyState = 1; api.onopen?.(new Event('open')); }, 0);
        return api;
      }
      FakeWebSocket.CONNECTING = 0; FakeWebSocket.OPEN = 1; FakeWebSocket.CLOSING = 2; FakeWebSocket.CLOSED = 3;
      window.WebSocket = FakeWebSocket;
    })();
  `);
}

async function mockTrainingApi(page: Page) {
  await page.route('**/api/metrics', (route) => route.fulfill({
    json: {
      elo: 1234, loss: 0.25, win_rate: 0.5, games_played: 12, available: true,
      source: 'metrics_file', regime: 'scratch', champion: 'ckpt-000002-0004',
      checkpoints: { 'ckpt-000001-0002': 1100, 'ckpt-000002-0004': 1234 },
      elo_by_regime: { scratch: { 'ckpt-000001-0002': 1100, 'ckpt-000002-0004': 1234 } },
      arena_games: 3, trainer_alive: true, gate_in_progress: false,
    },
  }));
  await page.route('**/api/checkpoints', (route) => route.fulfill({
    json: {
      checkpoints: [
        {
          model_id: 'legacy:scratch:ckpt-000001-0002',
          tag: 'ckpt-000001-0002',
          name: 'ckpt-000001-0002',
          source: 'legacy',
          elo: 1100,
          regime: 'scratch',
          checkpoint: 'ckpt-000001-0002.pt',
          is_channel_head: false,
        },
        {
          model_id: 'legacy:scratch:ckpt-000002-0004',
          tag: 'ckpt-000002-0004',
          name: 'ckpt-000002-0004',
          source: 'legacy',
          elo: 1234,
          regime: 'scratch',
          checkpoint: 'ckpt-000002-0004.pt',
          is_channel_head: true,
        },
      ],
    },
  }));
  await page.route('**/api/games?**', (route) => {
    const url = new URL(route.request().url());
    if (url.searchParams.get('kind') === 'arena') {
      return route.fulfill({ json: { games: [{ kind: 'arena', ckpt: 'ckpt-000002-0004', opponent: 'ckpt-000001-0002', games: 4, wins: 2, draws: 1, losses: 1, elo: 1234, ts: Date.now() / 1000 }] } });
    }
    return route.fulfill({ json: { games: [] } });
  });
}

test('watch renders run-scoped boards, lobby, finishes, and deduped journal', async ({ page }) => {
  await installFakeSocket(page);
  await page.goto('/watch');
  await expect(page.getByRole('heading', { level: 1, name: 'The practice hall.' })).toBeVisible();
  await expect(page.getByText('Game 1', { exact: true })).toBeVisible();
  await expect(page.getByText('lobby123')).toBeVisible();
  await expect(page.getByText('1-0 · 4 plies')).toBeVisible();
  await expect(page.getByText('Game 9')).toHaveCount(0);
  await expect(page.getByText('dedupe-marker')).toHaveCount(2);
});

test('watch live-board squares stay uniform across empty and occupied ranks', async ({ page }) => {
  await installFakeSocket(page);
  await page.goto('/watch');

  const firstBoard = page.locator('.compact-board').first();
  const squares = firstBoard.locator('.compact-board__square');
  await expect(squares).toHaveCount(64);
  await expect(firstBoard).toBeVisible();

  const boxes = await squares.evaluateAll((nodes) => nodes.map((node) => {
    const rect = node.getBoundingClientRect();
    return { width: rect.width, height: rect.height };
  }));
  const uniform = (values: number[]) => {
    const first = values[0] ?? 0;
    return values.every((value) => Math.abs(value - first) <= 0.02);
  };

  expect(uniform(boxes.map((box) => box.width))).toBe(true);
  expect(uniform(boxes.map((box) => box.height))).toBe(true);
});

test('training renders REST metrics, checkpoints, arena, and journal', async ({ page }) => {
  await installFakeSocket(page);
  await mockTrainingApi(page);
  await page.goto('/training');
  await expect(page.getByRole('heading', { level: 1, name: 'The long climb.' })).toBeVisible();
  await expect(page.getByText('metrics_file')).toBeVisible();
  await expect(page.getByText('1,234').first()).toBeVisible();
  await expect(page.getByTitle('ckpt-000002-0004.pt')).toBeVisible();
  await expect(page.getByText('2W 1D 1L')).toBeVisible();
  await expect(page.getByText('dedupe-marker')).toHaveCount(2);
  await expect(
    page.getByRole('table', { name: 'Checkpoint Elo observations data' }),
  ).toBeAttached();
});

test('archive replays public champion games', async ({ page }) => {
  await page.route('**/api/games?**', (route) => {
    const kind = new URL(route.request().url()).searchParams.get('kind');
    return route.fulfill({
      json: {
        games: kind === 'arena' ? [] : [{
          game_id: 'champ-1', kind: 'champion', model_id: 'candidate', opponent: 'champion',
          winner: 'black', result: '0-1', reason: 'game-over', plies: 1,
        }],
      },
    });
  });
  await page.route('**/api/games/champ-1/replay', (route) => route.fulfill({
    json: {
      game_id: 'champ-1', kind: 'champion', orientation: 'white', opponent: 'champion',
      model_id: 'candidate', winner: 'black', result: '0-1', termination: 'game-over',
      initial_fen: START_FEN,
      moves: [{ ply: 1, san: 'e4', uci: 'e2e4', fen_after: AFTER_E4 }],
    },
  }));

  await page.goto('/archive');
  await page.getByRole('button', { name: 'Replay' }).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await expect(page.getByText('0-1').first()).toBeVisible();
  await expect(page.getByText('0 / 1')).toBeVisible();
  const board = page.locator('.board--readonly');
  await expect(board).toHaveAttribute(
    'aria-label',
    /Chess position, white to move\. Pieces:/,
  );
  await page.getByRole('button', { name: 'Next move' }).click();
  await expect(page.getByText('1 / 1')).toBeVisible();
  await expect(page.locator('.archive-replay__move', { hasText: 'e4' })).toHaveAttribute(
    'aria-current',
    'step',
  );
  await expect(board).toHaveAttribute(
    'aria-label',
    /Chess position, black to move, last move e2e4\. Pieces:/,
  );
  await expect(board.locator('.board-square[data-last-move="true"]')).toHaveCount(2);
  await expect(page.locator('.archive-replay [role="status"]')).toContainText(
    'Ply 1 of 1: e4. black to move.',
  );

  // Keyboard navigation: Home/End/arrows work; Ctrl+ArrowRight is ignored.
  await page.getByRole('button', { name: 'Next move' }).focus();
  await page.keyboard.press('Home');
  await expect(page.getByText('0 / 1')).toBeVisible();
  await page.keyboard.press('Control+ArrowRight');
  await expect(page.getByText('0 / 1')).toBeVisible();
  await page.keyboard.press('End');
  await expect(page.getByText('1 / 1')).toBeVisible();
  await page.keyboard.press('ArrowLeft');
  await expect(page.getByText('0 / 1')).toBeVisible();
});

test('archive lists real rows and retries PGN with a capability', async ({ page }) => {
  await page.route('**/api/games?**', (route) => {
    const kind = new URL(route.request().url()).searchParams.get('kind');
    return route.fulfill({
      json: {
        games: kind === 'arena' ? [] : [{
          id: 'gameabc', game_id: 'gameabc', kind: 'play', opponent: 'fool',
          winner: 'white', reason: 'checkmate', plies: 42, created_at: '2026-01-02T03:04:05Z',
        }],
      },
    });
  });
  await page.route('**/api/games/gameabc/pgn', (route) => {
    if (route.request().headers()['x-play-token'] === 'secret-token') {
      return route.fulfill({ contentType: 'text/plain', body: '[Event "Test"]\n\n1. e4 e5 *\n' });
    }
    return route.fulfill({ status: 403, json: { detail: 'capability required' } });
  });
  await page.goto('/archive');
  await expect(page.getByRole('heading', { level: 1, name: 'The record room.' })).toBeVisible();
  await expect(page.getByText('gameabc').first()).toBeVisible();
  await expect(page.getByText('White won').first()).toBeVisible();
  await page.getByRole('button', { name: 'Export PGN' }).first().click();
  await expect(page.getByText(/This PGN is private/)).toBeVisible();
  await page.getByLabel('Play capability').fill('secret-token');
  await page.getByRole('button', { name: 'Retry with capability' }).click();
  await expect(page.getByText('[Event "Test"]')).toBeVisible();
});
