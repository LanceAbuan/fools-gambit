import { execSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';

const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
let commit = process.env.GITHUB_SHA || 'unknown';
try {
  commit = execSync('git rev-parse HEAD', { encoding: 'utf8' }).trim();
} catch {
  // Source archive without .git: keep GITHUB_SHA or "unknown".
}
const manifest = {
  client: 'svelte',
  version: pkg.version,
  commit,
  built_at: new Date().toISOString(),
};
writeFileSync(new URL('../dist/build-manifest.json', import.meta.url), `${JSON.stringify(manifest, null, 2)}\n`);
console.log(`wrote Svelte build manifest for ${commit}`);
