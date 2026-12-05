# Legacy React client

This directory is retained for reference while the Svelte client in `web/` is
the canonical production frontend.

- It is **not** built or served by the production deployment path.
- Do not add new features here.
- Port any required behavior to `web/` before removing this directory.
- The server intentionally refuses to mount a bundle whose `index.html` lacks
  the Svelte `id="app"` marker.
