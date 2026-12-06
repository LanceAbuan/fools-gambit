# Frontend mock designs

Five standalone HTML directions for the Fool's Gambit rebuild.

Open `index.html` directly in a browser. No install, server, or build step is
required.

## Concepts

1. **Obsidian** — dark AI lab, electric lime, bento telemetry.
2. **Ivory** — editorial chess club, warm paper, oxblood, serif drama.
3. **Brutalist** — raw machine console, hard grid, monospace, safety orange.
4. **Aurora** — playful premium consumer UI, violet glow, friendly data.
5. **Swiss** — precise typographic minimalism, cobalt, strict grid.

## Navigation

- The gallery links to all five concepts.
- Press `1`–`5` on the gallery to open a concept.
- Every concept includes a bottom switcher:
  - **Gallery** returns to `index.html` (`Alt+G`).
  - **Previous/next** arrows move between concepts (`Alt+Left` / `Alt+Right`).
  - The dropdown jumps directly to any concept.
- Each concept also has its own section navigation and a link back to the
  gallery.

## Structure

```text
mockups/
  index.html          Gallery
  gallery.css
  gallery.js
  assets/
    switcher.js       Shared Shadow-DOM design switcher
  01-obsidian/
  02-ivory/
  03-brutalist/
  04-aurora/
  05-swiss/
```

Each concept is plain HTML, CSS, and JavaScript. The mock data is illustrative;
these files do not call the FastAPI backend.

## Review criteria

- Distinct art direction, not five palette swaps.
- Play, Watch, Training, Archive, and About are all represented.
- Responsive composition from 320 px through desktop.
- Keyboard focus, reduced motion, and readable contrast.
- No horizontal overflow or console errors.
- Motion and interaction polish appropriate to the concept.

## Status

Design exploration only. These are not production source and are not imported
by the application. The selected direction will inform the `web-next/`
implementation plan.