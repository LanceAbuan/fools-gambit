/* Mock-design switcher. Include with:
   <script src="../assets/switcher.js" defer></script>
   and set <body data-design="1" data-title="Obsidian">. */
(() => {
  const designs = [
    { id: 1, slug: "01-obsidian", name: "Obsidian" },
    { id: 2, slug: "02-ivory", name: "Ivory" },
    { id: 3, slug: "03-brutalist", name: "Brutalist" },
    { id: 4, slug: "04-aurora", name: "Aurora" },
    { id: 5, slug: "05-swiss", name: "Swiss" },
  ];

  const current = Number(document.body.dataset.design || 0);
  if (!current || current < 1 || current > designs.length) return;

  const here = designs[current - 1];
  const prev = designs[(current - 2 + designs.length) % designs.length];
  const next = designs[current % designs.length];
  const root = document.createElement("div");
  root.setAttribute("aria-label", "Mock design switcher");
  const shadow = root.attachShadow({ mode: "open" });

  const style = document.createElement("style");
  style.textContent = `
    :host { all: initial; }
    * { box-sizing: border-box; }
    .bar {
      position: fixed;
      z-index: 2147483647;
      left: 50%;
      bottom: 18px;
      transform: translateX(-50%);
      display: flex;
      align-items: center;
      gap: 8px;
      max-width: calc(100vw - 24px);
      padding: 8px;
      border: 1px solid rgba(255,255,255,.16);
      border-radius: 999px;
      background: rgba(15,17,22,.92);
      color: #f7f7f8;
      box-shadow: 0 16px 50px rgba(0,0,0,.32);
      backdrop-filter: blur(16px);
      font: 12px/1.2 ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    a, button, select {
      appearance: none;
      border: 0;
      border-radius: 999px;
      min-height: 36px;
      padding: 0 13px;
      background: transparent;
      color: inherit;
      font: inherit;
      text-decoration: none;
      cursor: pointer;
      white-space: nowrap;
    }
    a:hover, button:hover { background: rgba(255,255,255,.1); }
    a:focus-visible, button:focus-visible, select:focus-visible {
      outline: 2px solid #9df5d2;
      outline-offset: 2px;
    }
    .gallery { background: #f4f1ea; color: #15171b; font-weight: 700; }
    .count { padding: 0 8px; color: #b8bdc9; font-variant-numeric: tabular-nums; }
    .name { font-weight: 700; padding-right: 4px; }
    select { background: #242832; padding-right: 30px; }
    .arrow { width: 36px; padding: 0; font-size: 18px; }
    @media (max-width: 620px) {
      .bar { bottom: 10px; gap: 3px; padding: 6px; }
      .name, .count { display: none; }
      a, button, select { min-height: 34px; padding: 0 10px; }
      .arrow { width: 34px; }
    }
  `;

  const bar = document.createElement("div");
  bar.className = "bar";
  bar.innerHTML = `
    <a class="gallery" href="../index.html" title="All mock designs (Alt+G)">Gallery</a>
    <span class="count">${String(current).padStart(2, "0")} / 05</span>
    <span class="name">${here.name}</span>
    <select aria-label="Jump to mock design">
      ${designs
        .map(
          (d) =>
            `<option value="../${d.slug}/index.html"${d.id === current ? " selected" : ""}>${String(
              d.id,
            ).padStart(2, "0")} · ${d.name}</option>`,
        )
        .join("")}
    </select>
    <a class="arrow" href="../${prev.slug}/index.html" aria-label="Previous design" title="Previous (Alt+Left)">‹</a>
    <a class="arrow" href="../${next.slug}/index.html" aria-label="Next design" title="Next (Alt+Right)">›</a>
  `;

  shadow.append(style, bar);
  document.body.append(root);
  document.body.style.paddingBottom = "86px";

  const select = shadow.querySelector("select");
  select.addEventListener("change", () => {
    window.location.href = select.value;
  });

  document.addEventListener("keydown", (event) => {
    if (!event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === "ArrowLeft") window.location.href = `../${prev.slug}/index.html`;
    if (event.key === "ArrowRight") window.location.href = `../${next.slug}/index.html`;
    if (event.key.toLowerCase() === "g") window.location.href = "../index.html";
  });
})();