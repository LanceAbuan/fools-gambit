(() => {
  "use strict";
  const $ = (selector, context = document) => context.querySelector(selector);
  const $$ = (selector, context = document) => [...context.querySelectorAll(selector)];
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const toast = $("#toast");
  let toastTimer;
  function showToast(message) {
    $("#toast-message").textContent = message;
    toast.classList.add("is-visible");
    toast.setAttribute("aria-hidden", "false");
    clearTimeout(toastTimer); toastTimer = setTimeout(hideToast, 4300);
  }
  function hideToast() {
    toast.classList.remove("is-visible");
    toast.setAttribute("aria-hidden", "true");
  }
  $("[data-toast-close]").addEventListener("click", hideToast);
  const files = "abcdefgh";
  const names = { k: "king", q: "queen", r: "rook", b: "bishop", n: "knight", p: "pawn" };
  const glyphs = { white: { k: "♔", q: "♕", r: "♖", b: "♗", n: "♘", p: "♙" }, black: { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" } };
  function expandFen(fen) {
    if (fen === "start") fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";
    return fen.split(" ")[0].split("/").flatMap((row) =>
      [...row].flatMap((char) => /\d/.test(char) ? Array(Number(char)).fill("") : [char])
    );
  }
  function addCoordinate(square, text, type) {
    const coordinate = document.createElement("i");
    coordinate.className = `coord ${type}`; coordinate.textContent = text;
    square.append(coordinate);
  }
  function buildBoard(board) {
    const position = expandFen(board.dataset.fen || "start");
    board.setAttribute("role", "grid");
    position.forEach((piece, index) => {
      const fileIndex = index % 8; const rank = 8 - Math.floor(index / 8);
      const squareName = `${files[fileIndex]}${rank}`;
      const color = piece ? (piece === piece.toUpperCase() ? "white" : "black") : "";
      const square = document.createElement("button");
      square.type = "button"; square.className = `square ${(Math.floor(index / 8) + fileIndex) % 2 ? "dark" : "light"}`;
      square.dataset.square = squareName;
      square.setAttribute("role", "gridcell");
      square.setAttribute("aria-label", `${squareName}, ${piece ? `${color} ${names[piece.toLowerCase()]}` : "empty"}`);
      if (piece) {
        square.dataset.piece = piece;
        square.dataset.color = color;
        square.classList.add("has-piece");
        const glyph = document.createElement("span");
        glyph.className = `piece ${color}`;
        glyph.setAttribute("aria-hidden", "true");
        glyph.textContent = glyphs[color][piece.toLowerCase()];
        square.append(glyph);
      }
      if (fileIndex === 0) addCoordinate(square, rank, "rank");
      if (rank === 1) addCoordinate(square, files[fileIndex], "file");
      square.addEventListener("click", () => selectSquare(board, square));
      board.append(square);
    });
  }
  function clearSelection(board) {
    delete board.dataset.selected;
    $$(".square", board).forEach((square) => {
      square.classList.remove("is-selected", "legal"); square.removeAttribute("aria-selected");
    });
  }
  // Presentation-only hints; this static mock deliberately has no rules engine.
  function movementTargets(board, from) {
    const source = $(`[data-square="${from}"]`, board);
    if (!source.dataset.piece) return [];
    const color = source.dataset.color;
    const type = source.dataset.piece.toLowerCase();
    const file = files.indexOf(from[0]);
    const rank = Number(from[1]);
    const direction = color === "white" ? 1 : -1;
    const steps = type === "n"
      ? [[1,2],[2,1],[2,-1],[1,-2],[-1,-2],[-2,-1],[-2,1],[-1,2]]
      : type === "p" ? [[0,direction],[0,direction * 2]]
      : [[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,1],[1,-1],[-1,-1]];
    return steps.map(([df, dr]) => `${files[file + df]}${rank + dr}`).filter((name) => {
      if (!/^[a-h][1-8]$/.test(name)) return false;
      return $("[data-square=" + name + "]", board).dataset.color !== color;
    });
  }
  function selectSquare(board, square) {
    const from = board.dataset.selected;
    const to = square.dataset.square;
    if (from && square.classList.contains("legal")) {
      clearSelection(board);
      showToast(`Demo move: ${from} → ${to}. The position is ready for a real engine.`);
      return;
    }
    if (from === to) {
      clearSelection(board);
      return;
    }
    clearSelection(board);
    board.dataset.selected = to;
    square.classList.add("is-selected");
    square.setAttribute("aria-selected", "true");
    movementTargets(board, to).forEach((target) => $(`[data-square="${target}"]`, board).classList.add("legal"));
  }
  $$(".chessboard").forEach(buildBoard);
  const playBoard = $('[data-board="play"]');
  selectSquare(playBoard, $('[data-square="f3"]', playBoard));
  const nav = $("#primary-nav");
  const navToggle = $(".nav-toggle");
  function closeNav(returnFocus = false) {
    nav.classList.remove("is-open");
    document.body.classList.remove("nav-open");
    navToggle.setAttribute("aria-expanded", "false"); navToggle.setAttribute("aria-label", "Open navigation");
    if (returnFocus) navToggle.focus();
  }
  navToggle.addEventListener("click", () => {
    const open = navToggle.getAttribute("aria-expanded") === "true";
    nav.classList.toggle("is-open", !open);
    document.body.classList.toggle("nav-open", !open);
    navToggle.setAttribute("aria-expanded", String(!open));
    navToggle.setAttribute("aria-label", `${open ? "Open" : "Close"} navigation`);
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".site-header")) closeNav();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") { closeNav(true); hideToast(); }
  });
  const navLinks = $$('.primary-nav a[href^="#"]');
  function setActiveNav(id) {
    navLinks.forEach((link) => {
      const active = link.getAttribute("href") === `#${id}`;
      link.classList.toggle("active", active);
      if (active) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  }
  navLinks.forEach((link) => link.addEventListener("click", () => {
    setActiveNav(link.getAttribute("href").slice(1));
    closeNav();
  }));
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver((entries) => {
      const visible = entries.filter((entry) => entry.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
      if (visible) setActiveNav(visible.target.id);
    }, { rootMargin: "-20% 0px -62% 0px", threshold: [0, 0.1, 0.4] });
    navLinks.forEach((link) => {
      const section = $(link.getAttribute("href"));
      if (section) observer.observe(section);
    });
  }
  const watchTabs = $$("[data-watch-tab]");
  function activateWatch(id, moveFocus = false) {
    watchTabs.forEach((tab) => {
      const selected = tab.dataset.watchTab === id;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      if (selected && moveFocus) tab.focus();
    });
    $$("[data-watch-panel]").forEach((panel) => {
      panel.hidden = panel.dataset.watchPanel !== id;
    });
  }
  watchTabs.forEach((tab, index) => {
    tab.addEventListener("click", () => activateWatch(tab.dataset.watchTab));
    tab.addEventListener("keydown", (event) => {
      let next;
      if (event.key === "ArrowRight") next = (index + 1) % watchTabs.length;
      if (event.key === "ArrowLeft") next = (index - 1 + watchTabs.length) % watchTabs.length;
      if (event.key === "Home") next = 0;
      if (event.key === "End") next = watchTabs.length - 1;
      if (next !== undefined) {
        event.preventDefault();
        activateWatch(watchTabs[next].dataset.watchTab, true);
      }
    });
  });
  $$("[data-watch-open]").forEach((button) => button.addEventListener("click", () => {
    activateWatch(button.dataset.watchOpen);
    showToast("Featured board is now showing. Select a piece to inspect the position.");
    $("#watch").scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth" });
  }));
  $$("[data-demo]").forEach((control) => control.addEventListener("click", (event) => {
    if (control.tagName === "A") event.preventDefault();
    showToast(control.dataset.demo);
  }));
  const setupForm = $("#game-setup");
  const strength = $("#strength");
  function updateStrength() {
    $("#strength-value").textContent = `${Number(strength.value).toLocaleString("en-US")} Elo`;
    const fill = (strength.value - strength.min) / (strength.max - strength.min) * 100;
    strength.style.background = `linear-gradient(90deg, var(--oxblood) 0 ${fill}%, var(--paper-deep) ${fill}%)`;
  }
  strength.addEventListener("input", updateStrength);
  updateStrength();
  setupForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const data = new FormData(setupForm);
    showToast(`${data.get("color")} vs ${data.get("opponent")} · ${Number(strength.value).toLocaleString("en-US")} Elo. Your local board is ready.`);
  });
})();