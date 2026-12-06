(() => {
  "use strict";
  const $ = (s, c = document) => c.querySelector(s);
  const $$ = (s, c = document) => [...c.querySelectorAll(s)];
  const toastEl = $("#toast");
  let toastTimer;
  const toast = (message) => {
    toastEl.textContent = message;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 2800);
  };
  const nav = $("#site-nav"), navToggle = $(".nav-toggle");
  const closeNav = () => { nav.classList.remove("open"); navToggle.setAttribute("aria-expanded", "false"); };
  navToggle.addEventListener("click", () => {
    navToggle.setAttribute("aria-expanded", String(nav.classList.toggle("open")));
  });
  nav.addEventListener("click", (e) => { if (e.target.closest("a")) closeNav(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeNav(); });
  const navLinks = $$(".site-nav a");
  const linkById = new Map(navLinks.map((a) => [a.getAttribute("href").slice(1), a]));
  const spy = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      navLinks.forEach((a) => a.classList.remove("active"));
      linkById.get(entry.target.id)?.classList.add("active");
    });
  }, { rootMargin: "-25% 0px -60% 0px" });
  $$("main section[id]").forEach((section) => spy.observe(section));
  const GLYPHS = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟", K: "♔", Q: "♕", R: "♖", B: "♗", N: "♘", P: "♙" };
  const NAMES = { k: "king", q: "queen", r: "rook", b: "bishop", n: "knight", p: "pawn" };
  const POSITIONS = {
    hero: "r1bq1rk1/pp2bppp/2n1pn2/3p4/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1",
    play: "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R",
    watch1: "r1bq1rk1/pp2bppp/2n1pn2/3p4/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1",
    watch2: "rnbq1rk1/ppp1bppp/4pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R",
    watch3: "8/5pk1/5rp1/3Q4/8/5N2/5PPP/6K1"
  };
  const cache = {};
  const position = (name) => {
    if (cache[name]) return cache[name];
    const rows = POSITIONS[name].split("/").map((row) => {
      const cells = [];
      for (const ch of row) {
        if (/\d/.test(ch)) cells.push(...Array(Number(ch)).fill(""));
        else cells.push(ch);
      }
      return cells;
    });
    return (cache[name] = rows);
  };
  const isWhite = (piece) => piece === piece.toUpperCase();
  const squareAt = (board, name) => board.querySelector(`[data-square="${name}"]`);
  const occupant = (board, name) => squareAt(board, name)?.querySelector(".piece")?.dataset.piece || null;
  const coord = (className, text) => {
    const span = document.createElement("span");
    span.className = className;
    span.textContent = text;
    return span;
  };
  let selected = null;
  function clearSelection() {
    if (!selected) return;
    selected.el.classList.remove("selected");
    selected.board.querySelectorAll(".hint, .capture").forEach((sq) => sq.classList.remove("hint", "capture"));
    selected = null;
  }
  function showTargets(board, from, piece) {
    const file = "abcdefgh".indexOf(from[0]), rank = 8 - Number(from[1]), targets = [];
    const add = (f, r) => {
      if (f < 0 || f > 7 || r < 0 || r > 7) return "out";
      const name = "abcdefgh"[f] + (8 - r), other = occupant(board, name);
      if (!other) { targets.push({ name, capture: false }); return "empty"; }
      if (isWhite(other) !== isWhite(piece)) targets.push({ name, capture: true });
      return "blocked";
    };
    const type = piece.toLowerCase();
    if (type === "p") {
      const dir = isWhite(piece) ? -1 : 1, start = isWhite(piece) ? 6 : 1;
      if (!occupant(board, "abcdefgh"[file] + (8 - rank - dir))) {
        add(file, rank + dir);
        if (rank === start && !occupant(board, "abcdefgh"[file] + (8 - rank - dir * 2))) add(file, rank + dir * 2);
      }
      [-1, 1].forEach((df) => {
        const f = file + df, r = rank + dir;
        if (f < 0 || f > 7 || r < 0 || r > 7) return;
        const other = occupant(board, "abcdefgh"[f] + (8 - r));
        if (other && isWhite(other) !== isWhite(piece)) add(f, r);
      });
    } else if (type === "n") {
      [[1, 2], [2, 1], [2, -1], [1, -2], [-1, -2], [-2, -1], [-2, 1], [-1, 2]].forEach(([df, dr]) => add(file + df, rank + dr));
    } else if (type === "k") {
      for (let df = -1; df <= 1; df++) for (let dr = -1; dr <= 1; dr++) if (df || dr) add(file + df, rank + dr);
    } else {
      const dirs = [];
      if (type === "b" || type === "q") dirs.push([1, 1], [1, -1], [-1, 1], [-1, -1]);
      if (type === "r" || type === "q") dirs.push([1, 0], [-1, 0], [0, 1], [0, -1]);
      dirs.forEach(([df, dr]) => {
        for (let step = 1; step < 8; step++) if (add(file + df * step, rank + dr * step) !== "empty") break;
      });
    }
    targets.forEach(({ name, capture }) => squareAt(board, name)?.classList.add(capture ? "capture" : "hint"));
  }
  function recordMove(from, to, piece) {
    const list = $("#move-list");
    let row = list.lastElementChild;
    if (!row || row.querySelectorAll("b").length >= 2) {
      row = document.createElement("li");
      const number = document.createElement("span");
      number.textContent = `${list.children.length + 1}.`;
      row.append(number);
      list.append(row);
    }
    const move = document.createElement("b");
    move.textContent = `${NAMES[piece.toLowerCase()][0].toUpperCase()}${from}–${to}`;
    row.append(move);
    list.scrollTop = list.scrollHeight;
  }
  function onBoardClick(event) {
    const square = event.target.closest(".square");
    if (!square) return;
    const board = event.currentTarget;
    if (selected && (square.classList.contains("hint") || square.classList.contains("capture"))) {
      square.querySelector(".piece")?.remove();
      square.append(selected.el.querySelector(".piece"));
      if (board.id === "play-board") recordMove(selected.el.dataset.square, square.dataset.square, selected.piece);
      clearSelection();
      return;
    }
    if (selected?.el === square) { clearSelection(); return; }
    clearSelection();
    const piece = square.querySelector(".piece");
    if (!piece) return;
    selected = { board, el: square, piece: piece.dataset.piece };
    square.classList.add("selected");
    showTargets(board, square.dataset.square, selected.piece);
  }
  function buildBoard(board) {
    const rows = position(board.dataset.board), flipped = board.dataset.flipped === "true";
    const frag = document.createDocumentFragment();
    for (let r = 0; r < 8; r++) for (let f = 0; f < 8; f++) {
      const rr = flipped ? 7 - r : r, ff = flipped ? 7 - f : f, piece = rows[rr][ff];
      const name = "abcdefgh"[ff] + (8 - rr), square = document.createElement("button");
      square.type = "button";
      square.className = `square ${(rr + ff) % 2 ? "dark" : "light"}`;
      square.dataset.square = name;
      square.setAttribute("aria-label", piece ? `${name}, ${isWhite(piece) ? "white" : "black"} ${NAMES[piece.toLowerCase()]}` : name);
      if (f === 0) square.append(coord("coord coord-rank", 8 - rr));
      if (r === 7) square.append(coord("coord coord-file", "abcdefgh"[ff]));
      if (piece) {
        const span = document.createElement("span");
        span.className = `piece ${isWhite(piece) ? "white" : "black"}`;
        span.dataset.piece = piece;
        span.textContent = GLYPHS[piece];
        span.setAttribute("aria-hidden", "true");
        square.append(span);
      }
      frag.append(square);
    }
    board.replaceChildren(frag);
  }
  $$(".board").forEach((board) => { buildBoard(board); board.addEventListener("click", onBoardClick); });
  const activateTab = (id) => {
    $$(".tabs [role=tab]").forEach((tab) => tab.setAttribute("aria-selected", String(tab.dataset.tab === id)));
    $$(".tab-panel").forEach((panel) => { panel.hidden = panel.id !== `panel-${id}`; });
    $$(".live-card").forEach((card) => card.classList.toggle("is-active", card.dataset.tabTarget === id));
  };
  $$(".tabs [role=tab]").forEach((tab, index, tabs) => {
    tab.addEventListener("click", () => activateTab(tab.dataset.tab));
    tab.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      e.preventDefault();
      const next = tabs[(index + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      next.focus();
      activateTab(next.dataset.tab);
    });
  });
  $$(".live-card").forEach((card) => card.addEventListener("click", () => activateTab(card.dataset.tabTarget)));
  $("#strength").addEventListener("input", (e) => { $("#strength-out").value = Number(e.target.value).toLocaleString(); });
  document.addEventListener("click", (e) => {
    const demo = e.target.closest(".js-demo");
    if (demo) toast(demo.dataset.toast || "Demo action");
    const action = e.target.closest("[data-action]");
    if (!action) return;
    if (action.dataset.action === "flip") {
      const board = $("#play-board");
      board.dataset.flipped = String(board.dataset.flipped !== "true");
      clearSelection();
      buildBoard(board);
      toast("Board flipped");
    } else if (action.dataset.action === "undo") {
      const row = $("#move-list").lastElementChild, moves = row?.querySelectorAll("b");
      if (moves?.length) moves[moves.length - 1].remove();
      if (row && !row.querySelector("b")) row.remove();
      toast("Last move undone");
    } else {
      toast(action.dataset.action === "resign" ? "Resignation recorded · good game" : "PGN copied to clipboard");
    }
  });
})();