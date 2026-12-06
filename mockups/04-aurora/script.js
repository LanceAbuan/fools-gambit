(() => {
"use strict";
const $ = (s, c = document) => c.querySelector(s);
const $$ = (s, c = document) => [...c.querySelectorAll(s)];
let toastTimer;
function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 3400);
}
document.addEventListener("click", (event) => {
  const trigger = event.target.closest("[data-toast]");
  if (trigger) toast(trigger.dataset.toast);
});
const nav = $("#site-nav");
const navToggle = $(".nav-toggle");
function closeNav() {
  if (!nav.classList.contains("is-open")) return;
  nav.classList.remove("is-open");
  navToggle.setAttribute("aria-expanded", "false");
  navToggle.setAttribute("aria-label", "Open menu");
  $("use", navToggle).setAttribute("href", "#i-menu");
}
navToggle.addEventListener("click", () => {
  const open = navToggle.getAttribute("aria-expanded") === "true";
  nav.classList.toggle("is-open", !open);
  navToggle.setAttribute("aria-expanded", String(!open));
  navToggle.setAttribute("aria-label", open ? "Open menu" : "Close menu");
  $("use", navToggle).setAttribute("href", open ? "#i-menu" : "#i-close");
});
nav.addEventListener("click", (event) => { if (event.target.closest("a")) closeNav(); });
document.addEventListener("click", (event) => { if (!event.target.closest(".topbar")) closeNav(); });
document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeNav(); });
window.addEventListener("resize", () => { if (window.innerWidth > 900) closeNav(); });
const navLinks = $$(".nav a");
const setActive = (id) => navLinks.forEach((link) => {
  if (link.getAttribute("href") === `#${id}`) link.setAttribute("aria-current", "true");
  else link.removeAttribute("aria-current");
});
navLinks[0].setAttribute("aria-current", "true");
if ("IntersectionObserver" in window) {
  const spy = new IntersectionObserver((entries) => {
    entries.forEach((entry) => { if (entry.isIntersecting) setActive(entry.target.id); });
  }, { rootMargin: "-35% 0px -55% 0px" });
  navLinks.forEach((link) => { const section = $(link.getAttribute("href")); if (section) spy.observe(section); });
}
const revealItems = $$(".section-head,.hero-copy,.hero-visual,.play-grid>*,.watch-grid>*,.training-grid>*,.about-grid>*,.table-wrap");
revealItems.forEach((el, index) => { el.dataset.reveal = ""; el.style.setProperty("--d", `${(index % 4) * 70}ms`); });
if ("IntersectionObserver" in window) {
  const reveal = new IntersectionObserver((entries) => entries.forEach((entry) => {
    if (entry.isIntersecting) { entry.target.classList.add("is-in"); reveal.unobserve(entry.target); }
  }), { threshold: 0.08 });
  revealItems.forEach((el) => reveal.observe(el));
} else revealItems.forEach((el) => el.classList.add("is-in"));
const GLYPHS = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟", K: "♔", Q: "♕", R: "♖", B: "♗", N: "♘", P: "♙" };
const NAMES = { k: "king", q: "queen", r: "rook", b: "bishop", n: "knight", p: "pawn" };
const POSITIONS = {
  hero: ["r1bq1rk1", "pp2bppp", "2np1n2", "2p1p3", "2B1P3", "2NP1N2", "PP2QPPP", "R1B2RK1"],
  play: ["r1bqk2r", "pppp1ppp", "2n2n2", "2b1p3", "2B1P3", "2N2N2", "PPPP1PPP", "R1BQK2R"],
  liveA: ["r2q1rk1", "pp1bbppp", "2np1n2", "2p1p3", "2B1P3", "2NP1N2", "PP1Q1PPP", "R1B2RK1"],
  liveB: ["rnbq1rk1", "ppp2ppp", "4pn2", "3p4", "2PP4", "2N1PN2", "PP3PPP", "R1BQKB1R"],
};
const LIVE = [
  { board: "liveA", title: "Self-play · Board 1", eval: "Eval +0.4", moves: [["02:14:08", "18. Qe2", "Sicilian · +0.4", "412k n/s"], ["02:13:54", "17… O-O", "Castles into calm", "398k n/s"], ["02:13:41", "17. O-O", "King safety first", "405k n/s"], ["02:13:22", "16… Be7", "Developing with tempo", "389k n/s"]], lines: [["+0.42", "18.Qe2 O-O 19.Rd1 Qc7", "Main line · 38% visits"], ["+0.31", "18.Rd1 O-O 19.Qe2 Rc8", "Solid · 27% visits"], ["+0.18", "18.a4 O-O 19.Qe2 b4", "Space grab · 19% visits"]] },
  { board: "liveB", title: "Gauntlet · Board 2", eval: "Eval −1.2", moves: [["02:14:02", "14… Nf6", "French · −1.2", "431k n/s"], ["02:13:46", "14. e5", "Space, but at a cost", "427k n/s"], ["02:13:30", "13… d4", "Pawn storm brewing", "419k n/s"], ["02:13:11", "13. c5", "Stockfish approves", "440k n/s"]], lines: [["−1.20", "15.Bd2 Nc6 16.Qb3 a5", "Defense · 44% visits"], ["−1.08", "15.Be2 Nc6 16.O-O Qb6", "Counterplay · 25% visits"], ["−0.96", "15.a3 Nc6 16.Bd2 a5", "Slow burn · 17% visits"]] },
  { board: "hero", title: "Evaluation · Board 3", eval: "Eval +2.8", moves: [["02:12:58", "21. Nxf7", "Caro-Kann · +2.8", "376k n/s"], ["02:12:40", "20… Rfd8", "Demo bot wobbles", "365k n/s"], ["02:12:21", "20. Rad1", "All pieces, one party", "371k n/s"], ["02:12:02", "19… Qc7", "Too slow, friend", "359k n/s"]], lines: [["+2.84", "21.Nxf7 Kxf7 22.Qb3+", "Tactic found · 61% visits"], ["+1.92", "21.Rd2 Qc7 22.Rfd1", "Safe edge · 22% visits"], ["+1.55", "21.Ng5 Qc7 22.Qf3", "Spicy · 11% visits"]] },
];
function parse(position) {
  return position.flatMap((row) => [...row].flatMap((ch) => /\d/.test(ch) ? Array(Number(ch)).fill(".") : [ch]));
}
function squareName(index) { return `${"abcdefgh"[index % 8]}${8 - Math.floor(index / 8)}`; }
function render(state) {
  state.el.classList.toggle("is-flipped", state.flipped);
  state.el.innerHTML = state.cells.map((piece, index) => {
    const row = Math.floor(index / 8), col = index % 8, light = (row + col) % 2 === 0;
    const white = piece !== "." && piece === piece.toUpperCase();
    const label = piece === "." ? `${squareName(index)}, empty` : `${squareName(index)}, ${white ? "white" : "black"} ${NAMES[piece.toLowerCase()]}`;
    return `<button type="button" class="square ${light ? "light" : "dark"}" data-i="${index}" aria-label="${label}">${piece === "." ? "" : `<span class="piece ${white ? "white" : "black"}">${GLYPHS[piece]}</span>`}${col === 0 ? `<span class="coord rank">${8 - row}</span>` : ""}${row === 7 ? `<span class="coord file">${"abcdefgh"[col]}</span>` : ""}</button>`;
  }).join("");
}
const DIRS = { n: [[1, 2], [2, 1], [-1, 2], [-2, 1], [1, -2], [2, -1], [-1, -2], [-2, -1]], b: [[1, 1], [1, -1], [-1, 1], [-1, -1]], r: [[1, 0], [-1, 0], [0, 1], [0, -1]], q: [[1, 1], [1, -1], [-1, 1], [-1, -1], [1, 0], [-1, 0], [0, 1], [0, -1]], k: [[1, 1], [1, -1], [-1, 1], [-1, -1], [1, 0], [-1, 0], [0, 1], [0, -1]] };
function targets(state, index) {
  const piece = state.cells[index];
  if (piece === ".") return [];
  const white = piece === piece.toUpperCase(), type = piece.toLowerCase(), row = Math.floor(index / 8), col = index % 8, out = [];
  const add = (r, c) => {
    if (r < 0 || r > 7 || c < 0 || c > 7) return false;
    const next = r * 8 + c, target = state.cells[next];
    if (target === ".") { out.push(next); return true; }
    if ((target === target.toUpperCase()) !== white) out.push(next);
    return false;
  };
  if (type === "p") {
    const dir = white ? -1 : 1, start = white ? 6 : 1;
    if (row + dir >= 0 && row + dir < 8 && state.cells[(row + dir) * 8 + col] === ".") {
      out.push((row + dir) * 8 + col);
      if (row === start && state.cells[(row + 2 * dir) * 8 + col] === ".") out.push((row + 2 * dir) * 8 + col);
    }
    [[dir, -1], [dir, 1]].forEach(([dr, dc]) => { const r = row + dr, c = col + dc; if (r < 0 || r > 7 || c < 0 || c > 7) return; const target = state.cells[r * 8 + c]; if (target !== "." && (target === target.toUpperCase()) !== white) out.push(r * 8 + c); });
    return out;
  }
  if (type === "n" || type === "k") { DIRS[type].forEach(([dr, dc]) => add(row + dr, col + dc)); return out; }
  const range = 7;
  DIRS[type].forEach(([dr, dc]) => { for (let step = 1; step <= range; step++) { if (!add(row + dr * step, col + dc * step)) break; } });
  return out;
}
function clearSelection(state) { state.selected = -1; $$(".is-selected", state.el).forEach((el) => el.classList.remove("is-selected")); $$(".is-target", state.el).forEach((el) => el.classList.remove("is-target", "has-piece")); }
function onSquare(state, index) {
  const square = $("[data-i=\"" + index + "\"]", state.el);
  if (state.selected === index) { clearSelection(state); return; }
  if (state.selected >= 0 && square.classList.contains("is-target")) {
    state.cells[index] = state.cells[state.selected];
    state.cells[state.selected] = ".";
    clearSelection(state);
    render(state);
    if (state.el.dataset.board === "play") {
      const turn = $(".turn");
      turn.textContent = "Fool is thinking";
      setTimeout(() => { turn.textContent = "Your turn"; }, 900);
    }
    return;
  }
  clearSelection(state);
  if (state.cells[index] === ".") return;
  state.selected = index;
  square.classList.add("is-selected");
  targets(state, index).forEach((target) => { const el = $("[data-i=\"" + target + "\"]", state.el); el.classList.add("is-target"); if (state.cells[target] !== ".") el.classList.add("has-piece"); });
}
const boards = new Map();
$$(".board").forEach((el) => {
  const key = el.dataset.board;
  const state = { el, cells: parse(POSITIONS[key === "live" ? "liveA" : key]), selected: -1, flipped: false };
  boards.set(key, state);
  render(state);
  el.addEventListener("click", (event) => { const square = event.target.closest(".square"); if (square) onSquare(state, Number(square.dataset.i)); });
});
function renderDetail(game) {
  $("#live-moves").innerHTML = game.moves.map((move) => `<li><time>${move[0]}</time><span>${move[1]} <small>${move[2]}</small></span><b>${move[3]}</b></li>`).join("");
  $("#engine-lines").innerHTML = game.lines.map((line) => `<li><b>${line[0]}</b><span>${line[1]}</span><small>${line[2]}</small></li>`).join("");
}
$$("[data-game]").forEach((card) => card.addEventListener("click", () => {
  $$("[data-game]").forEach((item) => { const active = item === card; item.classList.toggle("is-active", active); item.setAttribute("aria-selected", String(active)); });
  const game = LIVE[Number(card.dataset.game)];
  $("#featured-title").textContent = game.title;
  $("#featured-eval").textContent = game.eval;
  const live = boards.get("live");
  live.cells = parse(POSITIONS[game.board]);
  clearSelection(live);
  render(live);
  renderDetail(game);
}));
const watchTabs = $$("[data-watch-tab]");
watchTabs.forEach((tab) => tab.addEventListener("click", () => {
  watchTabs.forEach((item) => item.setAttribute("aria-selected", String(item === tab)));
  $$("[data-panel]").forEach((panel) => { panel.hidden = panel.dataset.panel !== tab.dataset.watchTab; });
}));
const strength = $("#strength");
const strengthOut = $("#strength-out");
strength.addEventListener("input", () => {
  strengthOut.textContent = `${Number(strength.value).toLocaleString()} Elo`;
  strength.style.setProperty("--fill", `${((strength.value - strength.min) / (strength.max - strength.min)) * 100}%`);
});
strength.dispatchEvent(new Event("input"));
$("#setup-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const color = $("input[name=color]:checked").value;
  const play = boards.get("play");
  play.cells = parse(POSITIONS.play);
  clearSelection(play);
  render(play);
  toast(`${color} vs ${$("#opponent").value} · ${strengthOut.textContent}. Your board is ready.`);
});
$$("[data-action]").forEach((button) => button.addEventListener("click", () => {
  const action = button.dataset.action;
  if (action === "flip") { const play = boards.get("play"); play.flipped = !play.flipped; render(play); toast("Board flipped. Same game, new perspective."); }
  if (action === "undo") { const last = $("#move-list li:last-child"); if (last) last.remove(); toast("Move undone · the Fool pretends that never happened."); }
  if (action === "resign") toast("You resigned. The Fool salutes you. Rematch?");
  if (action === "pgn") {
    const pgn = "[Event \"Local Sparring\"]\n[White \"Fool NN\"]\n[Black \"You\"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 *";
    if (navigator.clipboard) navigator.clipboard.writeText(pgn).catch(() => {});
    toast("PGN copied · 6 moves, zero regrets.");
  }
}));
})();