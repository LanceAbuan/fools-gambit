const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const positions = { hero: "r1bq1rk1/ppp2ppp/2np1n2/4p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1", play: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", watch0: "r1bqkb1r/pp2pppp/2np1n2/p2p4/2B1P3/2NP1N2/PPP2PPP/R1BQK2R", watch1: "r1b2rk1/pp2bppp/2n1pn2/q1pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1", watch2: "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1" };
const glyphs = { white: { k: "♔", q: "♕", r: "♖", b: "♗", n: "♘", p: "♙" }, black: { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" } };
const pieceNames = { k: "king", q: "queen", r: "rook", b: "bishop", n: "knight", p: "pawn" };
const toast = $("#toast"); let toastTimer; let selected = null;
function notify(message) {
  toast.textContent = `> ${message}`;
  toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), 3400);
}
function positionSquares(fen) {
  const squares = [];
  fen.split("/").forEach((row, r) => {
    let file = 0;
    [...row].forEach((token) => {
      const count = /\d/.test(token) ? Number(token) : 1;
      for (let i = 0; i < count; i += 1) {
        squares.push({ piece: /\d/.test(token) ? "" : token, coord: `${"abcdefgh"[file++]}${8 - r}` });
      }
    });
  });
  return squares;
}
function createPiece(piece) {
  const color = piece === piece.toUpperCase() ? "white" : "black"; const span = document.createElement("span");
  span.className = `piece ${color}`;
  span.textContent = glyphs[color][piece.toLowerCase()];
  span.setAttribute("aria-hidden", "true");
  return span;
}
function labelSquare(square) {
  const piece = square.dataset.piece;
  const color = piece && (piece === piece.toUpperCase() ? "white" : "black");
  square.setAttribute("aria-label", `${square.dataset.square}: ${piece ? `${color} ${pieceNames[piece.toLowerCase()]}` : "empty"}`);
}
function renderBoard(board) {
  const reversed = board.dataset.reversed === "true";
  const squares = positionSquares(positions[board.dataset.board]);
  if (reversed) squares.reverse();
  const fragment = document.createDocumentFragment();
  squares.forEach((entry, index) => {
    const row = Math.floor(index / 8);
    const col = index % 8;
    const square = document.createElement("button");
    square.type = "button";
    square.className = `square ${(row + col) % 2 ? "dark" : "light"}`;
    square.dataset.square = entry.coord;
    square.setAttribute("aria-pressed", "false");
    if (entry.piece) {
      square.dataset.piece = entry.piece;
      square.append(createPiece(entry.piece));
    }
    if (col === 0) { const rank = document.createElement("span"); rank.className = "coord rank"; rank.textContent = entry.coord[1]; square.append(rank); }
    if (row === 7) { const file = document.createElement("span"); file.className = "coord file"; file.textContent = entry.coord[0]; square.append(file); }
    labelSquare(square);
    square.addEventListener("click", () => onSquare(square, board));
    fragment.append(square);
  });
  board.replaceChildren(fragment);
}
function clearSelection() {
  $$(".square.selected, .square.legal").forEach((square) => {
    square.classList.remove("selected", "legal", "occupied");
    square.setAttribute("aria-pressed", "false");
  });
  selected = null;
}
function isWhite(piece) { return piece === piece.toUpperCase(); }
function addTarget(board, row, col, originWhite, targets) {
  if (row < 0 || row > 7 || col < 0 || col > 7) return false;
  const square = board.children[row * 8 + col];
  const piece = square.dataset.piece;
  if (piece && isWhite(piece) === originWhite) return false;
  targets.push(square);
  return !piece;
}
function legalTargets(square, board) {
  const index = [...board.children].indexOf(square);
  const row = Math.floor(index / 8);
  const col = index % 8;
  const piece = square.dataset.piece;
  const type = piece.toLowerCase();
  const white = isWhite(piece);
  const targets = [];
  if (type === "p") {
    const direction = (white ? -1 : 1) * (board.dataset.reversed === "true" ? -1 : 1);
    const startRow = white ? (direction === -1 ? 6 : 1) : (direction === 1 ? 1 : 6);
    if (row + direction >= 0 && row + direction < 8 && !board.children[(row + direction) * 8 + col].dataset.piece) {
      addTarget(board, row + direction, col, white, targets);
      if (row === startRow && !board.children[(row + direction * 2) * 8 + col].dataset.piece) addTarget(board, row + direction * 2, col, white, targets);
    }
    [-1, 1].forEach((dc) => {
      const r = row + direction;
      const c = col + dc;
      if (r < 0 || r > 7 || c < 0 || c > 7) return;
      const target = board.children[r * 8 + c];
      if (target.dataset.piece && isWhite(target.dataset.piece) !== white) targets.push(target);
    });
  } else if (type === "n") {
    [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]].forEach(([dr, dc]) => addTarget(board, row + dr, col + dc, white, targets));
  } else {
    const diagonal = [[-1,-1],[-1,1],[1,-1],[1,1]];
    const straight = [[-1,0],[1,0],[0,-1],[0,1]];
    const directions = type === "b" ? diagonal : type === "r" ? straight : [...diagonal, ...straight];
    const range = type === "k" ? 1 : 7;
    directions.forEach(([dr, dc]) => {
      for (let step = 1; step <= range; step += 1) {
        if (!addTarget(board, row + dr * step, col + dc * step, white, targets)) break;
      }
    });
  }
  return targets;
}
function onSquare(square, board) {
  if (selected && square.classList.contains("legal") && selected.board === board) {
    const moving = selected.square.dataset.piece;
    const from = selected.square.dataset.square;
    selected.square.querySelector(".piece")?.remove();
    delete selected.square.dataset.piece;
    labelSquare(selected.square);
    square.querySelector(".piece")?.remove();
    square.dataset.piece = moving;
    square.append(createPiece(moving));
    labelSquare(square);
    const destination = square.dataset.square;
    clearSelection();
    if (board.dataset.board === "play") $("#play-status").textContent = `${isWhite(moving) ? "WHITE" : "BLACK"}: ${from} → ${destination}`;
    notify(`${pieceNames[moving.toLowerCase()].toUpperCase()} ${from} → ${destination} // MOVE RECORDED`);
    return;
  }
  const wasSelected = selected?.square === square;
  clearSelection();
  if (wasSelected || !square.dataset.piece) return;
  selected = { square, board };
  square.classList.add("selected");
  square.setAttribute("aria-pressed", "true");
  legalTargets(square, board).forEach((target) => {
    target.classList.add("legal");
    if (target.dataset.piece) target.classList.add("occupied");
  });
}
$$(".board").forEach(renderBoard);
$(".nav-toggle").addEventListener("click", (event) => {
  const button = event.currentTarget;
  const open = button.getAttribute("aria-expanded") === "true";
  button.setAttribute("aria-expanded", String(!open));
  $("#site-nav").classList.toggle("open", !open);
});
$$("#site-nav a").forEach((link) => link.addEventListener("click", () => {
  $(".nav-toggle").setAttribute("aria-expanded", "false");
  $("#site-nav").classList.remove("open");
}));
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  $(".nav-toggle").setAttribute("aria-expanded", "false");
  $("#site-nav").classList.remove("open");
  clearSelection();
});
const navLinks = $$("#site-nav a");
const sectionObserver = "IntersectionObserver" in window ? new IntersectionObserver((entries) => {
  entries.forEach((entry) => {
    if (entry.isIntersecting) navLinks.forEach((link) => { const active = link.hash === `#${entry.target.id}`; link.classList.toggle("active", active); if (active) link.setAttribute("aria-current", "location"); else link.removeAttribute("aria-current"); });
  });
}, { rootMargin: "-25% 0px -65% 0px" }) : { observe() {} };
$$("main section[id]").forEach((section) => sectionObserver.observe(section));
const tabs = $$(".game-card[role='tab']");
function activateTab(index) {
  tabs.forEach((tab, i) => {
    tab.setAttribute("aria-selected", String(i === index));
    tab.tabIndex = i === index ? 0 : -1;
    $(`#panel-${i}`).hidden = i !== index;
  });
}
tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => activateTab(index));
  tab.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : (index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    activateTab(next);
    tabs[next].focus();
  });
});
$$("[data-demo]").forEach((button) => button.addEventListener("click", () => notify(`${button.dataset.demo.toUpperCase()} // DEMO ACTION ACKNOWLEDGED`)));
$("#strength").addEventListener("input", (event) => {
  $("#strength-value").textContent = `${String(event.target.value).padStart(2, "0")} / 16`;
});
$("#strength").addEventListener("change", (event) => notify(`STRENGTH SET TO LEVEL ${event.target.value}`));
$("#opponent").addEventListener("change", (event) => notify(`OPPONENT // ${event.target.value.toUpperCase()}`));
$("#player-color").addEventListener("change", (event) => notify(`COLOR // ${event.target.value.toUpperCase()}`));
$("#flip-board").addEventListener("click", () => {
  const board = $("[data-board='play']");
  board.dataset.reversed = String(board.dataset.reversed !== "true");
  clearSelection();
  renderBoard(board);
});
function updateClock() { $("#clock").textContent = `${new Date().toISOString().slice(11, 19)} UTC`; }
updateClock(); setInterval(updateClock, 1000);