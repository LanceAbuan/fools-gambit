(() => {
  "use strict";
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const toastElement = $("#toast");
  let toastTimer;
  const toast = (message) => {
    toastElement.textContent = message;
    toastElement.classList.add("is-visible");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastElement.classList.remove("is-visible"), 2800);
  };
  document.addEventListener("click", (event) => {
    const trigger = event.target.closest("[data-demo]");
    if (!trigger) return;
    if (trigger.tagName === "A") event.preventDefault();
    toast(trigger.dataset.demo);
  });
  const navToggle = $(".nav-toggle");
  const navWrap = $("#site-menu");
  const closeNav = () => {
    navWrap.classList.remove("is-open");
    navToggle.setAttribute("aria-expanded", "false");
  };
  navToggle.addEventListener("click", () => {
    const open = navToggle.getAttribute("aria-expanded") === "true";
    navToggle.setAttribute("aria-expanded", String(!open));
    navWrap.classList.toggle("is-open", !open);
  });
  $$(".nav a").forEach((link) => link.addEventListener("click", closeNav));
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".topbar")) closeNav();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeNav();
  });
  $$("[data-choice]").forEach((button) => button.addEventListener("click", () => {
    const group = button.closest('[role="group"]');
    $$("[data-choice]", group).forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
  }));
  const strength = $("#strength");
  strength.addEventListener("input", () => {
    $("#strength-value").textContent = `${strength.value} / 20`;
  });
  $("#setup-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const opponent = $('[aria-label="Opponent"] [aria-pressed="true"] span').textContent;
    toast(`Demo game started · ${opponent} · level ${strength.value}`);
  });
  const tabs = $$('[role="tab"][data-watch]');
  const activateTab = (tab, moveFocus = false) => {
    tabs.forEach((item) => {
      const active = item === tab;
      item.setAttribute("aria-selected", String(active));
      item.tabIndex = active ? 0 : -1;
      $(`#${item.getAttribute("aria-controls")}`).hidden = !active;
    });
    if (moveFocus) tab.focus();
  };
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => activateTab(tab));
    tab.addEventListener("keydown", (event) => {
      const keys = ["ArrowLeft", "ArrowRight", "Home", "End"];
      if (!keys.includes(event.key)) return;
      event.preventDefault();
      const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 :
        (index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
      activateTab(tabs[next], true);
    });
  });
  const RUY = ["r1bqkbnr", "1ppp1ppp", "p1n5", "1B2p3", "4P3", "5N2", "PPPP1PPP", "RNBQK2R"];
  const POSITIONS = {
    hero: ["r1bqk2r", "pppp1ppp", "2n2n2", "2b1p3", "2B1P3", "2N2N2", "PPPP1PPP", "R1BQK2R"],
    play: RUY,
    watch0: RUY,
    watch1: ["r1bqkb1r", "pp2pppp", "2np1n2", "2p5", "3PP3", "2N2N2", "PP2BPPP", "R1BQK2R"],
    watch2: ["rnbqkbnr", "ppp2ppp", "4p3", "3p4", "3PP3", "5N2", "PPP2PPP", "RNBQKB1R"]
  };
  const GLYPHS = { K: "♔", Q: "♕", R: "♖", B: "♗", N: "♘", P: "♙", k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
  const NAMES = { k: "king", q: "queen", r: "rook", b: "bishop", n: "knight", p: "pawn" };
  const squareIndex = (square) => (8 - Number(square[1])) * 8 + "abcdefgh".indexOf(square[0]);
  const targetsFor = (position, index) => {
    const piece = position[index];
    if (!piece || piece === ".") return [];
    const white = piece === piece.toUpperCase();
    const type = piece.toLowerCase();
    const row = Math.floor(index / 8);
    const column = index % 8;
    const targets = [];
    const enemy = (value) => value !== "." && (value === value.toUpperCase()) !== white;
    const add = (r, c) => {
      if (r < 0 || r > 7 || c < 0 || c > 7) return false;
      const target = r * 8 + c;
      if (position[target] === ".") { targets.push(target); return true; }
      if (enemy(position[target])) targets.push(target);
      return false;
    };
    if (type === "p") {
      const direction = white ? -1 : 1;
      const start = white ? 6 : 1;
      const one = (row + direction) * 8 + column;
      if (row + direction >= 0 && row + direction < 8 && position[one] === ".") {
        targets.push(one);
        const two = (row + direction * 2) * 8 + column;
        if (row === start && position[two] === ".") targets.push(two);
      }
      [-1, 1].forEach((offset) => {
        const r = row + direction;
        const c = column + offset;
        if (r >= 0 && r < 8 && c >= 0 && c < 8 && enemy(position[r * 8 + c])) targets.push(r * 8 + c);
      });
    } else if (type === "n" || type === "k") {
      const jumps = type === "n" ? [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]] : [[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]];
      jumps.forEach(([r, c]) => add(row + r, column + c));
    } else {
      const diagonal = [[-1,-1],[-1,1],[1,-1],[1,1]];
      const straight = [[-1,0],[1,0],[0,-1],[0,1]];
      const directions = type === "b" ? diagonal : type === "r" ? straight : [...diagonal, ...straight];
      directions.forEach(([dr, dc]) => {
        let r = row + dr;
        let c = column + dc;
        while (add(r, c)) { r += dr; c += dc; }
      });
    }
    return targets;
  };
  const clearSelection = (board) => {
    $$(".is-selected", board).forEach((square) => {
      square.classList.remove("is-selected");
      square.setAttribute("aria-pressed", "false");
    });
    $$(".is-target", board).forEach((square) => square.classList.remove("is-target", "is-occupied"));
  };
  const buildBoard = (board) => {
    const rows = (POSITIONS[board.dataset.board] || []).map((row) => row.replace(/\d/g, (n) => ".".repeat(Number(n))));
    const position = (rows.length ? rows : [".".repeat(8), ".".repeat(8), ".".repeat(8), ".".repeat(8), ".".repeat(8), ".".repeat(8), ".".repeat(8), ".".repeat(8)]).join("").split("");
    board._position = position;
    const fragment = document.createDocumentFragment();
    position.forEach((piece, index) => {
      const row = Math.floor(index / 8);
      const column = index % 8;
      const square = document.createElement("button");
      square.type = "button";
      square.dataset.index = index;
      square.className = `square ${(row + column) % 2 ? "is-dark" : "is-light"}`;
      square.setAttribute("aria-pressed", "false");
      const color = piece === "." ? "" : piece === piece.toUpperCase() ? "white" : "black";
      square.setAttribute("aria-label", `${"abcdefgh"[column]}${8 - row}, ${piece === "." ? "empty" : `${color} ${NAMES[piece.toLowerCase()]}`}`);
      if (piece !== ".") {
        const glyph = document.createElement("span");
        glyph.className = `piece ${color}`;
        glyph.textContent = GLYPHS[piece];
        glyph.setAttribute("aria-hidden", "true");
        square.append(glyph);
      }
      if (column === 0) square.insertAdjacentHTML("beforeend", `<span class="coord rank" aria-hidden="true">${8 - row}</span>`);
      if (row === 7) square.insertAdjacentHTML("beforeend", `<span class="coord file" aria-hidden="true">${"abcdefgh"[column]}</span>`);
      fragment.append(square);
    });
    board.replaceChildren(fragment);
    const last = board.dataset.last;
    if (last && last.length === 4) [squareIndex(last.slice(0, 2)), squareIndex(last.slice(2))].forEach((i) => $(`[data-index="${i}"]`, board).classList.add("is-last"));
    board.addEventListener("click", (event) => {
      const square = event.target.closest(".square");
      if (!square) return;
      const index = Number(square.dataset.index);
      const wasSelected = square.classList.contains("is-selected");
      clearSelection(board);
      if (wasSelected || board._position[index] === ".") return;
      square.classList.add("is-selected");
      square.setAttribute("aria-pressed", "true");
      targetsFor(board._position, index).forEach((target) => {
        const element = $(`[data-index="${target}"]`, board);
        element.classList.add("is-target");
        if (board._position[target] !== ".") element.classList.add("is-occupied");
      });
    });
  };
  $$("[data-board]").forEach(buildBoard);
  $("#flip").addEventListener("click", () => $('[data-board="play"]').classList.toggle("is-flipped"));
  $("#undo").addEventListener("click", () => {
    const list = $("#move-list");
    if (list.children.length <= 1) return;
    list.lastElementChild.remove();
    $$("li", list).forEach((item) => item.classList.remove("current"));
    list.lastElementChild.classList.add("current");
  });
  const navLinks = $$('.nav a[href^="#"]');
  const setActive = (id) => navLinks.forEach((link) => {
    const active = link.getAttribute("href") === `#${id}`;
    link.classList.toggle("is-active", active);
    if (active) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  });
  const sectionObserver = new IntersectionObserver((entries) => {
    entries.forEach((entry) => { if (entry.isIntersecting) setActive(entry.target.id); });
  }, { rootMargin: "-18% 0px -68% 0px" });
  ["overview", "play", "watch", "training", "archive", "about"].forEach((id) => sectionObserver.observe($(`#${id}`)));
  $("#year").textContent = new Date().getFullYear();
})();