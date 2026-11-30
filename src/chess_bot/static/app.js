/* chess-bot Local Coach — Interactive Vanilla JS SPA (Zero Build Step) */

(() => {
  "use strict";

  const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
  const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"];
  const PIECE_VALUES = { p: 1, n: 3, b: 3, r: 5, q: 9 };
  const STARTING_COUNTS = { p: 8, n: 2, b: 2, r: 2, q: 1 };
  const CAPTURED_SYMBOLS = {
    w: { q: "♕", r: "♖", b: "♗", n: "♘", p: "♙" },
    b: { q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" },
  };

  /* ==================== INLINE NEO-STYLE SVG PIECES ==================== */
  function buildPieceSvg(code) {
    const isWhite = code === code.toUpperCase();
    const type = code.toLowerCase();
    const fill = isWhite ? "#ffffff" : "#4a4845";
    const shade = isWhite ? "#e3e1dc" : "#343230";
    const stroke = isWhite ? "#262421" : "#1a1917";
    const accent = isWhite ? "#262421" : "#c7c5c1";

    const shapes = {
      p: `
        <circle cx="22.5" cy="14" r="5.5" fill="${fill}" stroke="${stroke}" stroke-width="2.1"/>
        <path d="M16 22 C16 19.5 29 19.5 29 22 C29 24.5 26 26.5 26.5 31 L31 36.5 L31 39.5 L14 39.5 L14 36.5 L18.5 31 C19 26.5 16 24.5 16 22 Z"
              fill="${fill}" stroke="${stroke}" stroke-width="2.1" stroke-linejoin="round"/>
        <path d="M15.5 36.5 H29.5" stroke="${shade}" stroke-width="2" stroke-linecap="round"/>
      `,
      r: `
        <path d="M12 10 H16.5 V14 H20 V10 H25 V14 H28.5 V10 H33 V18 L29.5 21.5 V31.5 L33 35.5 V39.5 H12 V35.5 L15.5 31.5 V21.5 L12 18 Z"
              fill="${fill}" stroke="${stroke}" stroke-width="2.1" stroke-linejoin="round"/>
        <path d="M15.5 21.5 H29.5 M15.5 31.5 H29.5 M13.5 35.8 H31.5" stroke="${accent}" stroke-width="1.6" stroke-linecap="round"/>
      `,
      n: `
        <path d="M14 39.5 L32 39.5 L32 35.5 C32 30 33.5 23.5 31 17 C29.5 13 26.5 10.5 22 9.5 L20.5 6.5 L17.5 10 C13.5 12.5 11.5 17 11 21 C10.8 22.8 12.2 24.2 14 23.8 L17.5 22.2 C18.8 21.6 20 22 20.5 23 C18 25.5 15.5 29.5 14 35.5 Z"
              fill="${fill}" stroke="${stroke}" stroke-width="2.1" stroke-linejoin="round"/>
        <circle cx="17.5" cy="15.8" r="1.4" fill="${accent}"/>
        <path d="M25.5 14 C28 18.5 28.5 25.5 27.5 34" fill="none" stroke="${shade}" stroke-width="2.2" stroke-linecap="round"/>
        <path d="M14.5 36 H31.5" stroke="${accent}" stroke-width="1.6" stroke-linecap="round"/>
      `,
      b: `
        <circle cx="22.5" cy="8.5" r="2.6" fill="${fill}" stroke="${stroke}" stroke-width="1.9"/>
        <path d="M22.5 11.5 C16.5 14.5 14 20.5 16 26.5 C16.8 28.8 18 30.2 18 31.5 H27 C27 30.2 28.2 28.8 29 26.5 C31 20.5 28.5 14.5 22.5 11.5 Z"
              fill="${fill}" stroke="${stroke}" stroke-width="2.1" stroke-linejoin="round"/>
        <path d="M15 35.5 L18 31.5 H27 L30 35.5 V39.5 H15 Z"
              fill="${fill}" stroke="${stroke}" stroke-width="2.1" stroke-linejoin="round"/>
        <path d="M22.5 17 V24.5 M19 20.8 H26" stroke="${accent}" stroke-width="1.9" stroke-linecap="round"/>
        <path d="M16 36 H29" stroke="${accent}" stroke-width="1.5" stroke-linecap="round"/>
      `,
      q: `
        <circle cx="9.5" cy="13" r="2.3" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>
        <circle cx="16" cy="9.5" r="2.3" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>
        <circle cx="22.5" cy="8.2" r="2.5" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>
        <circle cx="29" cy="9.5" r="2.3" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>
        <circle cx="35.5" cy="13" r="2.3" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>
        <path d="M10.5 15.5 L15 28 L16.2 12 L20 27 L22.5 11 L25 27 L28.8 12 L30 28 L34.5 15.5 L31.5 34.5 V39.5 H13.5 V34.5 Z"
              fill="${fill}" stroke="${stroke}" stroke-width="2.1" stroke-linejoin="round"/>
        <path d="M14.5 34.8 H30.5" stroke="${accent}" stroke-width="1.7" stroke-linecap="round"/>
      `,
      k: `
        <path d="M22.5 6.5 V14 M19 9.8 H26" stroke="${stroke}" stroke-width="2.5" stroke-linecap="round"/>
        <path d="M22.5 15 C18 14.5 11 16.5 11 23 C11 27.5 14 30.8 16 33.5 H29 C31 30.8 34 27.5 34 23 C34 16.5 27 14.5 22.5 15 Z"
              fill="${fill}" stroke="${stroke}" stroke-width="2.1" stroke-linejoin="round"/>
        <path d="M14.5 33.5 H30.5 L32 39.5 H13 Z"
              fill="${fill}" stroke="${stroke}" stroke-width="2.1" stroke-linejoin="round"/>
        <path d="M22.5 16 V32.5" stroke="${accent}" stroke-width="1.7" stroke-linecap="round"/>
        <path d="M15 36.5 H30" stroke="${accent}" stroke-width="1.5" stroke-linecap="round"/>
      `,
    };

    return `<svg class="piece-svg" viewBox="0 0 45 45" aria-hidden="true">${shapes[type] || ""}</svg>`;
  }

  const PIECE_SVG_CACHE = {};
  for (const code of ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]) {
    PIECE_SVG_CACHE[code] = buildPieceSvg(code);
  }

  /* ==================== APPLICATION STATE ==================== */
  const state = {
    activeTab: "analyze",
    username: "",
    games: [],
    gamesTotalCount: 0,
    gameFilters: {
      outcome: "",
      timeClass: "",
      dateFrom: "",
      dateTo: "",
    },
    currentGame: null,
    plyIndex: 0, // 0 = start pos, 1..N = after move N
    analyzeFlipped: false,
    manualFlip: false,
    showArrows: true,
    movesFilter: "all", // "all" | "mistakes"
    pvPreview: null, // { stepIdx, fen, uci, san, label } | null

    trainCards: [],
    trainStats: null,
    trainIndex: 0,
    trainFlipped: false,
    trainSelectedSquare: null,
    trainSolved: false,
    trainRevealed: false,
    trainLastArrows: [],
    trainPvPreview: null, // { fen, uci, label, chipKey } | null

    profileData: null,
    syncPollTimer: null,
    coachBudget: null,
    coachBudgetOpen: false,
    coachMoveCache: {},
  };

  /* ==================== DOM HELPERS ==================== */
  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const text = await resp.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = { detail: text };
    }
    if (!resp.ok) {
      const msg = (data && (data.detail || data.error)) || `HTTP ${resp.status}`;
      const err = new Error(msg);
      err.status = resp.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  /* ==================== CHESS / FEN UTILITIES ==================== */
  function parseFen(fen) {
    const safeFen = fen || START_FEN;
    const parts = safeFen.trim().split(/\s+/);
    const placement = parts[0] || START_FEN.split(" ")[0];
    const turn = parts[1] === "b" ? "b" : "w";
    const rows = placement.split("/");
    const board = {};
    for (let r = 0; r < 8; r++) {
      const rank = 8 - r;
      let fileIdx = 0;
      const rowStr = rows[r] || "";
      for (const ch of rowStr) {
        if (ch >= "1" && ch <= "8") {
          fileIdx += Number(ch);
        } else {
          if (fileIdx < 8) {
            board[`${FILES[fileIdx]}${rank}`] = ch;
            fileIdx += 1;
          }
        }
      }
    }
    return { board, turn };
  }

  function computeMaterial(board) {
    const present = {
      w: { p: 0, n: 0, b: 0, r: 0, q: 0 },
      b: { p: 0, n: 0, b: 0, r: 0, q: 0 },
    };
    let whitePts = 0;
    let blackPts = 0;
    for (const piece of Object.values(board)) {
      const color = piece === piece.toUpperCase() ? "w" : "b";
      const type = piece.toLowerCase();
      if (type in PIECE_VALUES) {
        present[color][type] += 1;
        if (color === "w") whitePts += PIECE_VALUES[type];
        else blackPts += PIECE_VALUES[type];
      }
    }
    // Captured by White = missing Black pieces; captured by Black = missing White pieces
    const capturedBy = { w: [], b: [] };
    for (const type of ["q", "r", "b", "n", "p"]) {
      const missingBlack = Math.max(0, STARTING_COUNTS[type] - present.b[type]);
      for (let i = 0; i < missingBlack; i++) capturedBy.w.push(CAPTURED_SYMBOLS.b[type]);
      const missingWhite = Math.max(0, STARTING_COUNTS[type] - present.w[type]);
      for (let i = 0; i < missingWhite; i++) capturedBy.b.push(CAPTURED_SYMBOLS.w[type]);
    }
    return {
      capturedBy,
      whiteAdvantage: whitePts - blackPts,
    };
  }

  function formatClock(seconds) {
    if (seconds === null || seconds === undefined || Number.isNaN(Number(seconds))) {
      return "--:--";
    }
    const total = Math.max(0, Math.round(Number(seconds)));
    const hrs = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    const secs = total % 60;
    if (hrs > 0) {
      return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
    }
    return `${mins}:${String(secs).padStart(2, "0")}`;
  }

  function isWhiteMover(move) {
    if (!move) return true;
    if (move.fen_before) {
      const parts = move.fen_before.trim().split(/\s+/);
      if (parts[1] === "w") return true;
      if (parts[1] === "b") return false;
    }
    return move.ply % 2 === 1;
  }

  function toWhitePovEval(move) {
    if (!move) return { cp: 0, mate: null };
    const sign = isWhiteMover(move) ? 1 : -1;
    if (move.score_mate_after !== null && move.score_mate_after !== undefined) {
      return { cp: null, mate: sign * Number(move.score_mate_after) };
    }
    if (move.score_cp_after !== null && move.score_cp_after !== undefined) {
      return { cp: sign * Number(move.score_cp_after), mate: null };
    }
    return { cp: 0, mate: null };
  }

  function formatWhitePovEval(evalObj) {
    if (evalObj.mate !== null && evalObj.mate !== undefined) {
      return evalObj.mate >= 0 ? `+M${Math.abs(evalObj.mate)}` : `-M${Math.abs(evalObj.mate)}`;
    }
    const pawns = (evalObj.cp || 0) / 100;
    const prefix = pawns > 0.04 ? "+" : "";
    return `${prefix}${pawns.toFixed(1)}`;
  }

  function formatMoveNotation(move) {
    const moveNum = Math.floor((move.ply + 1) / 2);
    return isWhiteMover(move) ? `${moveNum}. ${move.san}` : `${moveNum}... ${move.san}`;
  }

  const BOOK_ICON_SVG = `
    <svg class="class-pill-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M2 3.5C4.2 3.5 6.4 4.1 8 5.2C9.6 4.1 11.8 3.5 14 3.5V12.5C11.8 12.5 9.6 13.1 8 14C6.4 13.1 4.2 12.5 2 12.5V3.5Z"/>
      <path d="M8 5.2V14"/>
    </svg>
  `.trim();

  function classificationClass(cls) {
    if (!cls) return "";
    const key = cls.toLowerCase();
    if (key.includes("book")) return "cls-book";
    if (key.includes("great")) return "cls-great";
    if (key.includes("best")) return "cls-best";
    if (key.includes("excellent")) return "cls-excellent";
    if (key.includes("good")) return "cls-good";
    if (key.includes("inaccuracy")) return "cls-inaccuracy";
    if (key.includes("mistake")) return "cls-mistake";
    if (key.includes("blunder")) return "cls-blunder";
    return "cls-good";
  }

  function classificationColor(cls) {
    const map = {
      "cls-book": "#b58863",
      "cls-best": "#81b64c",
      "cls-great": "#5c8bb0",
      "cls-excellent": "#96bc4b",
      "cls-good": "#8ea880",
      "cls-inaccuracy": "#f7c631",
      "cls-mistake": "#ffa459",
      "cls-blunder": "#fa412d",
    };
    return map[classificationClass(cls)] || "#8ea880";
  }

  /* ==================== BOARD & ARROW RENDERER ==================== */
  function squareToCenter(sq, flipped) {
    if (!sq || sq.length < 2) return null;
    const fileIdx = FILES.indexOf(sq[0]);
    const rankNum = Number(sq[1]);
    if (fileIdx < 0 || rankNum < 1 || rankNum > 8) return null;
    const col = flipped ? 7 - fileIdx : fileIdx;
    const row = flipped ? rankNum - 1 : 8 - rankNum;
    return { x: col * 100 + 50, y: row * 100 + 50 };
  }

  function isKnightJump(dx, dy) {
    const absDx = Math.abs(dx);
    const absDy = Math.abs(dy);
    return (absDx === 100 && absDy === 200) || (absDx === 200 && absDy === 100);
  }

  function buildArrowHeadPolygon(tip, dir, headLength, headHalfWidth, color) {
    const baseX = tip.x - dir.x * headLength;
    const baseY = tip.y - dir.y * headLength;
    const perpX = -dir.y;
    const perpY = dir.x;
    const p1x = baseX + perpX * headHalfWidth;
    const p1y = baseY + perpY * headHalfWidth;
    const p2x = baseX - perpX * headHalfWidth;
    const p2y = baseY - perpY * headHalfWidth;
    return {
      base: { x: baseX, y: baseY },
      svg: `<polygon points="${tip.x.toFixed(1)},${tip.y.toFixed(1)} ${p1x.toFixed(1)},${p1y.toFixed(1)} ${p2x.toFixed(1)},${p2y.toFixed(1)}" fill="${color}" />`,
    };
  }

  function renderArrows(svgEl, arrows, flipped) {
    if (!svgEl) return;
    if (!arrows || arrows.length === 0) {
      svgEl.innerHTML = "";
      return;
    }

    const shaftWidth = 20;
    const headLength = 34;
    const headHalfWidth = 24;
    const groups = [];

    arrows.forEach((arrow) => {
      if (!arrow.uci || arrow.uci.length < 4) return;
      const from = squareToCenter(arrow.uci.slice(0, 2), flipped);
      const to = squareToCenter(arrow.uci.slice(2, 4), flipped);
      if (!from || !to) return;

      const dx = to.x - from.x;
      const dy = to.y - from.y;
      const len = Math.hypot(dx, dy);
      if (len < 1) return;

      const color = arrow.color || "#81b64c";
      const opacity = arrow.opacity ?? 0.82;

      if (isKnightJump(dx, dy)) {
        // Move 2 squares along the long axis first, then bend 90° and enter target square
        const verticalFirst = Math.abs(dy) > Math.abs(dx);
        const dir1 = verticalFirst
          ? { x: 0, y: Math.sign(dy) }
          : { x: Math.sign(dx), y: 0 };
        const dir2 = verticalFirst
          ? { x: Math.sign(dx), y: 0 }
          : { x: 0, y: Math.sign(dy) };
        const corner = verticalFirst
          ? { x: from.x, y: to.y }
          : { x: to.x, y: from.y };

        const startOffset = 28;
        const startX = from.x + dir1.x * startOffset;
        const startY = from.y + dir1.y * startOffset;
        const head = buildArrowHeadPolygon(to, dir2, headLength, headHalfWidth, color);
        const shaftEndX = head.base.x + dir2.x * 1;
        const shaftEndY = head.base.y + dir2.y * 1;

        groups.push(`
          <g opacity="${opacity}">
            <path d="M ${startX.toFixed(1)} ${startY.toFixed(1)} L ${corner.x.toFixed(1)} ${corner.y.toFixed(1)} L ${shaftEndX.toFixed(1)} ${shaftEndY.toFixed(1)}"
                  fill="none" stroke="${color}" stroke-width="${shaftWidth}"
                  stroke-linejoin="miter" stroke-linecap="butt" />
            ${head.svg}
          </g>
        `);
      } else {
        const dir = { x: dx / len, y: dy / len };
        const startOffset = Math.min(28, len * 0.25);
        const startX = from.x + dir.x * startOffset;
        const startY = from.y + dir.y * startOffset;
        const head = buildArrowHeadPolygon(to, dir, headLength, headHalfWidth, color);
        const shaftEndX = head.base.x + dir.x * 1;
        const shaftEndY = head.base.y + dir.y * 1;

        groups.push(`
          <g opacity="${opacity}">
            <line x1="${startX.toFixed(1)}" y1="${startY.toFixed(1)}" x2="${shaftEndX.toFixed(1)}" y2="${shaftEndY.toFixed(1)}"
                  stroke="${color}" stroke-width="${shaftWidth}" stroke-linecap="butt" />
            ${head.svg}
          </g>
        `);
      }
    });

    svgEl.innerHTML = groups.join("");
  }

  function renderBoard(boardEl, fen, options = {}) {
    const {
      flipped = false,
      lastMoveUci = null,
      selectedSquare = null,
      onSquareClick = null,
    } = options;

    const { board } = parseFen(fen);
    const lastFrom = lastMoveUci && lastMoveUci.length >= 4 ? lastMoveUci.slice(0, 2) : null;
    const lastTo = lastMoveUci && lastMoveUci.length >= 4 ? lastMoveUci.slice(2, 4) : null;

    const frag = document.createDocumentFragment();
    for (let row = 0; row < 8; row++) {
      const rank = flipped ? row + 1 : 8 - row;
      for (let col = 0; col < 8; col++) {
        const fileIdx = flipped ? 7 - col : col;
        const file = FILES[fileIdx];
        const sq = `${file}${rank}`;
        const isLight = (fileIdx + rank) % 2 === 1;

        const cell = document.createElement("div");
        cell.className = `square ${isLight ? "light" : "dark"}`;
        cell.dataset.square = sq;

        if (sq === lastFrom || sq === lastTo) {
          cell.classList.add("last-move");
        }
        if (sq === selectedSquare) {
          cell.classList.add("selected");
        }

        if (col === 0) {
          const rLabel = document.createElement("span");
          rLabel.className = "coord-rank";
          rLabel.textContent = String(rank);
          cell.appendChild(rLabel);
        }
        if (row === 7) {
          const fLabel = document.createElement("span");
          fLabel.className = "coord-file";
          fLabel.textContent = file;
          cell.appendChild(fLabel);
        }

        const piece = board[sq];
        if (piece && PIECE_SVG_CACHE[piece]) {
          cell.insertAdjacentHTML("beforeend", PIECE_SVG_CACHE[piece]);
        }

        if (onSquareClick) {
          cell.addEventListener("click", () => onSquareClick(sq, piece || null));
        }

        frag.appendChild(cell);
      }
    }
    boardEl.innerHTML = "";
    boardEl.appendChild(frag);
  }

  /* ==================== TAB NAVIGATION ==================== */
  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });

    if (tabName === "train") {
      loadTrainDue();
    } else if (tabName === "profile") {
      loadProfile();
    }
  }

  /* ==================== ANALYZE TAB ==================== */
  function resolvePlayerRole(playerName) {
    const user = state.username.trim().toLowerCase();
    if (!user || !playerName) return null;
    return playerName.trim().toLowerCase() === user ? "you" : "opp";
  }

  function updateEvalBar(evalObj) {
    const bar = $("analyze-eval-bar");
    const fill = $("analyze-eval-fill");
    const topLabel = $("analyze-eval-top");
    const bottomLabel = $("analyze-eval-bottom");

    let whitePct = 50;
    if (evalObj.mate !== null && evalObj.mate !== undefined) {
      whitePct = evalObj.mate > 0 ? 100 : 0;
    } else {
      const cp = evalObj.cp || 0;
      // Smooth sigmoid-like mapping matching standard eval bar feel
      whitePct = 50 + 48 * Math.tanh(cp / 420);
      whitePct = Math.max(4, Math.min(96, whitePct));
    }

    const labelText = formatWhitePovEval(evalObj);
    const whiteWinning =
      evalObj.mate !== null && evalObj.mate !== undefined
        ? evalObj.mate >= 0
        : (evalObj.cp || 0) >= 0;

    bar.style.justifyContent = state.analyzeFlipped ? "flex-start" : "flex-end";
    fill.style.height = `${whitePct.toFixed(1)}%`;

    if (state.analyzeFlipped) {
      // White is at top
      topLabel.textContent = whiteWinning ? labelText : "";
      topLabel.style.color = "#262421";
      bottomLabel.textContent = whiteWinning ? "" : labelText;
      bottomLabel.style.color = "#f1f1f1";
    } else {
      // White is at bottom
      topLabel.textContent = whiteWinning ? "" : labelText;
      topLabel.style.color = "#f1f1f1";
      bottomLabel.textContent = whiteWinning ? labelText : "";
      bottomLabel.style.color = "#262421";
    }
  }

  function updatePlayerStrips(fen) {
    const game = state.currentGame;
    const whiteName = game ? game.white || "White" : "White";
    const blackName = game ? game.black || "Black" : "Black";
    const { board, turn } = parseFen(fen);
    const material = computeMaterial(board);

    // Find latest clocks for White and Black up to plyIndex
    let whiteClock = null;
    let blackClock = null;
    if (game && game.moves) {
      for (let i = 0; i < state.plyIndex && i < game.moves.length; i++) {
        const m = game.moves[i];
        if (m.clock_seconds !== null && m.clock_seconds !== undefined) {
          if (isWhiteMover(m)) whiteClock = m.clock_seconds;
          else blackClock = m.clock_seconds;
        }
      }
    }

    const topIsWhite = state.analyzeFlipped;
    const whiteAcc = game ? game.white_accuracy : null;
    const blackAcc = game ? game.black_accuracy : null;
    const sides = [
      {
        prefix: "top",
        color: topIsWhite ? "w" : "b",
        name: topIsWhite ? whiteName : blackName,
        clock: topIsWhite ? whiteClock : blackClock,
        accuracy: topIsWhite ? whiteAcc : blackAcc,
      },
      {
        prefix: "bottom",
        color: topIsWhite ? "b" : "w",
        name: topIsWhite ? blackName : whiteName,
        clock: topIsWhite ? blackClock : whiteClock,
        accuracy: topIsWhite ? blackAcc : whiteAcc,
      },
    ];

    for (const side of sides) {
      const avatar = $(`${side.prefix}-avatar`);
      const nameEl = $(`${side.prefix}-player-name`);
      const roleEl = $(`${side.prefix}-player-role`);
      const accEl = $(`${side.prefix}-player-accuracy`);
      const capturedEl = $(`${side.prefix}-captured`);
      const clockEl = $(`${side.prefix}-clock`);

      avatar.textContent = side.color === "w" ? "♔" : "♚";
      avatar.className = `avatar ${side.color === "w" ? "white-avatar" : "black-avatar"}`;
      nameEl.textContent = side.name;

      const role = resolvePlayerRole(side.name);
      if (role === "you") {
        roleEl.textContent = "YOU";
        roleEl.className = "role-badge role-you";
      } else if (role === "opp") {
        roleEl.textContent = "OPP";
        roleEl.className = "role-badge role-opp";
      } else {
        roleEl.className = "role-badge hidden";
      }

      if (accEl) {
        if (side.accuracy !== null && side.accuracy !== undefined) {
          const val = Number(side.accuracy);
          const tierCls = val < 65 ? " acc-low" : val < 80 ? " acc-mid" : "";
          accEl.textContent = `${val.toFixed(1)}%`;
          accEl.className = `accuracy-pill${tierCls}`;
        } else {
          accEl.textContent = "";
          accEl.className = "accuracy-pill hidden";
        }
      }

      const piecesHtml = material.capturedBy[side.color].join("");
      const adv = side.color === "w" ? material.whiteAdvantage : -material.whiteAdvantage;
      const advHtml = adv > 0 ? `<span class="captured-adv">+${adv}</span>` : "";
      capturedEl.innerHTML = piecesHtml + advHtml;

      clockEl.textContent = formatClock(side.clock);
      clockEl.className = "clock-box";
      if (turn === side.color) clockEl.classList.add("active-clock");
      if (side.clock !== null && side.clock !== undefined && side.clock <= 30) {
        clockEl.classList.add("low-clock");
      }
    }
  }

  function clearPvPreview() {
    if (!state.pvPreview) return;
    state.pvPreview = null;
    updateAnalyzeView();
  }

  function renderMoveInspector(move) {
    const titleEl = $("inspector-move-title");
    const pillEl = $("inspector-class-pill");
    const askCoachBtn = $("btn-ask-coach");
    const coachBoxEl = $("inspector-coach-box");
    const metricsEl = $("inspector-metrics");
    const factsEl = $("inspector-facts");
    const pvEl = $("inspector-pv");

    if (!move) {
      titleEl.textContent = "Start Position";
      pillEl.className = "class-pill hidden";
      if (askCoachBtn) askCoachBtn.classList.add("hidden");
      if (coachBoxEl) {
        coachBoxEl.innerHTML = "";
        coachBoxEl.className = "coach-explanation-box hidden";
      }
      metricsEl.innerHTML = "";
      factsEl.innerHTML =
        '<li class="muted">Use ← / → keys or click a move to inspect tactical facts.</li>';
      pvEl.innerHTML = "";
      pvEl.className = "pv-line hidden";
      return;
    }

    if (askCoachBtn) {
      askCoachBtn.classList.remove("hidden");
      askCoachBtn.disabled = false;
      askCoachBtn.textContent = "✦ Ask Coach";
    }

    const moverName = isWhiteMover(move)
      ? state.currentGame?.white || "White"
      : state.currentGame?.black || "Black";
    const role = resolvePlayerRole(moverName);
    const sideLetter = isWhiteMover(move) ? "W" : "B";
    const prefix = role === "you" ? `[YOU · ${sideLetter}]` : role === "opp" ? `[OPP · ${sideLetter}]` : `[${sideLetter === "W" ? "White" : "Black"}]`;

    titleEl.textContent = `${prefix} ${formatMoveNotation(move)}`;

    if (move.classification) {
      if (move.classification === "Book") {
        pillEl.innerHTML = `${BOOK_ICON_SVG}<span>Book</span>`;
      } else {
        pillEl.textContent = move.classification;
      }
      pillEl.className = `class-pill ${classificationClass(move.classification)}`;
    } else {
      pillEl.textContent = "";
      pillEl.className = "class-pill hidden";
    }

    const whiteEval = toWhitePovEval(move);
    const chips = [
      `<span>Eval <strong>${escapeHtml(formatWhitePovEval(whiteEval))}</strong></span>`,
    ];
    if (move.win_prob_loss !== null && move.win_prob_loss !== undefined) {
      chips.push(`<span>ΔE <strong>-${(move.win_prob_loss * 100).toFixed(1)}%</strong></span>`);
    }
    if (move.best_move) {
      chips.push(`<span>Best <strong>${escapeHtml(move.best_move)}</strong></span>`);
    }
    if (move.time_pressure !== null && move.time_pressure !== undefined) {
      chips.push(`<span>P<sub>t</sub> <strong>${Number(move.time_pressure).toFixed(2)}</strong></span>`);
    }
    if (move.positional_entropy !== null && move.positional_entropy !== undefined) {
      chips.push(`<span>H <strong>${Number(move.positional_entropy).toFixed(2)}</strong></span>`);
    }
    if (move.time_anomaly) {
      chips.push(`<span>Pace <strong>${escapeHtml(move.time_anomaly)}</strong></span>`);
    }
    metricsEl.innerHTML = chips.map((c) => `<span class="metric-chip">${c}</span>`).join("");

    if (move.tactical_facts && move.tactical_facts.length > 0) {
      factsEl.innerHTML = move.tactical_facts
        .map((fact) => `<li>${escapeHtml(fact)}</li>`)
        .join("");
    } else {
      factsEl.innerHTML = '<li class="muted">No tactical alerts flagged on this ply.</li>';
    }

    const pvSteps = Array.isArray(move.pv_steps) ? move.pv_steps : [];
    if (pvSteps.length > 0) {
      const pvLabel = move.pv_kind === "best" ? "Best PV:" : "PV:";
      pvEl.innerHTML = `<span class="pv-label">${pvLabel}</span>`;
      pvSteps.slice(0, 8).forEach((step, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `pv-chip${state.pvPreview && state.pvPreview.stepIdx === idx ? " active" : ""}`;
        btn.textContent = step.san;
        btn.title = `Preview ${step.san} on board`;
        btn.addEventListener("click", () => {
          const lineSoFar = pvSteps
            .slice(0, idx + 1)
            .map((s) => s.san)
            .join(" ");
          state.pvPreview = {
            stepIdx: idx,
            fen: step.fen,
            uci: step.uci,
            san: step.san,
            label: `Previewing PV: ${lineSoFar}`,
          };
          updateAnalyzeView();
        });
        pvEl.appendChild(btn);
      });
      pvEl.className = "pv-line";
    } else if (move.pv && move.pv.length > 0) {
      pvEl.textContent = `PV: ${move.pv.slice(0, 8).join(" ")}`;
      pvEl.className = "pv-line";
    } else {
      pvEl.innerHTML = "";
      pvEl.className = "pv-line hidden";
    }

    if (coachBoxEl) {
      const moveKey = state.currentGame ? `${state.currentGame.id}:${move.ply}` : "";
      const cachedNote = moveKey ? state.coachMoveCache[moveKey] : null;
      if (cachedNote) {
        renderMoveCoachBox(cachedNote);
      } else {
        coachBoxEl.innerHTML = "";
        coachBoxEl.className = "coach-explanation-box hidden";
      }
    }
  }

  function renderEvalEntropyChart() {
    const svg = $("eval-entropy-chart");
    const moves = state.currentGame?.moves || [];
    const W = 420;
    const H = 118;
    const padX = 8;
    const padY = 10;
    const midY = H / 2;

    if (moves.length === 0) {
      svg.innerHTML = `<text x="${W / 2}" y="${midY + 4}" text-anchor="middle" fill="#908d88" font-size="11">No engine evaluation data</text>`;
      return;
    }

    const maxX = Math.max(1, moves.length);
    const xForPly = (plyIdx) => padX + (plyIdx / maxX) * (W - padX * 2);

    // Eval points (White POV, clamped to [-700, 700] cp)
    const evalPts = [{ x: xForPly(0), y: midY }];
    const entropyPts = [];
    const maxEntropy = Math.log(5); // ~1.609

    const markers = [];
    moves.forEach((m, idx) => {
      const x = xForPly(idx + 1);
      const ev = toWhitePovEval(m);
      let clamped = 0;
      if (ev.mate !== null && ev.mate !== undefined) {
        clamped = ev.mate >= 0 ? 700 : -700;
      } else {
        clamped = Math.max(-700, Math.min(700, ev.cp || 0));
      }
      const yEval = midY - (clamped / 700) * (H / 2 - padY);
      evalPts.push({ x, y: yEval });

      if (m.positional_entropy !== null && m.positional_entropy !== undefined) {
        const normH = Math.max(0, Math.min(1, Number(m.positional_entropy) / maxEntropy));
        const yH = H - padY - normH * (H - padY * 2);
        entropyPts.push({ x, y: yH });
      }

      if (m.classification === "Blunder" || m.classification === "Mistake") {
        markers.push(
          `<circle cx="${x.toFixed(1)}" cy="${yEval.toFixed(1)}" r="3.2" fill="${classificationColor(m.classification)}" />`
        );
      }
    });

    const evalLine = evalPts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
    const areaPath =
      `M ${evalPts[0].x.toFixed(1)},${midY} ` +
      evalPts.map((p) => `L ${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ") +
      ` L ${evalPts[evalPts.length - 1].x.toFixed(1)},${midY} Z`;

    const entropyPolyline =
      entropyPts.length > 1
        ? `<polyline fill="none" stroke="#5c9ce6" stroke-width="1.6" stroke-opacity="0.85" points="${entropyPts
            .map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`)
            .join(" ")}" />`
        : "";

    let theoryMarker = "";
    const outOfBookPly = state.currentGame?.out_of_book_ply;
    if (typeof outOfBookPly === "number" && outOfBookPly > 1 && outOfBookPly <= moves.length) {
      const theoryX = xForPly(outOfBookPly - 0.5);
      const labelAnchor = theoryX > W - 44 ? "end" : "start";
      const labelX = labelAnchor === "end" ? theoryX - 3 : theoryX + 3;
      theoryMarker = `
        <line x1="${theoryX.toFixed(1)}" y1="4" x2="${theoryX.toFixed(1)}" y2="${H - 4}"
              stroke="#c89b6e" stroke-dasharray="2.5 2.5" stroke-width="1.2" stroke-opacity="0.75" />
        <text x="${labelX.toFixed(1)}" y="11" text-anchor="${labelAnchor}" fill="#c89b6e"
              font-size="8.5" font-weight="700" opacity="0.9">Book</text>
      `;
    }

    const cursorX = xForPly(state.plyIndex);
    svg.innerHTML = `
      <line x1="${padX}" y1="${midY}" x2="${W - padX}" y2="${midY}" stroke="#44413c" stroke-dasharray="3 3" stroke-width="1" />
      <path d="${areaPath}" fill="rgba(235, 233, 229, 0.14)" />
      ${theoryMarker}
      <polyline fill="none" stroke="#e8e6e3" stroke-width="1.8" points="${evalLine}" />
      ${entropyPolyline}
      ${markers.join("")}
      <line x1="${cursorX.toFixed(1)}" y1="2" x2="${cursorX.toFixed(1)}" y2="${H - 2}" stroke="#81b64c" stroke-width="1.6" />
    `;
  }

  function isMistakeMove(move) {
    if (!move) return false;
    if (["Blunder", "Mistake", "Inaccuracy"].includes(move.classification)) {
      return true;
    }
    return move.win_prob_loss !== null && move.win_prob_loss !== undefined && move.win_prob_loss >= 0.08;
  }

  function isTargetUserMistake(move) {
    if (!isMistakeMove(move)) return false;
    const game = state.currentGame;
    if (!game) return false;
    const userLower = state.username.trim().toLowerCase();
    const whiteLower = (game.white || "").trim().toLowerCase();
    const blackLower = (game.black || "").trim().toLowerCase();
    if (userLower && (userLower === whiteLower || userLower === blackLower)) {
      const moverLower = isWhiteMover(move) ? whiteLower : blackLower;
      return moverLower === userLower;
    }
    return true;
  }

  function jumpToNextMistake() {
    const moves = state.currentGame?.moves || [];
    if (moves.length === 0) return;
    const mistakePlies = [];
    moves.forEach((m, idx) => {
      if (isTargetUserMistake(m)) {
        mistakePlies.push(idx + 1);
      }
    });
    if (mistakePlies.length === 0) return;
    const next = mistakePlies.find((p) => p > state.plyIndex) ?? mistakePlies[0];
    setPly(next);
  }

  function setMovesFilter(mode) {
    state.movesFilter = mode === "mistakes" ? "mistakes" : "all";
    $("btn-filter-all")?.classList.toggle("active", state.movesFilter === "all");
    $("btn-filter-mistakes")?.classList.toggle("active", state.movesFilter === "mistakes");
    renderMovesList();
  }

  function renderMovesList() {
    const listEl = $("moves-list");
    const countEl = $("moves-count-label");
    const moves = state.currentGame?.moves || [];

    if (moves.length === 0) {
      countEl.textContent = "0 plies";
      listEl.innerHTML = '<div class="empty-state">No analyzed moves stored for this game.</div>';
      return;
    }

    const entries = moves
      .map((m, idx) => ({ move: m, plyIdx: idx + 1 }))
      .filter((entry) =>
        state.movesFilter === "mistakes" ? isTargetUserMistake(entry.move) : true
      );

    countEl.textContent =
      state.movesFilter === "mistakes"
        ? `${entries.length} mistakes / ${moves.length} plies`
        : `${moves.length} plies`;

    if (entries.length === 0) {
      listEl.innerHTML =
        '<div class="empty-state">No mistakes found for this filter.</div>';
      return;
    }

    const frag = document.createDocumentFragment();
    entries.forEach(({ move: m, plyIdx }) => {
      const whiteMove = isWhiteMover(m);
      const moverName = whiteMove ? state.currentGame.white : state.currentGame.black;
      const role = resolvePlayerRole(moverName);

      let badgeText = whiteMove ? "W" : "B";
      let badgeCls = whiteMove ? "white-tag" : "black-tag";
      if (role === "you") {
        badgeText = "YOU";
        badgeCls = "you";
      } else if (role === "opp") {
        badgeText = "OPP";
        badgeCls = "opp";
      }

      const row = document.createElement("div");
      row.className = `move-row${state.plyIndex === plyIdx ? " active" : ""}`;
      row.dataset.plyIndex = String(plyIdx);

      const dotColor = classificationColor(m.classification);
      const lossText =
        m.win_prob_loss !== null && m.win_prob_loss !== undefined && m.win_prob_loss >= 0.03
          ? `-${(m.win_prob_loss * 100).toFixed(0)}%`
          : "";
      const indicatorHtml =
        m.classification === "Book"
          ? `<span class="move-book-badge" title="Book (Opening Theory)">${BOOK_ICON_SVG}<span>Book</span></span>`
          : `<span class="move-dot" style="background:${dotColor}" title="${escapeHtml(m.classification || "")}"></span>`;

      row.innerHTML = `
        <span class="move-badge ${badgeCls}">${badgeText}</span>
        <span class="move-san-text">${escapeHtml(formatMoveNotation(m))}</span>
        <span class="move-loss">${escapeHtml(lossText)}</span>
        ${indicatorHtml}
      `;
      row.addEventListener("click", () => setPly(plyIdx));
      frag.appendChild(row);
    });

    listEl.innerHTML = "";
    listEl.appendChild(frag);
  }

  function updateAnalyzeView() {
    const game = state.currentGame;
    const moves = game?.moves || [];
    const currentMove = state.plyIndex > 0 ? moves[state.plyIndex - 1] : null;
    const baseFen = currentMove
      ? currentMove.fen_after
      : moves.length > 0 && moves[0].fen_before
      ? moves[0].fen_before
      : START_FEN;

    const preview = state.pvPreview;
    const fen = preview ? preview.fen : baseFen;
    const lastMoveUci = preview ? preview.uci : currentMove ? currentMove.uci : null;

    const bannerEl = $("pv-preview-banner");
    if (bannerEl) {
      if (preview) {
        $("pv-preview-label").textContent = preview.label;
        bannerEl.classList.remove("hidden");
      } else {
        bannerEl.classList.add("hidden");
      }
    }

    renderBoard($("analyze-board"), fen, {
      flipped: state.analyzeFlipped,
      lastMoveUci,
    });

    const arrows = [];
    if (state.showArrows) {
      if (preview && preview.uci) {
        arrows.push({ uci: preview.uci, color: "#5c9ce6", opacity: 0.9 });
      } else if (currentMove) {
        if (currentMove.best_move_uci && currentMove.best_move_uci !== currentMove.uci) {
          arrows.push({ uci: currentMove.uci, color: "#ffa459", opacity: 0.72 });
          arrows.push({ uci: currentMove.best_move_uci, color: "#81b64c", opacity: 0.9 });
        } else if (currentMove.uci) {
          arrows.push({ uci: currentMove.uci, color: "#81b64c", opacity: 0.8 });
        }
      }
    }
    renderArrows($("analyze-arrows"), arrows, state.analyzeFlipped);

    updateEvalBar(toWhitePovEval(currentMove));
    updatePlayerStrips(fen);
    renderMoveInspector(currentMove);
    renderEvalEntropyChart();

    // Update active row highlight in moves list
    const listEl = $("moves-list");
    listEl.querySelectorAll(".move-row.active").forEach((el) => el.classList.remove("active"));
    if (state.plyIndex > 0) {
      const activeRow = listEl.querySelector(`.move-row[data-ply-index="${state.plyIndex}"]`);
      if (activeRow) {
        activeRow.classList.add("active");
        activeRow.scrollIntoView({ block: "nearest" });
      }
    }
  }

  function setPly(idx) {
    const maxPly = state.currentGame?.moves?.length || 0;
    state.pvPreview = null;
    state.plyIndex = Math.max(0, Math.min(maxPly, idx));
    updateAnalyzeView();
  }

  function hasActiveGameFilters() {
    const f = state.gameFilters;
    return Boolean(f.outcome || f.timeClass || f.dateFrom || f.dateTo);
  }

  function setGameOutcomeFilter(outcome) {
    state.gameFilters.outcome = outcome || "";
    document.querySelectorAll("#outcome-filter-group .filter-pill").forEach((btn) => {
      btn.classList.toggle("active", (btn.dataset.outcome || "") === state.gameFilters.outcome);
    });
    loadGamesList();
  }

  function clearGameFilters() {
    state.gameFilters = { outcome: "", timeClass: "", dateFrom: "", dateTo: "" };
    document.querySelectorAll("#outcome-filter-group .filter-pill").forEach((btn) => {
      btn.classList.toggle("active", (btn.dataset.outcome || "") === "");
    });
    const tcEl = $("filter-time-class");
    if (tcEl) tcEl.value = "";
    const fromEl = $("filter-date-from");
    if (fromEl) fromEl.value = "";
    const toEl = $("filter-date-to");
    if (toEl) toEl.value = "";
    loadGamesList();
  }

  async function loadGamesList() {
    const select = $("game-select");
    const countLabel = $("games-count-label");
    select.innerHTML = '<option value="">Loading games...</option>';
    try {
      const params = new URLSearchParams();
      if (state.username.trim()) {
        params.set("username", state.username.trim());
      }
      if (state.gameFilters.outcome) {
        params.set("outcome", state.gameFilters.outcome);
      }
      if (state.gameFilters.timeClass) {
        params.set("time_class", state.gameFilters.timeClass);
      }
      if (state.gameFilters.dateFrom) {
        params.set("date_from", state.gameFilters.dateFrom);
      }
      if (state.gameFilters.dateTo) {
        params.set("date_to", state.gameFilters.dateTo);
      }
      const qs = params.toString();
      const data = await apiJson(`/api/games${qs ? `?${qs}` : ""}`);
      state.games = data.games || [];
      const totalCount = Number(data.total_count ?? state.games.length);
      const matchedCount = Number(data.matched_count ?? state.games.length);
      state.gamesTotalCount = totalCount;

      if (!state.username && data.default_username) {
        state.username = data.default_username;
        $("global-username").value = state.username;
      }

      if (countLabel) {
        countLabel.textContent = hasActiveGameFilters()
          ? `${matchedCount} / ${totalCount} matching`
          : `${totalCount} ${totalCount === 1 ? "game" : "games"}`;
      }

      if (state.games.length === 0) {
        const filtered = hasActiveGameFilters() && totalCount > 0;
        select.innerHTML = filtered
          ? '<option value="">No games match current filters</option>'
          : '<option value="">No games stored in SQLite</option>';
        $("game-meta-bar").innerHTML = filtered
          ? '<span class="muted">No games match the selected outcome, speed, or date filters.</span>'
          : '<span class="muted">Run <code>chess-bot analyze</code> or click <strong>Sync Games</strong> to populate the database.</span>';
        state.currentGame = null;
        state.plyIndex = 0;
        state.pvPreview = null;
        renderMovesList();
        updateAnalyzeView();
        return;
      }

      select.innerHTML = state.games
        .map((g) => {
          const tc = g.time_class ? ` [${g.time_class}]` : "";
          const opening = g.eco ? ` · ${g.eco}` : "";
          const label = `${g.date || "????"}${tc} · ${g.white} vs ${g.black} (${g.result})${opening}`;
          return `<option value="${escapeHtml(g.id)}">${escapeHtml(label)}</option>`;
        })
        .join("");

      const currentId = state.currentGame?.id;
      const keepCurrent = state.games.some((g) => g.id === currentId);
      const nextId = keepCurrent ? currentId : state.games[0].id;
      select.value = nextId;
      if (!keepCurrent || !state.currentGame) {
        await loadGameDetail(nextId);
      }
    } catch (err) {
      select.innerHTML = '<option value="">Error loading games</option>';
      $("game-meta-bar").innerHTML = `<span class="muted">${escapeHtml(err.message)}</span>`;
    }
  }

  async function loadGameDetail(gameId) {
    if (!gameId) return;
    try {
      const game = await apiJson(`/api/games/${encodeURIComponent(gameId)}`);
      state.currentGame = game;
      state.plyIndex = 0;
      state.pvPreview = null;

      if (!state.manualFlip && state.username.trim()) {
        const userLower = state.username.trim().toLowerCase();
        if ((game.black || "").toLowerCase() === userLower && (game.white || "").toLowerCase() !== userLower) {
          state.analyzeFlipped = true;
        } else {
          state.analyzeFlipped = false;
        }
      }

      const metaChips = [];
      if (game.eco || game.opening_name) {
        metaChips.push(
          `<span class="meta-chip">${escapeHtml([game.eco, game.opening_name].filter(Boolean).join(" · "))}</span>`
        );
      }
      if (game.out_of_book_ply) {
        metaChips.push(`<span class="meta-chip">Out of book: ply ${game.out_of_book_ply}</span>`);
      }
      if (game.time_control) {
        metaChips.push(`<span class="meta-chip">TC ${escapeHtml(game.time_control)}</span>`);
      }
      metaChips.push(`<span class="meta-chip">Result ${escapeHtml(game.result || "*")}</span>`);
      $("game-meta-bar").innerHTML = metaChips.join("");

      $("explorer-content").innerHTML =
        '<span class="muted small">Click Inspect to detect theory deviation and load GM model games (cached in SQLite).</span>';

      renderMovesList();
      updateAnalyzeView();
    } catch (err) {
      $("game-meta-bar").innerHTML = `<span class="muted">Failed to load game: ${escapeHtml(err.message)}</span>`;
    }
  }

  async function loadOpeningExplorer() {
    const content = $("explorer-content");
    if (!state.currentGame) {
      content.innerHTML = '<span class="muted small">Select a game first.</span>';
      return;
    }
    const source = $("explorer-source").value || "masters";
    content.innerHTML = '<span class="muted small">Querying Opening Explorer...</span>';
    try {
      const data = await apiJson(
        `/api/games/${encodeURIComponent(state.currentGame.id)}/explore?source=${encodeURIComponent(source)}`
      );

      if (data.offline) {
        content.innerHTML = `
          <div class="feedback-banner info">
            Offline fallback: ${escapeHtml(data.error || "Explorer unavailable")}.
            ${data.opening_name ? `<br/>Stored ECO: ${escapeHtml(data.opening_eco || "")} ${escapeHtml(data.opening_name)}` : ""}
          </div>
        `;
        return;
      }

      const parts = [];
      const openingTitle = [data.opening_eco, data.opening_name].filter(Boolean).join(" · ");
      if (openingTitle) {
        parts.push(`<div><strong>${escapeHtml(openingTitle)}</strong> (${Number(data.total_book_games || 0).toLocaleString()} book games)</div>`);
      }

      if (data.in_book) {
        parts.push(`<div class="muted">Game stayed in established ${escapeHtml(source)} theory through ply ${data.last_book_ply}.</div>`);
      } else if (data.deviation_ply) {
        parts.push(
          `<div>Left theory at <strong>ply ${data.deviation_ply} (${escapeHtml(data.deviated_move_san || "?")})</strong>.</div>`
        );
      } else if (data.error) {
        parts.push(`<div class="muted">${escapeHtml(data.error)}</div>`);
      }

      if (data.recommended_moves && data.recommended_moves.length > 0) {
        const rows = data.recommended_moves
          .slice(0, 5)
          .map(
            (m) => `
              <tr>
                <td><strong>${escapeHtml(m.san)}</strong></td>
                <td>${Number(m.total_games || 0).toLocaleString()}</td>
                <td>${(m.win_rate * 100).toFixed(0)}% / ${(m.draw_rate * 100).toFixed(0)}% / ${(m.loss_rate * 100).toFixed(0)}%</td>
              </tr>
            `
          )
          .join("");
        parts.push(`
          <table class="explorer-table">
            <thead><tr><th>Book Move</th><th>Games</th><th>W / D / B</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        `);
      }

      if (data.top_games && data.top_games.length > 0) {
        const links = data.top_games
          .slice(0, 4)
          .map((g) => {
            const yr = g.year ? ` (${g.year})` : "";
            return `<li><a class="explorer-link" href="${escapeHtml(g.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(g.white)} vs ${escapeHtml(g.black)}${yr}</a></li>`;
          })
          .join("");
        parts.push(`<div><div class="muted small">GM Model Games</div><ul class="facts-list">${links}</ul></div>`);
      }

      content.innerHTML = parts.join("") || '<span class="muted small">No explorer data returned.</span>';
    } catch (err) {
      content.innerHTML = `<div class="feedback-banner err">${escapeHtml(err.message)}</div>`;
    }
  }

  /* ==================== TRAIN (SM-2) TAB ==================== */
  function currentTrainCard() {
    if (!state.trainCards || state.trainIndex >= state.trainCards.length) return null;
    return state.trainCards[state.trainIndex];
  }

  function updateTrainStatsUI(stats) {
    if (!stats) return;
    $("stat-due").textContent = String(stats.due_cards ?? 0);
    $("stat-total").textContent = String(stats.total_cards ?? 0);
    $("stat-mastered").textContent = String(stats.mastered_cards ?? 0);
    $("stat-ef").textContent =
      stats.avg_easiness_factor !== null && stats.avg_easiness_factor !== undefined
        ? Number(stats.avg_easiness_factor).toFixed(2)
        : "—";

    const badge = $("due-badge");
    const due = Number(stats.due_cards ?? 0);
    badge.textContent = String(due);
    badge.classList.toggle("hidden", due <= 0);
  }

  function showTrainFeedback(kind, message) {
    const el = $("train-feedback");
    if (!message) {
      el.className = "feedback-banner hidden";
      el.textContent = "";
      return;
    }
    el.className = `feedback-banner ${kind}`;
    el.textContent = message;
  }

  function formatEvalSnapshot(snap) {
    if (!snap) return "—";
    if (snap.formatted) return snap.formatted;
    if (snap.expectation !== null && snap.expectation !== undefined) {
      return `${(Number(snap.expectation) * 100).toFixed(0)}% WDL`;
    }
    return "—";
  }

  function clearTrainPvPreview() {
    if (!state.trainPvPreview) return;
    state.trainPvPreview = null;
    renderTrainView();
  }

  function renderTrainWhyBox(card) {
    const box = $("train-why-box");
    if (!box) return;
    if (!card || (!state.trainSolved && !state.trainRevealed)) {
      box.classList.add("hidden");
      box.innerHTML = "";
      return;
    }

    const playedEval = formatEvalSnapshot(card.eval_after_played);
    const bestEval = formatEvalSnapshot(card.eval_best);
    const lossText =
      card.win_prob_loss !== null && card.win_prob_loss !== undefined
        ? `-${(Number(card.win_prob_loss) * 100).toFixed(1)}%`
        : "—";

    box.classList.remove("hidden");
    box.innerHTML = `
      <div class="why-title">Why this works</div>
      <div class="why-swing-grid">
        <div class="why-swing-item">
          <span class="why-swing-label">Played (${escapeHtml(card.played_move)})</span>
          <span class="why-swing-val bad">${escapeHtml(playedEval)}</span>
        </div>
        <div class="why-swing-item">
          <span class="why-swing-label">Best (${escapeHtml(card.best_move)})</span>
          <span class="why-swing-val good">${escapeHtml(bestEval)}</span>
        </div>
        <div class="why-swing-item">
          <span class="why-swing-label">Eval Swing (ΔE)</span>
          <span class="why-swing-val bad">${escapeHtml(lossText)}</span>
        </div>
      </div>
    `;

    const appendStepStrip = (labelText, steps, keyPrefix, bannerPrefix) => {
      if (!steps || steps.length === 0) return;
      const strip = document.createElement("div");
      strip.className = "why-pv-strip";
      const lbl = document.createElement("span");
      lbl.className = "pv-label";
      lbl.textContent = labelText;
      strip.appendChild(lbl);

      steps.slice(0, 8).forEach((step, idx) => {
        const chipKey = `${keyPrefix}:${idx}`;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `pv-chip${state.trainPvPreview?.chipKey === chipKey ? " active" : ""}`;
        btn.textContent = step.san;
        btn.title = `Preview ${step.san} on the training board`;
        btn.addEventListener("click", () => {
          if (state.trainPvPreview?.chipKey === chipKey) {
            clearTrainPvPreview();
            return;
          }
          const linePreview = steps
            .slice(0, idx + 1)
            .map((s) => s.san)
            .join(" ");
          state.trainSelectedSquare = null;
          state.trainPvPreview = {
            fen: step.fen,
            uci: step.uci,
            label: `${bannerPrefix}: ${linePreview}`,
            chipKey,
          };
          renderTrainView();
        });
        strip.appendChild(btn);
      });
      box.appendChild(strip);
    };

    const pvSteps = card.pv_steps || [];
    if (pvSteps.length > 0 && card.pv_kind === "best") {
      appendStepStrip("Best line:", pvSteps, "pv", "Best line");
    } else if (pvSteps.length > 0) {
      if (card.best_step) {
        appendStepStrip("Best move:", [card.best_step], "best", "Best move");
      }
      appendStepStrip(`Refutation of ${card.played_move}:`, pvSteps, "pv", `After ${card.played_move}`);
    } else if (card.best_step) {
      appendStepStrip("Best move:", [card.best_step], "best", "Best move");
    } else if (card.pv && card.pv.length > 0) {
      const strip = document.createElement("div");
      strip.className = "why-pv-strip muted small";
      strip.textContent = `PV: ${card.pv.slice(0, 8).join(" ")}`;
      box.appendChild(strip);
    }
  }

  function renderTrainView() {
    const card = currentTrainCard();
    const sm2Buttons = document.querySelectorAll("#sm2-buttons .sm2-btn");
    const pvBanner = $("train-pv-banner");

    if (!card) {
      $("train-prompt-title").textContent = "All caught up!";
      $("train-card-subtitle").textContent = "No SM-2 puzzle cards are due right now.";
      $("train-card-id").textContent = "No due puzzles";
      $("train-class-pill").className = "class-pill hidden";
      $("train-context").innerHTML =
        '<p class="muted">Run <code>uv run python -m chess_bot.cli train sync</code> or click <strong>Sync Games</strong> to extract puzzles from analyzed blunders.</p>';
      $("train-move-input").value = "";
      $("train-move-input").disabled = true;
      $("btn-train-check").disabled = true;
      $("btn-train-reveal").disabled = true;
      sm2Buttons.forEach((b) => (b.disabled = true));
      if (pvBanner) pvBanner.classList.add("hidden");
      renderTrainWhyBox(null);
      showTrainFeedback(null, "");
      renderBoard($("train-board"), START_FEN, { flipped: state.trainFlipped });
      renderArrows($("train-arrows"), [], state.trainFlipped);
      return;
    }

    const { turn } = parseFen(card.fen);
    const sideLabel = turn === "w" ? "White" : "Black";
    $("train-side-avatar").textContent = turn === "w" ? "♔" : "♚";
    $("train-side-avatar").className = `avatar ${turn === "w" ? "white-avatar" : "black-avatar"}`;
    $("train-prompt-title").textContent = `${sideLabel} to move — find the best move`;
    $("train-card-subtitle").textContent = `Card ${state.trainIndex + 1} of ${state.trainCards.length} · Interval ${card.interval_days}d · EF ${Number(card.easiness_factor).toFixed(2)}`;
    $("train-card-id").textContent = `Ply ${card.ply} Blunder Recovery`;

    if (card.classification) {
      $("train-class-pill").textContent = card.classification;
      $("train-class-pill").className = `class-pill ${classificationClass(card.classification)}`;
    } else {
      $("train-class-pill").className = "class-pill hidden";
    }

    const factsHtml =
      card.tactical_facts && card.tactical_facts.length > 0
        ? `<ul class="facts-list">${card.tactical_facts.map((f) => `<li>${escapeHtml(f)}</li>`).join("")}</ul>`
        : '<div class="muted small">Avoid repeating the in-game error.</div>';

    $("train-context").innerHTML = `
      <div>In game you played <strong>${escapeHtml(card.played_move)}</strong> (${escapeHtml(card.classification || "Mistake")}).</div>
      ${factsHtml}
    `;

    $("train-move-input").disabled = false;
    $("btn-train-check").disabled = false;
    $("btn-train-reveal").disabled = false;
    sm2Buttons.forEach((b) => (b.disabled = false));

    if (state.trainPvPreview) {
      if (pvBanner) {
        pvBanner.classList.remove("hidden");
        $("train-pv-label").textContent = state.trainPvPreview.label;
      }
      renderBoard($("train-board"), state.trainPvPreview.fen, {
        flipped: state.trainFlipped,
      });
      const previewArrows = state.trainPvPreview.uci
        ? [{ uci: state.trainPvPreview.uci, color: "#5c9ce6", opacity: 0.92 }]
        : [];
      renderArrows($("train-arrows"), previewArrows, state.trainFlipped);
    } else {
      if (pvBanner) pvBanner.classList.add("hidden");
      renderBoard($("train-board"), card.fen, {
        flipped: state.trainFlipped,
        selectedSquare: state.trainSelectedSquare,
        onSquareClick: handleTrainSquareClick,
      });
      renderArrows($("train-arrows"), state.trainLastArrows, state.trainFlipped);
    }

    renderTrainWhyBox(card);
  }

  function handleTrainSquareClick(sq, piece) {
    const card = currentTrainCard();
    if (!card || state.trainPvPreview) return;
    const { board, turn } = parseFen(card.fen);
    const pieceIsOwn =
      piece && ((turn === "w" && piece === piece.toUpperCase()) || (turn === "b" && piece === piece.toLowerCase()));

    if (!state.trainSelectedSquare) {
      if (pieceIsOwn) {
        state.trainSelectedSquare = sq;
        renderTrainView();
      }
      return;
    }

    if (state.trainSelectedSquare === sq) {
      state.trainSelectedSquare = null;
      renderTrainView();
      return;
    }

    // Re-select another own piece
    if (pieceIsOwn) {
      state.trainSelectedSquare = sq;
      renderTrainView();
      return;
    }

    const fromSq = state.trainSelectedSquare;
    const movingPiece = board[fromSq];
    let promo = "";
    if (movingPiece && movingPiece.toLowerCase() === "p" && (sq[1] === "8" || sq[1] === "1")) {
      promo = "q";
    }
    const candidateUci = `${fromSq}${sq}${promo}`;
    state.trainSelectedSquare = null;
    $("train-move-input").value = candidateUci;
    submitTrainCheck(candidateUci);
  }

  async function submitTrainCheck(rawMove) {
    const card = currentTrainCard();
    const move = (rawMove ?? $("train-move-input").value).trim();
    if (!card || !move) return;

    try {
      const res = await apiJson(`/api/train/${encodeURIComponent(card.card_id)}/check`, {
        method: "POST",
        body: JSON.stringify({ move }),
      });

      if (res.correct) {
        state.trainSolved = true;
        state.trainPvPreview = null;
        state.trainLastArrows = res.best_move_uci
          ? [{ uci: res.best_move_uci, color: "#81b64c", opacity: 0.92 }]
          : [];
        showTrainFeedback("ok", `Correct! Best move is ${res.best_move}. Now rate recall quality (0–5).`);
      } else {
        const candidateArrow = move.length >= 4 && /^[a-h][1-8][a-h][1-8]/.test(move)
          ? [{ uci: move.slice(0, 4), color: "#fa412d", opacity: 0.8 }]
          : [];
        state.trainLastArrows = candidateArrow;
        showTrainFeedback("err", `Not quite (${res.move}). Try again or click Reveal.`);
      }
      renderTrainView();
    } catch (err) {
      showTrainFeedback("err", err.message);
    }
  }

  function revealTrainSolution() {
    const card = currentTrainCard();
    if (!card) return;
    state.trainRevealed = true;
    state.trainPvPreview = null;
    state.trainLastArrows = [];
    if (card.played_move_uci) {
      state.trainLastArrows.push({ uci: card.played_move_uci, color: "#ffa459", opacity: 0.65 });
    }
    if (card.best_move_uci) {
      state.trainLastArrows.push({ uci: card.best_move_uci, color: "#81b64c", opacity: 0.92 });
    }
    const pvText = card.pv && card.pv.length > 0 ? ` · Line: ${card.pv.slice(0, 5).join(" ")}` : "";
    showTrainFeedback("info", `Solution: ${card.best_move} (${card.best_move_uci})${pvText}`);
    renderTrainView();
  }

  async function submitTrainReview(quality) {
    const card = currentTrainCard();
    if (!card) return;
    try {
      const res = await apiJson(`/api/train/${encodeURIComponent(card.card_id)}/review`, {
        method: "POST",
        body: JSON.stringify({ quality: Number(quality) }),
      });
      updateTrainStatsUI(res.stats);
      state.trainCards.splice(state.trainIndex, 1);
      if (state.trainIndex >= state.trainCards.length) {
        state.trainIndex = 0;
      }
      state.trainSelectedSquare = null;
      state.trainSolved = false;
      state.trainRevealed = false;
      state.trainPvPreview = null;
      state.trainLastArrows = [];
      $("train-move-input").value = "";

      const nextCard = currentTrainCard();
      if (nextCard) {
        state.trainFlipped = parseFen(nextCard.fen).turn === "b";
        showTrainFeedback("info", `Saved SM-2 review (next interval: ${res.card.interval_days}d).`);
      } else {
        showTrainFeedback("ok", "Session complete! All due cards reviewed.");
      }
      renderTrainView();
    } catch (err) {
      showTrainFeedback("err", err.message);
    }
  }

  async function loadTrainDue() {
    try {
      const data = await apiJson("/api/train/due");
      state.trainCards = data.cards || [];
      state.trainStats = data.stats || null;
      state.trainIndex = 0;
      state.trainSelectedSquare = null;
      state.trainSolved = false;
      state.trainRevealed = false;
      state.trainPvPreview = null;
      state.trainLastArrows = [];
      updateTrainStatsUI(state.trainStats);

      const first = currentTrainCard();
      if (first) {
        state.trainFlipped = parseFen(first.fen).turn === "b";
      }
      showTrainFeedback(null, "");
      renderTrainView();
    } catch (err) {
      showTrainFeedback("err", `Failed to load puzzles: ${err.message}`);
    }
  }

  /* ==================== PROFILE TAB ==================== */
  function renderProfile(data) {
    $("profile-title").textContent = data.player
      ? `Statistical Profile · ${data.player}`
      : "Statistical User Profile (All Players)";
    $("profile-subtitle").textContent = `${data.games_analyzed || 0} analyzed games in SQLite`;

    // 1. Tilt status
    const tilt = data.tilt || {};
    const tiltPill = tilt.is_tilting
      ? '<span class="status-pill status-tilting">TILT / FATIGUE DETECTED</span>'
      : '<span class="status-pill status-steady">STEADY COMPOSURE</span>';
    const pct = (v) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(1)}%`);

    $("profile-tilt-body").innerHTML = `
      ${tiltPill}
      <div class="inspector-metrics">
        <span class="metric-chip">After Loss Win <strong>${pct(tilt.after_loss_win_rate)}</strong></span>
        <span class="metric-chip">After Win Win <strong>${pct(tilt.after_win_win_rate)}</strong></span>
        <span class="metric-chip">After Loss Blunder <strong>${pct(tilt.after_loss_blunder_rate)}</strong></span>
        <span class="metric-chip">Short-Rest Losses <strong>${tilt.short_rest_after_loss_games ?? 0}</strong></span>
        <span class="metric-chip">Tilt Streaks <strong>${(tilt.tilt_streaks || []).length}</strong></span>
      </div>
    `;

    // 2. Panic thresholds
    const panicEntries = Object.entries(data.panic_thresholds || {});
    if (panicEntries.length === 0) {
      $("profile-panic-body").innerHTML =
        '<div class="muted small">Not enough timed moves yet to fit logistic panic curves.</div>';
    } else {
      const rows = panicEntries
        .map(([tc, reg]) => {
          const thresh =
            reg.panic_threshold_seconds !== null && reg.panic_threshold_seconds !== undefined
              ? `${Number(reg.panic_threshold_seconds).toFixed(1)}s`
              : "Stable";
          return `
            <tr>
              <td><strong>${escapeHtml(tc)}</strong></td>
              <td>${escapeHtml(thresh)}</td>
              <td>${reg.blunder_count}/${reg.sample_size}</td>
            </tr>
          `;
        })
        .join("");
      $("profile-panic-body").innerHTML = `
        <table class="explorer-table">
          <thead><tr><th>Time Class</th><th>Panic Threshold</th><th>Blunders / N</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    }

    // 3. Bayesian phase skills
    const skillEntries = Object.entries(data.phase_skills || {});
    if (skillEntries.length === 0) {
      $("profile-skills-body").innerHTML =
        '<div class="muted small">No phase skill data available yet.</div>';
    } else {
      $("profile-skills-body").innerHTML = skillEntries
        .map(([tc, phases]) => {
          const phaseRows = ["opening", "middlegame", "endgame"]
            .filter((p) => phases[p])
            .map((p) => {
              const est = phases[p];
              const clampedLow = Math.max(0, Math.min(100, est.ci_lower * 100));
              const clampedHigh = Math.max(clampedLow, Math.min(100, est.ci_upper * 100));
              const clampedMean = Math.max(0, Math.min(100, est.posterior_mean * 100));
              const widthPct = Math.max(2, clampedHigh - clampedLow);
              return `
                <div class="skill-bar-row">
                  <span>${escapeHtml(p[0].toUpperCase() + p.slice(1))}</span>
                  <div class="skill-track">
                    <div class="skill-ci" style="left:${clampedLow.toFixed(1)}%;width:${widthPct.toFixed(1)}%"></div>
                    <div class="skill-mean-dot" style="left:${clampedMean.toFixed(1)}%"></div>
                  </div>
                  <span class="muted small">${clampedMean.toFixed(1)}% [${clampedLow.toFixed(0)}–${clampedHigh.toFixed(0)}%] (n=${est.sample_size})</span>
                </div>
              `;
            })
            .join("");
          return `<div class="skill-tc-group"><div class="skill-tc-title">${escapeHtml(tc)}</div>${phaseRows}</div>`;
        })
        .join("");
    }

    // 4. Opening leaks
    const openingLeaks = data.top_opening_leaks || [];
    if (openingLeaks.length === 0) {
      $("profile-opening-leaks").innerHTML = '<div class="muted small">No opening leaks recorded.</div>';
    } else {
      $("profile-opening-leaks").innerHTML = `
        <table class="explorer-table">
          <thead><tr><th>Opening</th><th>Games</th><th>Total ΔE</th><th>Avg/Game</th></tr></thead>
          <tbody>
            ${openingLeaks
              .map(
                (l) => `
                <tr>
                  <td><strong>${escapeHtml(l.eco)}</strong> ${escapeHtml(l.opening_name)}</td>
                  <td>${l.games}</td>
                  <td>${Number(l.total_eval_loss).toFixed(2)}</td>
                  <td>${Number(l.avg_eval_loss_per_game).toFixed(2)}</td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>
      `;
    }

    // 5. Tactical leaks
    const tactLeaks = data.top_tactical_leaks || [];
    if (tactLeaks.length === 0) {
      $("profile-tactical-leaks").innerHTML = '<div class="muted small">No tactical motif leaks recorded.</div>';
    } else {
      $("profile-tactical-leaks").innerHTML = `
        <table class="explorer-table">
          <thead><tr><th>Motif</th><th>Count</th><th>Total ΔE</th><th>Avg ΔE</th></tr></thead>
          <tbody>
            ${tactLeaks
              .map(
                (l) => `
                <tr>
                  <td><strong>${escapeHtml(l.motif)}</strong></td>
                  <td>${l.occurrences}</td>
                  <td>${Number(l.total_eval_loss).toFixed(2)}</td>
                  <td>${Number(l.avg_eval_loss).toFixed(2)}</td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>
      `;
    }

    // 6. Study recommendations
    const recs = data.study_recommendations || [];
    $("profile-recommendations").innerHTML =
      recs.length > 0
        ? recs.map((r) => `<li>${escapeHtml(r)}</li>`).join("")
        : '<li class="muted">Analyze more games to unlock targeted study recommendations.</li>';
  }

  async function loadProfile() {
    const user = state.username.trim();
    const qs = user ? `?username=${encodeURIComponent(user)}` : "";
    try {
      const data = await apiJson(`/api/profile${qs}`);
      state.profileData = data;
      renderProfile(data);
    } catch (err) {
      $("profile-tilt-body").innerHTML = `<div class="feedback-banner err">${escapeHtml(err.message)}</div>`;
    }
  }

  /* ==================== SYNC GAMES MODAL ==================== */
  function stopSyncPolling() {
    if (state.syncPollTimer) {
      window.clearTimeout(state.syncPollTimer);
      state.syncPollTimer = null;
    }
  }

  function showSyncError(message) {
    const el = $("sync-error-banner");
    if (!el) return;
    if (!message) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.classList.remove("hidden");
    el.textContent = message;
  }

  function renderSyncStatus(status) {
    const wrap = $("sync-progress-wrap");
    const fill = $("sync-progress-fill");
    const text = $("sync-status-text");
    const startBtn = $("btn-start-sync");
    if (!wrap || !fill || !text || !startBtn) return;

    const total = Number(status.total || 0);
    const completed = Number(status.completed || 0);
    const analyzed = Number(status.analyzed || 0);
    const skipped = Number(status.skipped || 0);
    const syncedCards = Number(status.synced_cards || 0);
    const prunedCards = Number(status.pruned_cards || 0);

    wrap.classList.remove("hidden");
    if (status.running) {
      const pct = total > 0 ? Math.min(100, Math.round((completed / total) * 100)) : 12;
      fill.style.width = `${pct}%`;
      text.textContent =
        total > 0
          ? `Syncing ${completed}/${total} games (analyzed ${analyzed}, cached ${skipped})...`
          : `Fetching recent games for ${status.username || "player"}...`;
      startBtn.disabled = true;
      showSyncError("");
      return;
    }

    startBtn.disabled = false;
    if (status.last_error) {
      fill.style.width = "100%";
      text.textContent = "Sync failed.";
      showSyncError(status.last_error);
      return;
    }

    fill.style.width = "100%";
    const prunedSuffix = prunedCards > 0 ? `, pruned ${prunedCards} stale` : "";
    text.textContent = `Done: ${completed}/${total} games (${analyzed} analyzed, ${skipped} cached) · +${syncedCards} SM-2 cards${prunedSuffix}.`;
    showSyncError("");
  }

  async function pollSyncStatus() {
    try {
      const status = await apiJson("/api/sync/status");
      renderSyncStatus(status);
      if (status.running) {
        state.syncPollTimer = window.setTimeout(pollSyncStatus, 750);
        return;
      }

      stopSyncPolling();
      if (!status.last_error) {
        if (!state.username.trim() && status.username) {
          state.username = status.username;
          $("global-username").value = status.username;
        }
        await loadGamesList();
        await loadTrainDue();
        if (state.activeTab === "profile") {
          await loadProfile();
        }
      }
    } catch (err) {
      stopSyncPolling();
      $("btn-start-sync").disabled = false;
      showSyncError(err.message);
    }
  }

  async function openSyncModal() {
    const modal = $("sync-modal");
    if (!modal) return;
    if (!$("sync-username").value.trim() && state.username.trim()) {
      $("sync-username").value = state.username.trim();
    }
    showSyncError("");
    modal.classList.remove("hidden");
    try {
      const status = await apiJson("/api/sync/status");
      if (status.running) {
        renderSyncStatus(status);
        stopSyncPolling();
        state.syncPollTimer = window.setTimeout(pollSyncStatus, 750);
      }
    } catch {
      // Ignore transient status fetch failure when opening modal
    }
  }

  function closeSyncModal() {
    const modal = $("sync-modal");
    if (!modal) return;
    modal.classList.add("hidden");
    stopSyncPolling();
  }

  async function startSyncGames() {
    const username = $("sync-username").value.trim();
    const limit = Math.max(1, Math.min(50, Number($("sync-limit").value) || 5));
    const depth = Math.max(1, Math.min(30, Number($("sync-depth").value) || 12));
    const multipv = Math.max(1, Math.min(10, Number($("sync-multipv").value) || 5));

    if (!username) {
      showSyncError("Please enter a Chess.com username.");
      return;
    }

    stopSyncPolling();
    showSyncError("");
    $("btn-start-sync").disabled = true;

    try {
      const status = await apiJson("/api/sync", {
        method: "POST",
        body: JSON.stringify({ username, limit, depth, multipv }),
      });
      renderSyncStatus(status);
      state.syncPollTimer = window.setTimeout(pollSyncStatus, 500);
    } catch (err) {
      $("btn-start-sync").disabled = false;
      showSyncError(err.message);
    }
  }

  /* ==================== EVENT BINDINGS ==================== */
  function bindEvents() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    $("global-username").addEventListener("input", (e) => {
      state.username = e.target.value;
      renderMovesList();
      updateAnalyzeView();
    });

    $("global-username").addEventListener("change", () => {
      if (state.gameFilters.outcome) {
        loadGamesList();
      }
      if (state.activeTab === "profile") {
        loadProfile();
      }
    });

    // Sync modal controls
    $("btn-open-sync").addEventListener("click", openSyncModal);
    $("btn-close-sync").addEventListener("click", closeSyncModal);
    $("btn-cancel-sync").addEventListener("click", closeSyncModal);
    $("btn-start-sync").addEventListener("click", startSyncGames);
    $("sync-modal").addEventListener("click", (e) => {
      if (e.target === e.currentTarget) {
        closeSyncModal();
      }
    });

    // Analyze controls & game filters
    $("btn-refresh-games").addEventListener("click", loadGamesList);
    document.querySelectorAll("#outcome-filter-group .filter-pill").forEach((btn) => {
      btn.addEventListener("click", () => setGameOutcomeFilter(btn.dataset.outcome || ""));
    });
    $("filter-time-class").addEventListener("change", (e) => {
      state.gameFilters.timeClass = e.target.value;
      loadGamesList();
    });
    $("filter-date-from").addEventListener("change", (e) => {
      state.gameFilters.dateFrom = e.target.value;
      loadGamesList();
    });
    $("filter-date-to").addEventListener("change", (e) => {
      state.gameFilters.dateTo = e.target.value;
      loadGamesList();
    });
    $("btn-clear-game-filters").addEventListener("click", clearGameFilters);

    $("game-select").addEventListener("change", (e) => {
      state.manualFlip = false;
      loadGameDetail(e.target.value);
    });

    $("btn-first").addEventListener("click", () => setPly(0));
    $("btn-prev").addEventListener("click", () => setPly(state.plyIndex - 1));
    $("btn-next").addEventListener("click", () => setPly(state.plyIndex + 1));
    $("btn-last").addEventListener("click", () => setPly(state.currentGame?.moves?.length || 0));
    $("btn-flip").addEventListener("click", () => {
      state.manualFlip = true;
      state.analyzeFlipped = !state.analyzeFlipped;
      updateAnalyzeView();
    });
    $("toggle-arrows").addEventListener("change", (e) => {
      state.showArrows = e.target.checked;
      updateAnalyzeView();
    });
    $("btn-return-game").addEventListener("click", clearPvPreview);

    $("btn-filter-all").addEventListener("click", () => setMovesFilter("all"));
    $("btn-filter-mistakes").addEventListener("click", () => setMovesFilter("mistakes"));
    $("btn-next-mistake").addEventListener("click", jumpToNextMistake);

    $("eval-entropy-chart").addEventListener("click", (e) => {
      const moves = state.currentGame?.moves || [];
      if (moves.length === 0) return;
      const rect = e.currentTarget.getBoundingClientRect();
      if (!rect.width) return;
      const svgX = ((e.clientX - rect.left) / rect.width) * 420;
      const ratio = Math.max(0, Math.min(1, (svgX - 8) / (420 - 16)));
      setPly(Math.round(ratio * moves.length));
    });

    $("btn-load-explorer").addEventListener("click", loadOpeningExplorer);

    // Train controls
    $("btn-refresh-train").addEventListener("click", loadTrainDue);
    $("btn-train-flip").addEventListener("click", () => {
      state.trainFlipped = !state.trainFlipped;
      renderTrainView();
    });
    $("btn-train-return-puzzle").addEventListener("click", clearTrainPvPreview);
    $("btn-train-check").addEventListener("click", () => submitTrainCheck());
    $("train-move-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        submitTrainCheck();
      }
    });
    $("btn-train-reveal").addEventListener("click", revealTrainSolution);
    document.querySelectorAll("#sm2-buttons .sm2-btn").forEach((btn) => {
      btn.addEventListener("click", () => submitTrainReview(btn.dataset.quality));
    });

    // Profile controls
    $("btn-refresh-profile").addEventListener("click", loadProfile);

    // AI Coach Budget indicator & popover controls
    const budgetBtn = $("btn-coach-budget");
    if (budgetBtn) {
      budgetBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleCoachBudgetPopover();
      });
    }
    const closeBudgetBtn = $("btn-close-budget-popover");
    if (closeBudgetBtn) {
      closeBudgetBtn.addEventListener("click", () => toggleCoachBudgetPopover(false));
    }
    const budgetForm = $("coach-budget-form");
    if (budgetForm) {
      budgetForm.addEventListener("submit", saveCoachBudget);
    }
    const askCoachBtn = $("btn-ask-coach");
    if (askCoachBtn) {
      askCoachBtn.addEventListener("click", requestMoveCoachExplanation);
    }
    document.addEventListener("click", (e) => {
      if (!state.coachBudgetOpen) return;
      const wrap = $("coach-budget-wrap");
      if (wrap && !wrap.contains(e.target)) {
        toggleCoachBudgetPopover(false);
      }
    });

    // Keyboard navigation
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (state.coachBudgetOpen) {
          e.preventDefault();
          toggleCoachBudgetPopover(false);
          return;
        }
        const modal = $("sync-modal");
        if (modal && !modal.classList.contains("hidden")) {
          e.preventDefault();
          closeSyncModal();
          return;
        }
        if (state.activeTab === "analyze" && state.pvPreview) {
          e.preventDefault();
          clearPvPreview();
          return;
        }
        if (state.activeTab === "train" && state.trainPvPreview) {
          e.preventDefault();
          clearTrainPvPreview();
          return;
        }
      }

      if (state.activeTab !== "analyze") return;
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setPly(state.plyIndex - 1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setPly(state.plyIndex + 1);
      } else if (e.key === "Home") {
        e.preventDefault();
        setPly(0);
      } else if (e.key === "End") {
        e.preventDefault();
        setPly(state.currentGame?.moves?.length || 0);
      } else if (e.key === "f" || e.key === "F") {
        e.preventDefault();
        state.manualFlip = true;
        state.analyzeFlipped = !state.analyzeFlipped;
        updateAnalyzeView();
      }
    });
  }

  /* ==================== AI COACH BUDGET & MOVE EXPLANATION ==================== */
  function formatUsd(amount) {
    const val = Number(amount || 0);
    return `$${val.toFixed(2)}`;
  }

  function renderCoachBudget(syncInputs = false) {
    const data = state.coachBudget;
    if (!data) return;

    const reqToday = Number(data.requests_today || 0);
    const maxReq = Number(data.max_requests_per_day ?? 30);
    const monthCost = Number(data.monthly_cost_usd || 0);
    const maxMonth = Number(data.max_monthly_usd ?? 1.0);
    const monthTokens = Number(data.monthly_tokens || 0);
    const maxOut = Number(data.max_output_tokens ?? 600);

    const labelEl = $("coach-budget-label");
    if (labelEl) {
      labelEl.textContent = `Coach: ${reqToday}/${maxReq} · ${formatUsd(monthCost)}/${formatUsd(maxMonth)}`;
    }

    const reqRatio = maxReq === 0 ? 1 : reqToday / maxReq;
    const costRatio = maxMonth === 0 ? 1 : monthCost / maxMonth;
    const worstRatio = Math.max(reqRatio, costRatio);

    const pillBtn = $("btn-coach-budget");
    if (pillBtn) {
      pillBtn.classList.remove("budget-warn", "budget-exceeded");
      if (reqToday >= maxReq || monthCost >= maxMonth) {
        pillBtn.classList.add("budget-exceeded");
      } else if (worstRatio >= 0.8) {
        pillBtn.classList.add("budget-warn");
      }
    }

    const dailyText = $("budget-usage-daily");
    if (dailyText) dailyText.textContent = `${reqToday} / ${maxReq}`;
    const dailyBar = $("budget-bar-daily");
    if (dailyBar) {
      const pct = Math.min(100, Math.round(reqRatio * 100));
      dailyBar.style.width = `${pct}%`;
      dailyBar.className = `budget-meter-fill${reqToday >= maxReq ? " exceeded" : reqRatio >= 0.8 ? " warn" : ""}`;
    }

    const monthlyText = $("budget-usage-monthly");
    if (monthlyText) monthlyText.textContent = `${formatUsd(monthCost)} / ${formatUsd(maxMonth)}`;
    const monthlyBar = $("budget-bar-monthly");
    if (monthlyBar) {
      const pct = Math.min(100, Math.round(costRatio * 100));
      monthlyBar.style.width = `${pct}%`;
      monthlyBar.className = `budget-meter-fill${monthCost >= maxMonth ? " exceeded" : costRatio >= 0.8 ? " warn" : ""}`;
    }

    const tokensEl = $("budget-usage-tokens");
    if (tokensEl) tokensEl.textContent = monthTokens.toLocaleString();

    if (syncInputs) {
      const reqInput = $("budget-max-requests");
      const usdInput = $("budget-max-monthly-usd");
      const tokInput = $("budget-max-output-tokens");
      if (reqInput) reqInput.value = String(maxReq);
      if (usdInput) usdInput.value = maxMonth.toFixed(2);
      if (tokInput) tokInput.value = String(maxOut);
    }
  }

  async function loadCoachBudget(syncInputs = false) {
    try {
      const data = await apiJson("/api/coach/budget");
      state.coachBudget = data;
      renderCoachBudget(syncInputs);
    } catch {
      // Keep default label if endpoint unavailable
    }
  }

  function toggleCoachBudgetPopover(forceOpen) {
    const popover = $("coach-budget-popover");
    const btn = $("btn-coach-budget");
    const feedback = $("budget-feedback");
    if (!popover || !btn) return;

    const nextOpen = typeof forceOpen === "boolean" ? forceOpen : !state.coachBudgetOpen;
    state.coachBudgetOpen = nextOpen;
    popover.classList.toggle("hidden", !nextOpen);
    btn.setAttribute("aria-expanded", nextOpen ? "true" : "false");

    if (nextOpen) {
      if (feedback) {
        feedback.textContent = "";
        feedback.className = "feedback-banner hidden";
      }
      renderCoachBudget(true);
      loadCoachBudget(true);
    }
  }

  async function saveCoachBudget(event) {
    event.preventDefault();
    const feedback = $("budget-feedback");
    const saveBtn = $("btn-save-coach-budget");

    const maxRequests = Number($("budget-max-requests")?.value);
    const maxMonthlyUsd = Number($("budget-max-monthly-usd")?.value);
    const maxOutputTokens = Number($("budget-max-output-tokens")?.value);

    if (
      !Number.isInteger(maxRequests) ||
      maxRequests < 0 ||
      !Number.isFinite(maxMonthlyUsd) ||
      maxMonthlyUsd < 0 ||
      !Number.isInteger(maxOutputTokens) ||
      maxOutputTokens < 0
    ) {
      if (feedback) {
        feedback.textContent = "All limits must be valid non-negative numbers.";
        feedback.className = "feedback-banner err";
      }
      return;
    }

    if (saveBtn) saveBtn.disabled = true;
    try {
      const updated = await apiJson("/api/coach/budget", {
        method: "POST",
        body: JSON.stringify({
          max_requests_per_day: maxRequests,
          max_monthly_usd: maxMonthlyUsd,
          max_output_tokens: maxOutputTokens,
        }),
      });
      state.coachBudget = updated;
      renderCoachBudget(true);
      if (feedback) {
        feedback.textContent = "Budget limits saved.";
        feedback.className = "feedback-banner ok";
      }
    } catch (err) {
      if (feedback) {
        feedback.textContent = err.message || "Failed to update budget limits.";
        feedback.className = "feedback-banner err";
      }
    } finally {
      if (saveBtn) saveBtn.disabled = false;
    }
  }

  function classifyCoachErrorTitle(err) {
    const status = err && typeof err.status === "number" ? err.status : null;
    const code = err && err.data && typeof err.data.error === "string" ? err.data.error : "";
    const msg = String((err && err.message) || "").toLowerCase();

    if (status === 429 || code === "coach_budget_exceeded") {
      return "Budget Limit Reached";
    }
    if (status === 503) {
      return "AI Coach Not Configured";
    }
    if (msg.includes("timed out") || msg.includes("timeout")) {
      return "AI Coach Timed Out";
    }
    if (status === 502) {
      return "Provider Error";
    }
    if (status === 404) {
      return "Move Not Found";
    }
    return "AI Coach Error";
  }

  function renderMoveCoachBox(note) {
    const coachBoxEl = $("inspector-coach-box");
    if (!coachBoxEl) return;

    if (note.error) {
      const errorTitle = note.errorTitle || "AI Coach Error";
      const statusBadge = note.errorStatus
        ? `<span class="coach-explanation-badge">HTTP ${escapeHtml(note.errorStatus)}</span>`
        : "";
      coachBoxEl.className = "coach-explanation-box coach-error";
      coachBoxEl.innerHTML = `
        <div class="coach-explanation-header">
          <strong>${escapeHtml(errorTitle)}</strong>
          ${statusBadge}
        </div>
        <p class="coach-explanation-text">${escapeHtml(note.error)}</p>
      `;
      return;
    }

    const metaBadge = note.cached
      ? "Cached · $0.00"
      : `${Number(note.input_tokens || 0) + Number(note.output_tokens || 0)} tok · $${Number(
          note.estimated_cost_usd || 0
        ).toFixed(4)}`;

    coachBoxEl.className = "coach-explanation-box";
    coachBoxEl.innerHTML = `
      <div class="coach-explanation-header">
        <strong>AI Coach (${escapeHtml(note.model || note.provider || "LLM")})</strong>
        <span class="coach-explanation-badge">${escapeHtml(metaBadge)}</span>
      </div>
      <p class="coach-explanation-text">${escapeHtml(note.explanation || "")}</p>
    `;
  }

  async function requestMoveCoachExplanation() {
    const game = state.currentGame;
    const moves = game?.moves || [];
    const move = state.plyIndex > 0 ? moves[state.plyIndex - 1] : null;
    if (!game || !move) return;

    const btn = $("btn-ask-coach");
    const coachBoxEl = $("inspector-coach-box");
    const moveKey = `${game.id}:${move.ply}`;

    if (btn) {
      btn.disabled = true;
      btn.textContent = "Thinking...";
    }
    if (coachBoxEl) {
      coachBoxEl.className = "coach-explanation-box";
      coachBoxEl.innerHTML = '<span class="muted small">Consulting grounded AI Coach...</span>';
    }

    try {
      const data = await apiJson(
        `/api/games/${encodeURIComponent(game.id)}/moves/${encodeURIComponent(move.ply)}/coach`,
        { method: "POST" }
      );
      state.coachMoveCache[moveKey] = data;
      if (data.budget) {
        state.coachBudget = data.budget;
        renderCoachBudget(false);
      } else {
        loadCoachBudget(false);
      }
      renderMoveCoachBox(data);
    } catch (err) {
      const errNote = {
        error: (err && err.message) || "AI Coach request failed.",
        errorTitle: classifyCoachErrorTitle(err),
        errorStatus: err && typeof err.status === "number" ? err.status : null,
      };
      renderMoveCoachBox(errNote);
      loadCoachBudget(false);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "✦ Ask Coach";
      }
    }
  }

  /* ==================== BOOTSTRAP ==================== */
  async function init() {
    bindEvents();
    renderBoard($("analyze-board"), START_FEN, { flipped: false });
    renderBoard($("train-board"), START_FEN, { flipped: false });
    loadCoachBudget(true);
    await loadGamesList();
    // Quietly fetch due count so the SM-2 badge populates immediately
    try {
      const dueData = await apiJson("/api/train/due?limit=1");
      updateTrainStatsUI(dueData.stats);
    } catch {
      // Ignore silent badge error
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
