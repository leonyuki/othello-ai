// Opening book (joseki): position-based, not sequence-based.
//
// Named lines come from joseki-data.ts (Japanese 系/素/定石名 system plus
// Gatliff's catalogue of deeper named lines; see that file for sources and
// coverage limits). Every position along every line is stored under a
// canonical key (minimum over the 8 board symmetries, side to move
// included), so transpositions (different move orders reaching the same
// position) and rotations/reflections are judged as the same book
// position. A move is a 定石手 when the resulting position is in the book.
//
// This module is self-contained (its own tiny move logic) because
// othello.ts imports nextBookMoves from here.

import { JOSEKI_DATA } from "./joseki-data";

export interface JosekiLine {
  name: string;
  family: string;
  /** Lowercase coordinates, e.g. "f5d6c3d3c4". */
  kifu: string;
  note: string;
}

interface BookName {
  /** Display name (Japanese 5-move names get the 定石 suffix). */
  name: string;
  depth: number;
  jp: boolean;
}

export const JOSEKI_LINES: JosekiLine[] = JOSEKI_DATA.map((entry) => {
  const [name = "", kifu = "", src = ""] = entry.split("|");
  return { name: displayName(name, kifu.length / 2, src === "jp"), family: "", kifu, note: "" };
});

function displayName(name: string, depth: number, jp: boolean): string {
  if (jp && depth === 5 && !name.endsWith("定石")) return `${name}定石`;
  return name;
}

export function parseSquare(name: string): number {
  if (name.length !== 2) return -1;
  const col = "abcdefgh".indexOf(name[0]!.toLowerCase());
  const row = "12345678".indexOf(name[1]!);
  if (col < 0 || row < 0) return -1;
  return row * 8 + col;
}

// ---- Minimal board logic (black=1, white=2) --------------------------------

const DIRS = [
  [-1, -1], [0, -1], [1, -1],
  [-1, 0], [1, 0],
  [-1, 1], [0, 1], [1, 1],
] as const;

function initialBoard(): Int8Array {
  const b = new Int8Array(64);
  b[27] = 2; b[28] = 1; b[35] = 1; b[36] = 2;
  return b;
}

function flipsFor(board: Int8Array, sq: number, color: number): number[] {
  if (board[sq] !== 0) return [];
  const r = Math.floor(sq / 8);
  const c = sq % 8;
  const opp = 3 - color;
  const out: number[] = [];
  for (const [dc, dr] of DIRS) {
    const line: number[] = [];
    let nr = r + dr;
    let nc = c + dc;
    while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && board[nr * 8 + nc] === opp) {
      line.push(nr * 8 + nc);
      nr += dr;
      nc += dc;
    }
    if (line.length && nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && board[nr * 8 + nc] === color) {
      out.push(...line);
    }
  }
  return out;
}

function legalMoves(board: Int8Array, color: number): number[] {
  const out: number[] = [];
  for (let sq = 0; sq < 64; sq++) if (flipsFor(board, sq, color).length) out.push(sq);
  return out;
}

function applyMove(board: Int8Array, sq: number, color: number): Int8Array {
  const next = Int8Array.from(board);
  next[sq] = color;
  for (const f of flipsFor(board, sq, color)) next[f] = color;
  return next;
}

// ---- Canonical position keys ------------------------------------------------

const TRANSFORMS: Array<(r: number, c: number) => [number, number]> = [
  (r, c) => [r, c],
  (r, c) => [7 - r, c],
  (r, c) => [r, 7 - c],
  (r, c) => [7 - r, 7 - c],
  (r, c) => [c, r],
  (r, c) => [7 - c, r],
  (r, c) => [c, 7 - r],
  (r, c) => [7 - c, 7 - r],
];

const PERMS: Uint8Array[] = TRANSFORMS.map((t) => {
  const perm = new Uint8Array(64);
  for (let sq = 0; sq < 64; sq++) {
    const [r, c] = t(Math.floor(sq / 8), sq % 8);
    perm[r * 8 + c] = sq;
  }
  return perm;
});

function canonicalKey(board: Int8Array, turn: number): string {
  let best = "";
  for (const perm of PERMS) {
    let s = "";
    for (let i = 0; i < 64; i++) s += board[perm[i]!]!;
    s += turn;
    if (!best || s < best) best = s;
  }
  return best;
}

// ---- Book construction -------------------------------------------------------

const BOOK = new Map<string, BookName[]>();
let maxDepth = 0;

function addPosition(board: Int8Array, turn: number, name: BookName | null) {
  const key = canonicalKey(board, turn);
  const existing = BOOK.get(key);
  if (!existing) BOOK.set(key, name ? [name] : []);
  else if (name && !existing.some((n) => n.name === name.name)) existing.push(name);
}

for (const entry of JOSEKI_DATA) {
  const [rawName = "", kifu = "", src = ""] = entry.split("|");
  const depth = kifu.length / 2;
  maxDepth = Math.max(maxDepth, depth);
  let board = initialBoard();
  let turn = 1;
  addPosition(board, turn, null);
  let ok = true;
  for (let i = 0; i < depth; i++) {
    const sq = parseSquare(kifu.slice(i * 2, i * 2 + 2));
    if (sq < 0 || !legalMoves(board, turn).includes(sq)) { ok = false; break; }
    board = applyMove(board, sq, turn);
    turn = 3 - turn;
    addPosition(
      board,
      turn,
      i === depth - 1 ? { name: displayName(rawName, depth, src === "jp"), depth, jp: src === "jp" } : null,
    );
  }
  if (!ok) throw new Error(`joseki-data: illegal line ${entry}`);
}

export const JOSEKI_STATS = {
  lines: JOSEKI_DATA.length,
  positions: BOOK.size,
  maxDepth,
};

/** Replay a played sequence (squares, passes excluded) to board + turn. */
function replay(seq: number[]): { board: Int8Array; turn: number; boards: Int8Array[]; turns: number[] } {
  let board = initialBoard();
  let turn = 1;
  const boards = [board];
  const turns = [turn];
  for (const sq of seq) {
    let legal = legalMoves(board, turn);
    if (legal.length === 0) {
      turn = 3 - turn;
      legal = legalMoves(board, turn);
    }
    if (!legal.includes(sq)) break;
    board = applyMove(board, sq, turn);
    turn = 3 - turn;
    boards.push(board);
    turns.push(turn);
  }
  return { board, turn, boards, turns };
}

/**
 * Book moves for the side to move after `seq`: every legal move whose
 * resulting position is in the book (transpositions included).
 */
export function nextBookMoves(seq: number[]): number[] {
  if (seq.length >= maxDepth) return [];
  const { board, turn, boards } = replay(seq);
  if (boards.length - 1 !== seq.length) return [];
  let side = turn;
  if (legalMoves(board, side).length === 0) side = 3 - side;
  return legalMoves(board, side).filter(
    (sq) => BOOK.has(canonicalKey(applyMove(board, sq, side), 3 - side)),
  );
}

export interface JosekiStatus {
  /** Last move number whose resulting position is in the book. */
  bookPlies: number;
  /** True when the current position is in the book. */
  onBook: boolean;
  /** Deepest named line reached, while still on book. */
  completed: JosekiLine | null;
  /** Display label: deepest named line reached (定石名/系/素/取り), else null. */
  label: string | null;
  /** 1-based move number where play left the book, or null. */
  deviatedAt: number | null;
  /** Book moves available for the side to move now. */
  nextBookMoves: number[];
  /** True when play left the book but transposed back into a book position. */
  reentered: boolean;
}

export function josekiStatus(seq: number[]): JosekiStatus {
  const { boards, turns } = replay(seq);
  const replayed = boards.length - 1;
  let bookPlies = 0;
  let firstExit: number | null = null;
  let deepest: (BookName & { ply: number }) | null = null;
  const cap = Math.min(boards.length, maxDepth + 1);
  for (let ply = 0; ply < cap; ply++) {
    const names = BOOK.get(canonicalKey(boards[ply]!, turns[ply]!));
    if (!names) {
      if (ply > 0 && firstExit === null) firstExit = ply;
      continue;
    }
    if (ply > 0 && firstExit === null) bookPlies = ply;
    if (names.length) {
      // Prefer a Japanese name at the same position, then the shorter name.
      const pick = [...names].sort(
        (a, b) => Number(b.jp) - Number(a.jp) || a.name.length - b.name.length,
      )[0]!;
      if (!deepest || ply >= deepest.ply) deepest = { ...pick, ply };
    }
  }
  if (replayed < seq.length && firstExit === null) firstExit = replayed + 1;
  const currentInBook =
    seq.length <= maxDepth &&
    replayed === seq.length &&
    BOOK.has(canonicalKey(boards[replayed]!, turns[replayed]!));
  const onBook = seq.length === 0 || currentInBook;
  const completed =
    onBook && deepest && deepest.depth >= 5
      ? { name: deepest.name, family: "", kifu: seq.slice(0, deepest.ply).map((sq) => "abcdefgh"[sq % 8]! + String(Math.floor(sq / 8) + 1)).join(""), note: "" }
      : null;
  return {
    bookPlies,
    onBook,
    completed,
    label: deepest?.name ?? null,
    // First move that left the book, even if play later transposed back in.
    deviatedAt: firstExit,
    nextBookMoves: nextBookMoves(seq),
    reentered: onBook && firstExit !== null,
  };
}

/** Human-readable one-liner for the current sequence. */
export function josekiStatusText(seq: number[]): string {
  const st = josekiStatus(seq);
  if (seq.length === 0) return "定石ブック内（初手から）";
  if (st.onBook) {
    if (st.reentered) {
      return `${st.label ?? "定石"}・${st.deviatedAt}手目で一度定石を外れ、定石の局面に戻りました（${seq.length}手目）`;
    }
    if (!st.label) return `${seq.length}手目まで定石の範囲内`;
    return `${st.label}・${seq.length}手目まで定石通り`;
  }
  return st.label
    ? `${st.label}・${st.bookPlies}手目まで定石通り、${st.deviatedAt}手目で定石から外れました`
    : `${st.deviatedAt}手目で定石から外れました`;
}
