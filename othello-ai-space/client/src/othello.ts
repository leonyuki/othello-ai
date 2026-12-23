// Othello engine: rules, evaluation, alpha-beta search.
// Board (public API): Int8Array(64), index = row*8+col (row 0 = rank 1, col 0 = file a).
// Values: 0 empty, 1 black, 2 white.
//
// Search internals use a bitboard split into two uint32 halves (lo = squares
// 0..31, hi = squares 32..63, held in signed 32-bit JS numbers). BigInt
// bitboards measure ~30x slower for move generation under JavaScriptCore
// (Bun / mobile Safari), so the pair representation is what makes deep
// search and early exact solving affordable on a phone.
//  - dumb7fill move generation / flip computation on the pair
//  - negamax + PVS (principal variation search) + aspiration windows at root
//  - 2-way transposition table in parallel TypedArrays (Zobrist, two 32-bit
//    hashes, persisted across moves; depth-preferred + always-replace slots).
//    Heuristic and exact entries share the table but are tagged: the exact
//    solver never reads a heuristic score (only its best move, for ordering),
//    while heuristic search may reuse an exact score (same ~100/disc scale,
//    and strictly more accurate). See ttExact.
//  - move ordering: TT move, corners, opponent-mobility (child move lists are
//    reused so ordering costs no extra move generation), killers, history;
//    the exact solver orders by fewest opponent replies (Fastest First) plus
//    an odd-empty-region parity bonus in the late endgame
//  - late move reductions and Multi-ProbCut (heuristic search only, never in
//    the exact solver; reduced searches that beat alpha are re-searched)
//  - iterative deepening with predictive time management; a timed-out round
//    is discarded and the previous round's move stands
//  - exact endgame solver (disc-difference maximisation) with the same TT and
//    a lightweight no-TT loop for the last few empties; near the frontier a
//    heuristic move is secured first, then exact solving is attempted with
//    the remaining budget and abandoned on timeout
// Evaluation is a learned pattern evaluation (Logistello/Edax style, see
// patterns.ts): ternary-indexed local patterns with stage-split Int8 weights
// trained offline on self-play outcomes, plus mobility terms. Pattern indices
// are maintained incrementally down the search tree. The previous hand-tuned
// heuristic (stable discs, frontier, wing shapes, parity, ...) remains as a
// fallback/A-B baseline. Strong levels also consult a precomputed AI opening
// book (book.ts), separate from the named-joseki learning book.

import { nextBookMoves } from "./joseki";
import {
  PATTERN_CLASSES, PATTERN_INSTANCES, NUM_INSTANCES, NUM_STAGES,
  SQUARE_PATTERNS, POW3, patternIndicesFromBoard, stageOf,
} from "./patterns";
import {
  PATTERN_WEIGHTS_B64, PATTERN_SCALES, MOBILITY_COEF, POTENTIAL_COEF,
} from "./pattern-weights";
import { bookMoves } from "./book";

export const EMPTY = 0;
export const BLACK = 1;
export const WHITE = 2;
export type Color = 1 | 2;
export type Cell = 0 | 1 | 2;

export function opponent(c: Color): Color {
  return c === BLACK ? WHITE : BLACK;
}

export function initialBoard(): Int8Array {
  const b = new Int8Array(64);
  b[27] = WHITE; // d4
  b[28] = BLACK; // e4
  b[35] = BLACK; // d5
  b[36] = WHITE; // e5
  return b;
}

export function squareName(sq: number): string {
  return "abcdefgh"[sq % 8]! + String(Math.floor(sq / 8) + 1);
}

// ---- Array-board rules (public API, used by the UI) -------------------------

const DIRS: ReadonlyArray<readonly [number, number]> = [
  [-1, -1], [-1, 0], [-1, 1],
  [0, -1],           [0, 1],
  [1, -1],  [1, 0],  [1, 1],
];
const RAYS: number[][][] = [];
for (let sq = 0; sq < 64; sq++) {
  const r = Math.floor(sq / 8);
  const c = sq % 8;
  const dirs: number[][] = [];
  for (const [dr, dc] of DIRS) {
    const ray: number[] = [];
    let nr = r + dr;
    let nc = c + dc;
    while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
      ray.push(nr * 8 + nc);
      nr += dr;
      nc += dc;
    }
    dirs.push(ray);
  }
  RAYS.push(dirs);
}

/** Squares that would flip if `color` plays `sq`; empty array if illegal. */
export function flipsFor(board: Int8Array, sq: number, color: Color): number[] {
  if (board[sq] !== EMPTY) return [];
  const opp = opponent(color);
  const out: number[] = [];
  for (const ray of RAYS[sq]!) {
    let i = 0;
    while (i < ray.length && board[ray[i]!] === opp) i++;
    if (i > 0 && i < ray.length && board[ray[i]!] === color) {
      for (let j = 0; j < i; j++) out.push(ray[j]!);
    }
  }
  return out;
}

export function legalMoves(board: Int8Array, color: Color): number[] {
  const moves: number[] = [];
  for (let sq = 0; sq < 64; sq++) {
    if (board[sq] === EMPTY && flipsFor(board, sq, color).length > 0) moves.push(sq);
  }
  return moves;
}

export function applyMove(board: Int8Array, sq: number, color: Color): { board: Int8Array; flipped: number[] } {
  const flipped = flipsFor(board, sq, color);
  const next = new Int8Array(board);
  next[sq] = color;
  for (const f of flipped) next[f] = color;
  return { board: next, flipped };
}

export function countStones(board: Int8Array): { black: number; white: number; empty: number } {
  let black = 0, white = 0, empty = 0;
  for (let i = 0; i < 64; i++) {
    if (board[i] === BLACK) black++;
    else if (board[i] === WHITE) white++;
    else empty++;
  }
  return { black, white, empty };
}

// ---- Bitboard primitives (uint32 pair) --------------------------------------
// P = discs of side to move, O = opponent discs. Bit sq (row*8+col) lives in
// lo for sq < 32, hi for sq >= 32. Results are returned through the gmLo/gmHi
// scratch pair; callers must copy them to locals before the next call.

let gmLo = 0;
let gmHi = 0;

const BIT_LO = new Int32Array(64);
const BIT_HI = new Int32Array(64);
for (let sq = 0; sq < 64; sq++) {
  if (sq < 32) BIT_LO[sq] = 1 << sq;
  else BIT_HI[sq] = 1 << (sq - 32);
}
const CORNER_LO = BIT_LO[0]! | BIT_LO[7]!;
const CORNER_HI = BIT_HI[56]! | BIT_HI[63]!;

function popcount32(x: number): number {
  x = x - ((x >> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >> 2) & 0x33333333);
  x = (x + (x >> 4)) & 0x0f0f0f0f;
  return (x * 0x01010101) >> 24;
}

function popcountPair(lo: number, hi: number): number {
  return popcount32(lo) + popcount32(hi);
}

/** Legal moves for P against O, into gmLo/gmHi. */
function genMoves(Plo: number, Phi: number, Olo: number, Ohi: number): void {
  const Elo = ~(Plo | Olo);
  const Ehi = ~(Phi | Ohi);
  let mlo = 0, mhi = 0, xlo = 0, xhi = 0, tlo = 0, thi = 0;
  xlo = ((Plo << 1) & 0xfefefefe) & Olo; xhi = (((Phi << 1) | (Plo >>> 31)) & 0xfefefefe) & Ohi;
  tlo = ((xlo << 1) & 0xfefefefe) & Olo; thi = (((xhi << 1) | (xlo >>> 31)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 1) & 0xfefefefe) & Olo; thi = (((xhi << 1) | (xlo >>> 31)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 1) & 0xfefefefe) & Olo; thi = (((xhi << 1) | (xlo >>> 31)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 1) & 0xfefefefe) & Olo; thi = (((xhi << 1) | (xlo >>> 31)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 1) & 0xfefefefe) & Olo; thi = (((xhi << 1) | (xlo >>> 31)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  mlo |= ((xlo << 1) & 0xfefefefe) & Elo; mhi |= (((xhi << 1) | (xlo >>> 31)) & 0xfefefefe) & Ehi;
  xlo = (((Plo >>> 1) | (Phi << 31)) & 0x7f7f7f7f) & Olo; xhi = ((Phi >>> 1) & 0x7f7f7f7f) & Ohi;
  tlo = (((xlo >>> 1) | (xhi << 31)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 1) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 1) | (xhi << 31)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 1) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 1) | (xhi << 31)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 1) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 1) | (xhi << 31)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 1) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 1) | (xhi << 31)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 1) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  mlo |= (((xlo >>> 1) | (xhi << 31)) & 0x7f7f7f7f) & Elo; mhi |= ((xhi >>> 1) & 0x7f7f7f7f) & Ehi;
  xlo = (Plo << 8) & Olo; xhi = ((Phi << 8) | (Plo >>> 24)) & Ohi;
  tlo = (xlo << 8) & Olo; thi = ((xhi << 8) | (xlo >>> 24)) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (xlo << 8) & Olo; thi = ((xhi << 8) | (xlo >>> 24)) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (xlo << 8) & Olo; thi = ((xhi << 8) | (xlo >>> 24)) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (xlo << 8) & Olo; thi = ((xhi << 8) | (xlo >>> 24)) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (xlo << 8) & Olo; thi = ((xhi << 8) | (xlo >>> 24)) & Ohi; xlo |= tlo; xhi |= thi;
  mlo |= (xlo << 8) & Elo; mhi |= ((xhi << 8) | (xlo >>> 24)) & Ehi;
  xlo = ((Plo >>> 8) | (Phi << 24)) & Olo; xhi = (Phi >>> 8) & Ohi;
  tlo = ((xlo >>> 8) | (xhi << 24)) & Olo; thi = (xhi >>> 8) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo >>> 8) | (xhi << 24)) & Olo; thi = (xhi >>> 8) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo >>> 8) | (xhi << 24)) & Olo; thi = (xhi >>> 8) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo >>> 8) | (xhi << 24)) & Olo; thi = (xhi >>> 8) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo >>> 8) | (xhi << 24)) & Olo; thi = (xhi >>> 8) & Ohi; xlo |= tlo; xhi |= thi;
  mlo |= ((xlo >>> 8) | (xhi << 24)) & Elo; mhi |= (xhi >>> 8) & Ehi;
  xlo = ((Plo << 9) & 0xfefefefe) & Olo; xhi = (((Phi << 9) | (Plo >>> 23)) & 0xfefefefe) & Ohi;
  tlo = ((xlo << 9) & 0xfefefefe) & Olo; thi = (((xhi << 9) | (xlo >>> 23)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 9) & 0xfefefefe) & Olo; thi = (((xhi << 9) | (xlo >>> 23)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 9) & 0xfefefefe) & Olo; thi = (((xhi << 9) | (xlo >>> 23)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 9) & 0xfefefefe) & Olo; thi = (((xhi << 9) | (xlo >>> 23)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 9) & 0xfefefefe) & Olo; thi = (((xhi << 9) | (xlo >>> 23)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  mlo |= ((xlo << 9) & 0xfefefefe) & Elo; mhi |= (((xhi << 9) | (xlo >>> 23)) & 0xfefefefe) & Ehi;
  xlo = ((Plo << 7) & 0x7f7f7f7f) & Olo; xhi = (((Phi << 7) | (Plo >>> 25)) & 0x7f7f7f7f) & Ohi;
  tlo = ((xlo << 7) & 0x7f7f7f7f) & Olo; thi = (((xhi << 7) | (xlo >>> 25)) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 7) & 0x7f7f7f7f) & Olo; thi = (((xhi << 7) | (xlo >>> 25)) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 7) & 0x7f7f7f7f) & Olo; thi = (((xhi << 7) | (xlo >>> 25)) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 7) & 0x7f7f7f7f) & Olo; thi = (((xhi << 7) | (xlo >>> 25)) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 7) & 0x7f7f7f7f) & Olo; thi = (((xhi << 7) | (xlo >>> 25)) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  mlo |= ((xlo << 7) & 0x7f7f7f7f) & Elo; mhi |= (((xhi << 7) | (xlo >>> 25)) & 0x7f7f7f7f) & Ehi;
  xlo = (((Plo >>> 7) | (Phi << 25)) & 0xfefefefe) & Olo; xhi = ((Phi >>> 7) & 0xfefefefe) & Ohi;
  tlo = (((xlo >>> 7) | (xhi << 25)) & 0xfefefefe) & Olo; thi = ((xhi >>> 7) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 7) | (xhi << 25)) & 0xfefefefe) & Olo; thi = ((xhi >>> 7) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 7) | (xhi << 25)) & 0xfefefefe) & Olo; thi = ((xhi >>> 7) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 7) | (xhi << 25)) & 0xfefefefe) & Olo; thi = ((xhi >>> 7) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 7) | (xhi << 25)) & 0xfefefefe) & Olo; thi = ((xhi >>> 7) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  mlo |= (((xlo >>> 7) | (xhi << 25)) & 0xfefefefe) & Elo; mhi |= ((xhi >>> 7) & 0xfefefefe) & Ehi;
  xlo = (((Plo >>> 9) | (Phi << 23)) & 0x7f7f7f7f) & Olo; xhi = ((Phi >>> 9) & 0x7f7f7f7f) & Ohi;
  tlo = (((xlo >>> 9) | (xhi << 23)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 9) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 9) | (xhi << 23)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 9) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 9) | (xhi << 23)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 9) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 9) | (xhi << 23)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 9) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 9) | (xhi << 23)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 9) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  mlo |= (((xlo >>> 9) | (xhi << 23)) & 0x7f7f7f7f) & Elo; mhi |= ((xhi >>> 9) & 0x7f7f7f7f) & Ehi;
  gmLo = mlo;
  gmHi = mhi;
}

/** Discs flipped when P plays the single-bit move (mvlo, mvhi), into gmLo/gmHi. */
function genFlips(Plo: number, Phi: number, Olo: number, Ohi: number, mvlo: number, mvhi: number): void {
  let flo = 0, fhi = 0, xlo = 0, xhi = 0, tlo = 0, thi = 0;
  xlo = ((mvlo << 1) & 0xfefefefe) & Olo; xhi = (((mvhi << 1) | (mvlo >>> 31)) & 0xfefefefe) & Ohi;
  tlo = ((xlo << 1) & 0xfefefefe) & Olo; thi = (((xhi << 1) | (xlo >>> 31)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 1) & 0xfefefefe) & Olo; thi = (((xhi << 1) | (xlo >>> 31)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 1) & 0xfefefefe) & Olo; thi = (((xhi << 1) | (xlo >>> 31)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 1) & 0xfefefefe) & Olo; thi = (((xhi << 1) | (xlo >>> 31)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 1) & 0xfefefefe) & Olo; thi = (((xhi << 1) | (xlo >>> 31)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  if ((((xlo << 1) & 0xfefefefe) & Plo) | ((((xhi << 1) | (xlo >>> 31)) & 0xfefefefe) & Phi)) { flo |= xlo; fhi |= xhi; }
  xlo = (((mvlo >>> 1) | (mvhi << 31)) & 0x7f7f7f7f) & Olo; xhi = ((mvhi >>> 1) & 0x7f7f7f7f) & Ohi;
  tlo = (((xlo >>> 1) | (xhi << 31)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 1) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 1) | (xhi << 31)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 1) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 1) | (xhi << 31)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 1) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 1) | (xhi << 31)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 1) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 1) | (xhi << 31)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 1) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  if (((((xlo >>> 1) | (xhi << 31)) & 0x7f7f7f7f) & Plo) | (((xhi >>> 1) & 0x7f7f7f7f) & Phi)) { flo |= xlo; fhi |= xhi; }
  xlo = (mvlo << 8) & Olo; xhi = ((mvhi << 8) | (mvlo >>> 24)) & Ohi;
  tlo = (xlo << 8) & Olo; thi = ((xhi << 8) | (xlo >>> 24)) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (xlo << 8) & Olo; thi = ((xhi << 8) | (xlo >>> 24)) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (xlo << 8) & Olo; thi = ((xhi << 8) | (xlo >>> 24)) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (xlo << 8) & Olo; thi = ((xhi << 8) | (xlo >>> 24)) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (xlo << 8) & Olo; thi = ((xhi << 8) | (xlo >>> 24)) & Ohi; xlo |= tlo; xhi |= thi;
  if (((xlo << 8) & Plo) | (((xhi << 8) | (xlo >>> 24)) & Phi)) { flo |= xlo; fhi |= xhi; }
  xlo = ((mvlo >>> 8) | (mvhi << 24)) & Olo; xhi = (mvhi >>> 8) & Ohi;
  tlo = ((xlo >>> 8) | (xhi << 24)) & Olo; thi = (xhi >>> 8) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo >>> 8) | (xhi << 24)) & Olo; thi = (xhi >>> 8) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo >>> 8) | (xhi << 24)) & Olo; thi = (xhi >>> 8) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo >>> 8) | (xhi << 24)) & Olo; thi = (xhi >>> 8) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo >>> 8) | (xhi << 24)) & Olo; thi = (xhi >>> 8) & Ohi; xlo |= tlo; xhi |= thi;
  if ((((xlo >>> 8) | (xhi << 24)) & Plo) | ((xhi >>> 8) & Phi)) { flo |= xlo; fhi |= xhi; }
  xlo = ((mvlo << 9) & 0xfefefefe) & Olo; xhi = (((mvhi << 9) | (mvlo >>> 23)) & 0xfefefefe) & Ohi;
  tlo = ((xlo << 9) & 0xfefefefe) & Olo; thi = (((xhi << 9) | (xlo >>> 23)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 9) & 0xfefefefe) & Olo; thi = (((xhi << 9) | (xlo >>> 23)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 9) & 0xfefefefe) & Olo; thi = (((xhi << 9) | (xlo >>> 23)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 9) & 0xfefefefe) & Olo; thi = (((xhi << 9) | (xlo >>> 23)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 9) & 0xfefefefe) & Olo; thi = (((xhi << 9) | (xlo >>> 23)) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  if ((((xlo << 9) & 0xfefefefe) & Plo) | ((((xhi << 9) | (xlo >>> 23)) & 0xfefefefe) & Phi)) { flo |= xlo; fhi |= xhi; }
  xlo = ((mvlo << 7) & 0x7f7f7f7f) & Olo; xhi = (((mvhi << 7) | (mvlo >>> 25)) & 0x7f7f7f7f) & Ohi;
  tlo = ((xlo << 7) & 0x7f7f7f7f) & Olo; thi = (((xhi << 7) | (xlo >>> 25)) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 7) & 0x7f7f7f7f) & Olo; thi = (((xhi << 7) | (xlo >>> 25)) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 7) & 0x7f7f7f7f) & Olo; thi = (((xhi << 7) | (xlo >>> 25)) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 7) & 0x7f7f7f7f) & Olo; thi = (((xhi << 7) | (xlo >>> 25)) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = ((xlo << 7) & 0x7f7f7f7f) & Olo; thi = (((xhi << 7) | (xlo >>> 25)) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  if ((((xlo << 7) & 0x7f7f7f7f) & Plo) | ((((xhi << 7) | (xlo >>> 25)) & 0x7f7f7f7f) & Phi)) { flo |= xlo; fhi |= xhi; }
  xlo = (((mvlo >>> 7) | (mvhi << 25)) & 0xfefefefe) & Olo; xhi = ((mvhi >>> 7) & 0xfefefefe) & Ohi;
  tlo = (((xlo >>> 7) | (xhi << 25)) & 0xfefefefe) & Olo; thi = ((xhi >>> 7) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 7) | (xhi << 25)) & 0xfefefefe) & Olo; thi = ((xhi >>> 7) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 7) | (xhi << 25)) & 0xfefefefe) & Olo; thi = ((xhi >>> 7) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 7) | (xhi << 25)) & 0xfefefefe) & Olo; thi = ((xhi >>> 7) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 7) | (xhi << 25)) & 0xfefefefe) & Olo; thi = ((xhi >>> 7) & 0xfefefefe) & Ohi; xlo |= tlo; xhi |= thi;
  if (((((xlo >>> 7) | (xhi << 25)) & 0xfefefefe) & Plo) | (((xhi >>> 7) & 0xfefefefe) & Phi)) { flo |= xlo; fhi |= xhi; }
  xlo = (((mvlo >>> 9) | (mvhi << 23)) & 0x7f7f7f7f) & Olo; xhi = ((mvhi >>> 9) & 0x7f7f7f7f) & Ohi;
  tlo = (((xlo >>> 9) | (xhi << 23)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 9) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 9) | (xhi << 23)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 9) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 9) | (xhi << 23)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 9) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 9) | (xhi << 23)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 9) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  tlo = (((xlo >>> 9) | (xhi << 23)) & 0x7f7f7f7f) & Olo; thi = ((xhi >>> 9) & 0x7f7f7f7f) & Ohi; xlo |= tlo; xhi |= thi;
  if (((((xlo >>> 9) | (xhi << 23)) & 0x7f7f7f7f) & Plo) | (((xhi >>> 9) & 0x7f7f7f7f) & Phi)) { flo |= xlo; fhi |= xhi; }
  gmLo = flo;
  gmHi = fhi;
}

/** All squares adjacent (8-neighbourhood) to any bit in (lo, hi), into gmLo/gmHi. */
function dilate(lo: number, hi: number): void {
  gmLo = ((lo << 1) & 0xfefefefe) | (((lo >>> 1) | (hi << 31)) & 0x7f7f7f7f) | (lo << 8) | ((lo >>> 8) | (hi << 24)) | ((lo << 9) & 0xfefefefe) | ((lo << 7) & 0x7f7f7f7f) | (((lo >>> 7) | (hi << 25)) & 0xfefefefe) | (((lo >>> 9) | (hi << 23)) & 0x7f7f7f7f);
  gmHi = (((hi << 1) | (lo >>> 31)) & 0xfefefefe) | ((hi >>> 1) & 0x7f7f7f7f) | ((hi << 8) | (lo >>> 24)) | (hi >>> 8) | (((hi << 9) | (lo >>> 23)) & 0xfefefefe) | (((hi << 7) | (lo >>> 25)) & 0x7f7f7f7f) | ((hi >>> 7) & 0xfefefefe) | ((hi >>> 9) & 0x7f7f7f7f);
}

function boardToBits(board: Int8Array, color: Color): { Plo: number; Phi: number; Olo: number; Ohi: number; empties: number } {
  let Plo = 0, Phi = 0, Olo = 0, Ohi = 0, empties = 0;
  for (let sq = 0; sq < 64; sq++) {
    const v = board[sq]!;
    if (v === EMPTY) empties++;
    else if (v === color) { Plo |= BIT_LO[sq]!; Phi |= BIT_HI[sq]!; }
    else { Olo |= BIT_LO[sq]!; Ohi |= BIT_HI[sq]!; }
  }
  return { Plo, Phi, Olo, Ohi, empties };
}

// ---- Evaluation -------------------------------------------------------------
// Scale: ~100 units = one disc of final margin.

const POS = new Int16Array([
  0, -15, 18, 6, 6, 18, -15, 0,
  -15, -30, -6, -6, -6, -6, -30, -15,
  18, -6, 12, 2, 2, 12, -6, 18,
  6, -6, 2, 2, 2, 2, -6, 6,
  6, -6, 2, 2, 2, 2, -6, 6,
  18, -6, 12, 2, 2, 12, -6, 18,
  -15, -30, -6, -6, -6, -6, -30, -15,
  0, -15, 18, 6, 6, 18, -15, 0,
]);
// Positional score via one mask pair per distinct weight.
const POS_MASKS: Array<{ w: number; lo: number; hi: number }> = (() => {
  const byWeight = new Map<number, { lo: number; hi: number }>();
  for (let sq = 0; sq < 64; sq++) {
    const w = POS[sq]!;
    if (w === 0) continue;
    const entry = byWeight.get(w) ?? { lo: 0, hi: 0 };
    entry.lo |= BIT_LO[sq]!;
    entry.hi |= BIT_HI[sq]!;
    byWeight.set(w, entry);
  }
  return [...byWeight.entries()].map(([w, m]) => ({ w, lo: m.lo, hi: m.hi }));
})();

const CORNERS = [0, 7, 56, 63];
// Per corner: X square, the two C squares, and the square beyond each C
// along its edge (used to soften the C penalty when building the edge).
const CORNER_INFO = [
  { corner: 0, x: 9, c: [1, 8], cNext: [2, 16] },
  { corner: 7, x: 14, c: [6, 15], cNext: [5, 23] },
  { corner: 56, x: 49, c: [48, 57], cNext: [40, 58] },
  { corner: 63, x: 54, c: [55, 62], cNext: [47, 61] },
];
// Per edge: corner mask, C-square mask, middle-four mask (wing detection).
function maskOf(squares: number[]): { lo: number; hi: number } {
  let lo = 0, hi = 0;
  for (const sq of squares) { lo |= BIT_LO[sq]!; hi |= BIT_HI[sq]!; }
  return { lo, hi };
}
const EDGES = [
  { corners: maskOf([0, 7]), cs: maskOf([1, 6]), mid: maskOf([2, 3, 4, 5]) },
  { corners: maskOf([56, 63]), cs: maskOf([57, 62]), mid: maskOf([58, 59, 60, 61]) },
  { corners: maskOf([0, 56]), cs: maskOf([8, 48]), mid: maskOf([16, 24, 32, 40]) },
  { corners: maskOf([7, 63]), cs: maskOf([15, 55]), mid: maskOf([23, 31, 39, 47]) },
];

/**
 * Stable discs of P (discs that can never flip): fixpoint propagation from
 * occupied corners. A disc is stable when every axis is blocked by the board
 * edge or an adjacent stable disc of the same colour. Result in gmLo/gmHi.
 */
function stableDiscs(Plo: number, Phi: number): void {
  let slo = Plo & CORNER_LO;
  let shi = Phi & CORNER_HI;
  if ((slo | shi) === 0) { gmLo = 0; gmHi = 0; return; }
  for (;;) {
    const nlo = Plo & (((slo << 1) & 0xfefefefe) | (((slo >>> 1) | (shi << 31)) & 0x7f7f7f7f) | 0x01010101 | 0x80808080) & ((slo << 8) | ((slo >>> 8) | (shi << 24)) | 0x000000ff) & (((slo << 9) & 0xfefefefe) | (((slo >>> 9) | (shi << 23)) & 0x7f7f7f7f) | 0x818181ff) & (((slo << 7) & 0x7f7f7f7f) | (((slo >>> 7) | (shi << 25)) & 0xfefefefe) | 0x818181ff);
    const nhi = Phi & ((((shi << 1) | (slo >>> 31)) & 0xfefefefe) | ((shi >>> 1) & 0x7f7f7f7f) | 0x01010101 | 0x80808080) & (((shi << 8) | (slo >>> 24)) | (shi >>> 8) | 0xff000000) & ((((shi << 9) | (slo >>> 23)) & 0xfefefefe) | ((shi >>> 9) & 0x7f7f7f7f) | 0xff818181) & ((((shi << 7) | (slo >>> 25)) & 0x7f7f7f7f) | ((shi >>> 7) & 0xfefefefe) | 0xff818181);
    if (nlo === slo && nhi === shi) break;
    slo = nlo;
    shi = nhi;
  }
  gmLo = slo;
  gmHi = shi;
}

/** Number of empty regions with an odd number of squares (parity theory). */
function oddEmptyRegions(Elo: number, Ehi: number): number {
  let odd = 0;
  let rlo = Elo, rhi = Ehi;
  while ((rlo | rhi) !== 0) {
    let glo: number, ghi: number;
    if (rlo !== 0) { glo = rlo & -rlo; ghi = 0; }
    else { glo = 0; ghi = rhi & -rhi; }
    for (;;) {
      dilate(glo, ghi);
      const nlo = glo | (gmLo & rlo);
      const nhi = ghi | (gmHi & rhi);
      if (nlo === glo && nhi === ghi) break;
      glo = nlo;
      ghi = nhi;
    }
    if (popcountPair(glo, ghi) % 2 === 1) odd++;
    rlo ^= glo;
    rhi ^= ghi;
  }
  return odd;
}

/** Hand-tuned static evaluation from P's (side to move) perspective.
 *  Kept as the fallback and as the A/B baseline for the pattern evaluation. */
function evaluateHeuristicBits(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  empties: number, myMob: number, oppMob: number,
): number {
  const Elo = ~(Plo | Olo);
  const Ehi = ~(Phi | Ohi);
  const myDiscs = popcountPair(Plo, Phi);
  const oppDiscs = popcountPair(Olo, Ohi);

  let score = 0;
  for (const { w, lo, hi } of POS_MASKS) {
    score += w * (popcountPair(Plo & lo, Phi & hi) - popcountPair(Olo & lo, Ohi & hi));
  }

  // Corners, stable discs.
  score += 380 * (popcountPair(Plo & CORNER_LO, Phi & CORNER_HI) - popcountPair(Olo & CORNER_LO, Ohi & CORNER_HI));
  if (((Plo | Olo) & CORNER_LO) | ((Phi | Ohi) & CORNER_HI)) {
    stableDiscs(Plo, Phi);
    const myStable = popcountPair(gmLo, gmHi);
    stableDiscs(Olo, Ohi);
    score += 16 * (myStable - popcountPair(gmLo, gmHi));
  }

  // Conditional corner-adjacency danger while the corner is empty.
  for (const info of CORNER_INFO) {
    if (((Plo | Olo) & BIT_LO[info.corner]!) | ((Phi | Ohi) & BIT_HI[info.corner]!)) continue;
    const xLo = BIT_LO[info.x]!, xHi = BIT_HI[info.x]!;
    if ((Plo & xLo) | (Phi & xHi)) score -= 170;
    else if ((Olo & xLo) | (Ohi & xHi)) score += 170;
    for (let i = 0; i < 2; i++) {
      const cLo = BIT_LO[info.c[i]!]!, cHi = BIT_HI[info.c[i]!]!;
      const nLo = BIT_LO[info.cNext[i]!]!, nHi = BIT_HI[info.cNext[i]!]!;
      if ((Plo & cLo) | (Phi & cHi)) score -= ((Plo & nLo) | (Phi & nHi)) || ((Olo & xLo) | (Ohi & xHi)) ? 45 : 85;
      else if ((Olo & cLo) | (Ohi & cHi)) score += ((Olo & nLo) | (Ohi & nHi)) || ((Plo & xLo) | (Phi & xHi)) ? 45 : 85;
    }
  }

  // Wing shape: both C squares held, middle of the edge filled, corners
  // empty — the opponent can take a corner and flip along the edge.
  const occLo = Plo | Olo, occHi = Phi | Ohi;
  for (const edge of EDGES) {
    if ((occLo & edge.corners.lo) | (occHi & edge.corners.hi)) continue;
    if ((Plo & edge.cs.lo) === edge.cs.lo && (Phi & edge.cs.hi) === edge.cs.hi &&
        (Olo & edge.mid.lo) === edge.mid.lo && (Ohi & edge.mid.hi) === edge.mid.hi) score -= 110;
    else if ((Olo & edge.cs.lo) === edge.cs.lo && (Ohi & edge.cs.hi) === edge.cs.hi &&
        (Plo & edge.mid.lo) === edge.mid.lo && (Phi & edge.mid.hi) === edge.mid.hi) score += 110;
  }

  // Mobility / potential mobility / frontier, phase-weighted.
  const mobilityW = empties > 24 ? 13 : empties > 12 ? 11 : 7;
  const potentialW = empties > 12 ? 3 : 1;
  const frontierW = empties > 12 ? 5 : 2;
  score += (myMob - oppMob) * mobilityW;
  dilate(Elo, Ehi);
  score -= (popcountPair(Plo & gmLo, Phi & gmHi) - popcountPair(Olo & gmLo, Ohi & gmHi)) * frontierW;
  dilate(Olo, Ohi);
  const myPotential = popcountPair(gmLo & Elo, gmHi & Ehi);
  dilate(Plo, Phi);
  score += (myPotential - popcountPair(gmLo & Elo, gmHi & Ehi)) * potentialW;

  // Disc count only matters late; parity in the endgame approach.
  if (empties <= 18) score += (myDiscs - oppDiscs) * (empties <= 10 ? 10 : 3);
  if (empties >= 4 && empties <= 16) {
    const odd = oddEmptyRegions(Elo, Ehi);
    score += (odd % 2 === 1 ? 1 : -1) * (empties <= 12 ? 25 : 35);
  }

  if (myMob === 0 && empties > 0) score -= 280;
  if (oppMob === 0 && empties > 0) score += 280;
  return score;
}

// ---- Pattern evaluation (Logistello/Edax style) -----------------------------
// Weights are learned offline from self-play outcomes (engine-tools/) and
// shipped Int8-quantized; they are dequantized once into a flat Float32Array
// in engine units (~100 = 1 disc). Pattern indices are maintained
// incrementally down the search tree (patStack[ply]), so a leaf evaluation
// is 34 table lookups plus mobility terms.

let patternFlat: Float32Array | null = null;
let patternOffsets: Int32Array[] = []; // [stage][instance] -> offset into patternFlat
let patternMobCoef: Float64Array = new Float64Array(NUM_STAGES);
let patternPotCoef: Float64Array = new Float64Array(NUM_STAGES);

function ensurePatternTables(): boolean {
  if (patternFlat) return true;
  if (!PATTERN_WEIGHTS_B64) return false;
  const bin = atob(PATTERN_WEIGHTS_B64);
  const bytes = new Int8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i) << 24 >> 24;
  const flat = new Float32Array(bytes.length);
  patternOffsets = [];
  let offset = 0;
  for (let stage = 0; stage < NUM_STAGES; stage++) {
    const classOffset: number[] = [];
    PATTERN_CLASSES.forEach((pc, cls) => {
      classOffset.push(offset);
      const scale = (PATTERN_SCALES[stage]?.[cls] ?? 0) * 100; // discs -> units
      for (let i = 0; i < pc.canonSize; i++) {
        flat[offset + i] = bytes[offset + i]! * scale;
      }
      offset += pc.canonSize;
    });
    const instOffsets = new Int32Array(NUM_INSTANCES);
    PATTERN_INSTANCES.forEach((inst, ii) => {
      instOffsets[ii] = classOffset[inst.cls]!;
    });
    patternOffsets.push(instOffsets);
  }
  patternMobCoef = Float64Array.from(MOBILITY_COEF, (v) => v * 100);
  patternPotCoef = Float64Array.from(POTENTIAL_COEF, (v) => v * 100);
  patternFlat = flat;
  return true;
}

const INST_CANON: Int32Array[] = PATTERN_INSTANCES.map(
  (inst) => PATTERN_CLASSES[inst.cls]!.canon,
);
// Per-ply pattern indices (Black perspective), updated incrementally.
const patStack: Int32Array[] = Array.from({ length: 80 }, () => new Int32Array(NUM_INSTANCES));

/** Compute pattern indices for a root position into patStack[ply]. */
function setPatternIndices(
  Plo: number, Phi: number, Olo: number, Ohi: number, color: Color, ply: number,
): void {
  const Blo = color === BLACK ? Plo : Olo;
  const Bhi = color === BLACK ? Phi : Ohi;
  const Wlo = color === BLACK ? Olo : Plo;
  const Whi = color === BLACK ? Ohi : Phi;
  const out = patStack[ply]!;
  for (let ii = 0; ii < NUM_INSTANCES; ii++) {
    const squares = PATTERN_INSTANCES[ii]!.squares;
    let idx = 0;
    for (let i = squares.length - 1; i >= 0; i--) {
      const sq = squares[i]!;
      const digit = ((Blo & BIT_LO[sq]!) | (Bhi & BIT_HI[sq]!)) !== 0
        ? 1
        : ((Wlo & BIT_LO[sq]!) | (Whi & BIT_HI[sq]!)) !== 0 ? 2 : 0;
      idx = idx * 3 + digit;
    }
    out[ii] = idx;
  }
}

/** Derive patStack[ply+1] from patStack[ply] after `color` plays `sq`. */
function updatePatternIndices(
  ply: number, sq: number, flipsLo: number, flipsHi: number, color: Color,
): void {
  const parent = patStack[ply]!;
  const child = patStack[ply + 1]!;
  child.set(parent);
  // Placed disc: digit 0 -> color. Flipped discs: opponent -> color (±1).
  for (const [ii, pos] of SQUARE_PATTERNS[sq]!) {
    child[ii] = child[ii]! + color * POW3[pos]!;
  }
  const delta = color === BLACK ? -1 : 1;
  let rest = flipsLo;
  while (rest !== 0) {
    const bit = rest & -rest; rest ^= bit;
    const fsq = 31 - Math.clz32(bit);
    for (const [ii, pos] of SQUARE_PATTERNS[fsq]!) {
      child[ii] = child[ii]! + delta * POW3[pos]!;
    }
  }
  rest = flipsHi;
  while (rest !== 0) {
    const bit = rest & -rest; rest ^= bit;
    const fsq = 63 - Math.clz32(bit);
    for (const [ii, pos] of SQUARE_PATTERNS[fsq]!) {
      child[ii] = child[ii]! + delta * POW3[pos]!;
    }
  }
}

/** Pattern evaluation from P's perspective; patIdx = patStack[ply]. */
function evaluatePatternBits(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  empties: number, myMob: number, oppMob: number,
  color: Color, patIdx: Int32Array,
): number {
  const stage = stageOf(64 - empties);
  const offsets = patternOffsets[stage]!;
  const flat = patternFlat!;
  let sum = 0;
  for (let ii = 0; ii < NUM_INSTANCES; ii++) {
    sum += flat[offsets[ii]! + INST_CANON[ii]![patIdx[ii]!]!]!;
  }
  if (color === WHITE) sum = -sum;
  sum += (myMob - oppMob) * patternMobCoef[stage]!;
  // Potential mobility: empty squares adjacent to the opponent's discs.
  const Elo = ~(Plo | Olo);
  const Ehi = ~(Phi | Ohi);
  dilate(Olo, Ohi);
  const myPotential = popcountPair(gmLo & Elo, gmHi & Ehi);
  dilate(Plo, Phi);
  sum += (myPotential - popcountPair(gmLo & Elo, gmHi & Ehi)) * patternPotCoef[stage]!;
  if (myMob === 0 && empties > 0) sum -= 280;
  if (oppMob === 0 && empties > 0) sum += 280;
  return sum;
}

/** Static evaluation dispatch (pattern when enabled and weights present). */
function evaluateBits(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  empties: number, myMob: number, oppMob: number,
  color: Color, ply: number,
): number {
  if (ENGINE_TUNING.patternEval && ensurePatternTables()) {
    const pattern = evaluatePatternBits(
      Plo, Phi, Olo, Ohi, empties, myMob, oppMob, color, patStack[ply]!,
    );
    // Round to an integer: TT scores live in an Int32Array, and a fractional
    // bound truncated toward zero can falsely satisfy a 1-unit null window.
    if (ENGINE_TUNING.patternBlend >= 1) return Math.round(pattern * ENGINE_TUNING.evalScale);
    const heuristic = evaluateHeuristicBits(Plo, Phi, Olo, Ohi, empties, myMob, oppMob);
    return Math.round((ENGINE_TUNING.patternBlend * pattern +
      (1 - ENGINE_TUNING.patternBlend) * heuristic) * ENGINE_TUNING.evalScale);
  }
  return evaluateHeuristicBits(Plo, Phi, Olo, Ohi, empties, myMob, oppMob);
}

/**
 * Static evaluation from `color`'s perspective (~100 units = 1 disc).
 * Kept for compatibility; search uses the bitboard form directly.
 */
export function evaluate(board: Int8Array, color: Color, myMobility?: number, oppMobility?: number): number {
  const { Plo, Phi, Olo, Ohi, empties } = boardToBits(board, color);
  let myMob = myMobility;
  if (myMob === undefined) { genMoves(Plo, Phi, Olo, Ohi); myMob = popcountPair(gmLo, gmHi); }
  let oppMob = oppMobility;
  if (oppMob === undefined) { genMoves(Olo, Ohi, Plo, Phi); oppMob = popcountPair(gmLo, gmHi); }
  if (ENGINE_TUNING.patternEval && ensurePatternTables()) {
    const patIdx = new Int32Array(NUM_INSTANCES);
    patternIndicesFromBoard(board, patIdx);
    const pattern = evaluatePatternBits(Plo, Phi, Olo, Ohi, empties, myMob, oppMob, color, patIdx);
    // Round to an integer: TT scores live in an Int32Array, and a fractional
    // bound truncated toward zero can falsely satisfy a 1-unit null window.
    if (ENGINE_TUNING.patternBlend >= 1) return Math.round(pattern * ENGINE_TUNING.evalScale);
    const heuristic = evaluateHeuristicBits(Plo, Phi, Olo, Ohi, empties, myMob, oppMob);
    return Math.round((ENGINE_TUNING.patternBlend * pattern +
      (1 - ENGINE_TUNING.patternBlend) * heuristic) * ENGINE_TUNING.evalScale);
  }
  return evaluateHeuristicBits(Plo, Phi, Olo, Ohi, empties, myMob, oppMob);
}

// ---- Transposition table + Zobrist ------------------------------------------

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  };
}
const randA = mulberry32(0x9e3779b9);
const randB = mulberry32(0x85ebca6b);
// [colorIndex][sq]; colorIndex 0 = black, 1 = white.
const ZOB_A: Uint32Array[] = [new Uint32Array(64), new Uint32Array(64)];
const ZOB_B: Uint32Array[] = [new Uint32Array(64), new Uint32Array(64)];
for (let c = 0; c < 2; c++) {
  for (let sq = 0; sq < 64; sq++) {
    ZOB_A[c]![sq] = randA();
    ZOB_B[c]![sq] = randB();
  }
}
const ZOB_SIDE_A = randA();
const ZOB_SIDE_B = randB();

// 2-way transposition table in parallel TypedArrays (no per-entry objects,
// so no GC pressure on mobile Safari): each slot holds a depth-preferred
// entry and an always-replace entry, which raises the hit rate versus a
// single-entry table of the same size.
const TT_SLOTS = 1 << 19;
const TT_MASK = TT_SLOTS - 1;
const TT_SIZE = TT_SLOTS * 2;
let ttKey = new Uint32Array(TT_SIZE); // hashB verification
let ttDepth = new Int8Array(TT_SIZE).fill(-1);
let ttFlag = new Uint8Array(TT_SIZE); // 0 exact, 1 lower bound, 2 upper bound
let ttExact = new Uint8Array(TT_SIZE); // 1 if from the exact solver
let ttScore = new Int32Array(TT_SIZE);
let ttMove = new Int8Array(TT_SIZE).fill(-1);

/**
 * Swap the active transposition table. The app uses the default table; the
 * offline A/B harness gives each engine configuration its own table so
 * entries from one evaluation function never contaminate the other.
 */
const ttRegistry = new Map<string, {
  key: Uint32Array; depth: Int8Array; flag: Uint8Array;
  exact: Uint8Array; score: Int32Array; move: Int8Array;
}>();
let ttCurrentId = "default";
export function selectTranspositionTable(id: string): void {
  if (id === ttCurrentId) return;
  ttRegistry.set(ttCurrentId, {
    key: ttKey, depth: ttDepth, flag: ttFlag, exact: ttExact, score: ttScore, move: ttMove,
  });
  const existing = ttRegistry.get(id);
  if (existing) {
    ttKey = existing.key; ttDepth = existing.depth; ttFlag = existing.flag;
    ttExact = existing.exact; ttScore = existing.score; ttMove = existing.move;
  } else {
    ttKey = new Uint32Array(TT_SIZE);
    ttDepth = new Int8Array(TT_SIZE).fill(-1);
    ttFlag = new Uint8Array(TT_SIZE);
    ttExact = new Uint8Array(TT_SIZE);
    ttScore = new Int32Array(TT_SIZE);
    ttMove = new Int8Array(TT_SIZE).fill(-1);
  }
  ttCurrentId = id;
}

/** Forget all transposition-table entries (offline calibration harness). */
export function clearTranspositionTable(): void {
  ttDepth.fill(-1);
}

/** Tuning switches, exposed for the offline benchmark harness (engine-tools).
 *  Defaults are the measured-best configuration (engine-tools/bench-exact.ts). */
export const ENGINE_TUNING = {
  /** Ordering bonus for exact-solver moves inside odd-sized empty regions. */
  parityBonus: 1000,
  /** WLD (win/loss/draw) pre-pass before a full exact solve at the root.
   *  Measured slower at 18 empties, so off by default. */
  wld: false,
  /** Exact-solve heuristic leaves with at most this many empties (0 = off). */
  shallowExactLeaves: 0,
  /** Empties at/below which the exact solver switches to the lightweight loop. */
  shallowEmpties: 4,
  /** Use the learned pattern evaluation instead of the hand-tuned heuristic. */
  patternEval: true,
  /** Blend factor: 1 = pure pattern, 0 = pure heuristic. 0.5 measured
   *  strongest in A/B self-play (engine-tools/match.ts). */
  patternBlend: 0.5,
  /** Output scale for the blended evaluation. The learned pattern values are
   *  ~2.8x the old heuristic's magnitude; 0.4 brings stone-loss displays and
   *  mixing with exact scores back to the ~100 units = 1 disc scale. Search
   *  decisions are invariant to this monotone scaling (MPC constants below
   *  are calibrated at this scale). */
  evalScale: 0.4,
  /** Multi-ProbCut selectivity (0 = off; higher = more pruning).
   *  1.2 measured +19 Elo over 112 games at 150ms/move; 1.6 was negative. */
  mpcSelectivity: 1.2,
  /** Use the precomputed AI opening book at strong levels. Currently OFF:
   *  A/B self-play measured the generated book (800ms/position analysis)
   *  at -19..-50 Elo vs runtime opening search over 56-game matches, so it
   *  stays disabled until a deeper book is generated (engine-tools/gen-book.ts). */
  aiBook: false,
  /** Book-move variety window (units); book scores are quarter-disc
   *  quantized, so keep this below one quantum to play (near-)best only. */
  bookWindow: 12,
};

/** ProbCut residual sigma/bias (engine units) by search depth, for a
 *  depth-4 shallow search: deep ≈ shallow + bias, residual std = sigma.
 *  Calibrated offline (engine-tools/calibrate-mpc.ts; depth 10 measured
 *  bias 31, sigma 139 on 80 midgame positions at evalScale 1, scaled here
 *  by evalScale 0.4). */
const MPC_SIGMA: Record<number, number> = {
  7: 51, 8: 52, 9: 54, 10: 56, 11: 57, 12: 59,
  13: 60, 14: 62, 15: 64, 16: 65, 17: 67, 18: 68,
  19: 70, 20: 72, 21: 73, 22: 75, 23: 76, 24: 78,
};
const MPC_BIAS = 12;

function hashPosition(Plo: number, Phi: number, Olo: number, Ohi: number, color: Color): { a: number; b: number } {
  let a = 0, b = 0;
  const ci = color === BLACK ? 0 : 1;
  const oi = 1 - ci;
  let rest = Plo;
  while (rest !== 0) { const bit = rest & -rest; rest ^= bit; const sq = 31 - Math.clz32(bit); a ^= ZOB_A[ci]![sq]!; b ^= ZOB_B[ci]![sq]!; }
  rest = Phi;
  while (rest !== 0) { const bit = rest & -rest; rest ^= bit; const sq = 63 - Math.clz32(bit); a ^= ZOB_A[ci]![sq]!; b ^= ZOB_B[ci]![sq]!; }
  rest = Olo;
  while (rest !== 0) { const bit = rest & -rest; rest ^= bit; const sq = 31 - Math.clz32(bit); a ^= ZOB_A[oi]![sq]!; b ^= ZOB_B[oi]![sq]!; }
  rest = Ohi;
  while (rest !== 0) { const bit = rest & -rest; rest ^= bit; const sq = 63 - Math.clz32(bit); a ^= ZOB_A[oi]![sq]!; b ^= ZOB_B[oi]![sq]!; }
  if (color === WHITE) {
    a ^= ZOB_SIDE_A;
    b ^= ZOB_SIDE_B;
  }
  return { a: a >>> 0, b: b >>> 0 };
}

// ---- Search -----------------------------------------------------------------

class SearchTimeout extends Error {}

interface SearchContext {
  nodes: number;
  deadline: number;
  /** Hard node cap: bounds search even if the wall clock misbehaves. Set far
   *  above what the time budget allows so it never binds in normal play. */
  nodeLimit: number;
  history: Int32Array[]; // [ply parity][sq]
  killers: Int8Array; // [ply * 2 + slot] -> sq, -1 = none
  /** False inside a ProbCut shallow search (no nested ProbCut). */
  mpcAllowed: boolean;
}

const INF = 1_000_000;
/** Depth at/above which children are ordered by opponent mobility. */
const ORDER_DEPTH = 4;

interface Child {
  sq: number;
  flipsLo: number;
  flipsHi: number;
  nextPlo: number; // opponent to move in child: their discs
  nextPhi: number;
  nextOlo: number;
  nextOhi: number;
  childMovesLo: number; // opponent's legal moves in child (if hasChildMoves)
  childMovesHi: number;
  hasChildMoves: boolean;
  order: number;
}

function makeChildren(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  movesLo: number, movesHi: number,
  ttBestMove: number, exact: boolean, depth: number, ply: number,
  empties: number,
  ctx: SearchContext, orderHint?: Map<number, number>,
): Child[] {
  // Parity ordering (exact solver, late endgame): moves inside odd-sized
  // empty regions tend to preserve parity and prune better, so try them
  // earlier. Region flood-fill is only worth it once regions have separated.
  let oddLo = 0, oddHi = 0;
  if (exact && empties <= 14 && ENGINE_TUNING.parityBonus !== 0) {
    let rlo = ~(Plo | Olo), rhi = ~(Phi | Ohi);
    while ((rlo | rhi) !== 0) {
      let glo: number, ghi: number;
      if (rlo !== 0) { glo = rlo & -rlo; ghi = 0; }
      else { glo = 0; ghi = rhi & -rhi; }
      for (;;) {
        dilate(glo, ghi);
        const nlo = glo | (gmLo & rlo);
        const nhi = ghi | (gmHi & rhi);
        if (nlo === glo && nhi === ghi) break;
        glo = nlo;
        ghi = nhi;
      }
      if (popcountPair(glo, ghi) % 2 === 1) { oddLo |= glo; oddHi |= ghi; }
      rlo ^= glo;
      rhi ^= ghi;
    }
  }
  const children: Child[] = [];
  let restLo = movesLo, restHi = movesHi;
  while ((restLo | restHi) !== 0) {
    let sq: number, bitLo = 0, bitHi = 0;
    if (restLo !== 0) { bitLo = restLo & -restLo; restLo ^= bitLo; sq = 31 - Math.clz32(bitLo); }
    else { bitHi = restHi & -restHi; restHi ^= bitHi; sq = 63 - Math.clz32(bitHi); }
    genFlips(Plo, Phi, Olo, Ohi, bitLo, bitHi);
    const flipsLo = gmLo, flipsHi = gmHi;
    const nextOlo = Plo | bitLo | flipsLo;
    const nextOhi = Phi | bitHi | flipsHi;
    const nextPlo = Olo ^ flipsLo;
    const nextPhi = Ohi ^ flipsHi;
    let childMovesLo = 0, childMovesHi = 0;
    let hasChildMoves = false;
    let order: number;
    if (exact) {
      // Exact solver ordering: fewest opponent replies first, corners first.
      genMoves(nextPlo, nextPhi, nextOlo, nextOhi);
      childMovesLo = gmLo; childMovesHi = gmHi; hasChildMoves = true;
      order = -popcountPair(childMovesLo, childMovesHi) * 1000;
      if (CORNERS.includes(sq)) order += 50000;
      if (sq === ttBestMove) order += 1_000_000;
      if ((childMovesLo | childMovesHi) === 0) order += 20000; // forcing a pass
      if ((bitLo & oddLo) | (bitHi & oddHi)) order += ENGINE_TUNING.parityBonus;
    } else if (orderHint) {
      // Root with previous iteration scores.
      genMoves(nextPlo, nextPhi, nextOlo, nextOhi);
      childMovesLo = gmLo; childMovesHi = gmHi; hasChildMoves = true;
      order = (orderHint.get(sq) ?? POS[sq]! * 20) - popcountPair(childMovesLo, childMovesHi) * 30;
      if (CORNERS.includes(sq)) order += 50000;
    } else {
      order = POS[sq]! * 20 + Math.min(ctx.history[ply & 1]![sq]!, 4000) / 16;
      if (CORNERS.includes(sq)) order += 50000;
      if (sq === ttBestMove) order += 1_000_000;
      else if (sq === ctx.killers[ply * 2] || sq === ctx.killers[ply * 2 + 1]) order += 8000;
      if (depth >= ORDER_DEPTH) {
        genMoves(nextPlo, nextPhi, nextOlo, nextOhi);
        childMovesLo = gmLo; childMovesHi = gmHi; hasChildMoves = true;
        order -= popcountPair(childMovesLo, childMovesHi) * 60;
        if ((childMovesLo | childMovesHi) === 0) order += 20000; // forcing a pass
      }
    }
    children.push({
      sq, flipsLo, flipsHi, nextPlo, nextPhi, nextOlo, nextOhi,
      childMovesLo, childMovesHi, hasChildMoves, order,
    });
  }
  // Insertion sort: child counts are small, avoids comparator-call overhead.
  for (let i = 1; i < children.length; i++) {
    const cur = children[i]!;
    let j = i - 1;
    while (j >= 0 && children[j]!.order < cur.order) {
      children[j + 1] = children[j]!;
      j--;
    }
    children[j + 1] = cur;
  }
  return children;
}

/**
 * Lightweight exact solver for the last few empties: no transposition table,
 * no Zobrist hashing, no child-list allocation — at this size the bookkeeping
 * costs more than the search. Score = disc diff * 100 (+ win bonus), P view.
 */
function solveShallow(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  alpha: number, beta: number, empties: number,
  movesLo: number, movesHi: number, hasMoves: boolean,
  ctx: SearchContext,
): number {
  ctx.nodes++;
  if ((ctx.nodes & 2047) === 0 && (performance.now() > ctx.deadline || ctx.nodes > ctx.nodeLimit)) {
    throw new SearchTimeout();
  }
  let mLo = movesLo, mHi = movesHi;
  if (!hasMoves) {
    genMoves(Plo, Phi, Olo, Ohi);
    mLo = gmLo; mHi = gmHi;
  }
  if ((mLo | mHi) === 0) {
    genMoves(Olo, Ohi, Plo, Phi);
    const oppLo = gmLo, oppHi = gmHi;
    if ((oppLo | oppHi) === 0) {
      const diff = popcountPair(Plo, Phi) - popcountPair(Olo, Ohi);
      return diff * 100 + Math.sign(diff) * 50;
    }
    return -solveShallow(Olo, Ohi, Plo, Phi, -beta, -alpha, empties, oppLo, oppHi, true, ctx);
  }
  let best = -INF;
  let restLo = mLo, restHi = mHi;
  // Corners first: they dominate the last-empties tactics.
  for (let pass = 0; pass < 2; pass++) {
    let rLo = pass === 0 ? restLo & CORNER_LO : restLo & ~CORNER_LO;
    let rHi = pass === 0 ? restHi & CORNER_HI : restHi & ~CORNER_HI;
    while ((rLo | rHi) !== 0) {
      let bitLo = 0, bitHi = 0;
      if (rLo !== 0) { bitLo = rLo & -rLo; rLo ^= bitLo; }
      else { bitHi = rHi & -rHi; rHi ^= bitHi; }
      genFlips(Plo, Phi, Olo, Ohi, bitLo, bitHi);
      const flipsLo = gmLo, flipsHi = gmHi;
      const score = -solveShallow(
        Olo ^ flipsLo, Ohi ^ flipsHi,
        Plo | bitLo | flipsLo, Phi | bitHi | flipsHi,
        -beta, -alpha, empties - 1, 0, 0, false, ctx,
      );
      if (score > best) best = score;
      if (best > alpha) alpha = best;
      if (alpha >= beta) return best;
    }
  }
  return best;
}

/**
 * Negamax with PVS. Score from P's perspective.
 * `exact`: search to terminal, return final disc diff * 100 (+ win bonus).
 * `myMovesLo/Hi`: legal moves for P if the parent already computed them.
 */
function negamax(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  color: Color,
  depth: number,
  alpha: number,
  beta: number,
  exact: boolean,
  ply: number,
  hashA: number,
  hashB: number,
  empties: number,
  myMovesLo: number,
  myMovesHi: number,
  hasMyMoves: boolean,
  ctx: SearchContext,
): number {
  ctx.nodes++;
  if ((ctx.nodes & 2047) === 0 && (performance.now() > ctx.deadline || ctx.nodes > ctx.nodeLimit)) {
    throw new SearchTimeout();
  }

  let movesLo = myMovesLo, movesHi = myMovesHi;
  if (!hasMyMoves) {
    genMoves(Plo, Phi, Olo, Ohi);
    movesLo = gmLo; movesHi = gmHi;
  }
  if ((movesLo | movesHi) === 0) {
    genMoves(Olo, Ohi, Plo, Phi);
    const oppLo = gmLo, oppHi = gmHi;
    if ((oppLo | oppHi) === 0) {
      const diff = popcountPair(Plo, Phi) - popcountPair(Olo, Ohi);
      return diff * 100 + Math.sign(diff) * 50;
    }
    if (!exact && depth <= 0) return evaluateBits(Plo, Phi, Olo, Ohi, empties, 0, popcountPair(oppLo, oppHi), color, ply);
    if (!exact && ENGINE_TUNING.patternEval) patStack[ply + 1]!.set(patStack[ply]!); // pass: board unchanged
    return -negamax(
      Olo, Ohi, Plo, Phi, opponent(color), exact ? depth : depth - 1, -beta, -alpha, exact,
      ply + 1, hashA ^ ZOB_SIDE_A, hashB ^ ZOB_SIDE_B, empties, oppLo, oppHi, true, ctx,
    );
  }
  if (!exact && depth <= 0) {
    if (empties <= ENGINE_TUNING.shallowExactLeaves) {
      return solveShallow(Plo, Phi, Olo, Ohi, alpha, beta, empties, movesLo, movesHi, true, ctx);
    }
    genMoves(Olo, Ohi, Plo, Phi);
    return evaluateBits(Plo, Phi, Olo, Ohi, empties, popcountPair(movesLo, movesHi), popcountPair(gmLo, gmHi), color, ply);
  }
  if (exact && empties <= ENGINE_TUNING.shallowEmpties) {
    return solveShallow(Plo, Phi, Olo, Ohi, alpha, beta, empties, movesLo, movesHi, true, ctx);
  }

  // Transposition table probe (2-way). The exact solver only trusts exact
  // entries; heuristic search may also reuse exact scores (same scale, and
  // strictly more accurate).
  const ttBase = (hashA & TT_MASK) * 2;
  let ttBestMove = -1;
  for (let e = ttBase; e < ttBase + 2; e++) {
    if (ttDepth[e]! >= 0 && ttKey[e] === hashB) {
      ttBestMove = ttMove[e]!;
      if ((ttDepth[e]! >= depth || ttExact[e] === 1) && (!exact || ttExact[e] === 1)) {
        const s = ttScore[e]!;
        const flag = ttFlag[e]!;
        if (flag === 0) return s;
        if (flag === 1 && s >= beta) return s;
        if (flag === 2 && s <= alpha) return s;
      }
      break;
    }
  }

  // Multi-ProbCut: a shallow search (depth-4) statistically predicts the
  // deep value; if it lands far outside the window, prune without the deep
  // search. Sigma is calibrated offline (engine-tools/calibrate-mpc.ts);
  // selectivity scales the margin (higher = more pruning, more risk).
  if (
    !exact && ctx.mpcAllowed && ENGINE_TUNING.mpcSelectivity > 0 &&
    depth >= 7 && beta - alpha <= 1 && empties > depth
  ) {
    const margin = Math.round(ENGINE_TUNING.mpcSelectivity * (MPC_SIGMA[depth] ?? 56));
    const hiThreshold = beta - MPC_BIAS + margin;
    const loThreshold = alpha - MPC_BIAS - margin;
    ctx.mpcAllowed = false;
    try {
      const hi = negamax(
        Plo, Phi, Olo, Ohi, color, depth - 4, hiThreshold - 1, hiThreshold,
        false, ply, hashA, hashB, empties, movesLo, movesHi, true, ctx,
      );
      if (hi >= hiThreshold) return beta;
      const lo = negamax(
        Plo, Phi, Olo, Ohi, color, depth - 4, loThreshold, loThreshold + 1,
        false, ply, hashA, hashB, empties, movesLo, movesHi, true, ctx,
      );
      if (lo <= loThreshold) return alpha;
    } finally {
      ctx.mpcAllowed = true;
    }
  }

  const children = makeChildren(Plo, Phi, Olo, Ohi, movesLo, movesHi, ttBestMove, exact, depth, ply, empties, ctx);

  const ci = color === BLACK ? 0 : 1;
  const oi = 1 - ci;
  const alphaOrig = alpha;
  let best = -INF;
  let bestSq = children[0]!.sq;

  for (let i = 0; i < children.length; i++) {
    const ch = children[i]!;
    // Child hash: placed disc + flipped discs change colour, side flips.
    let childHashA = hashA ^ ZOB_A[ci]![ch.sq]! ^ ZOB_SIDE_A;
    let childHashB = hashB ^ ZOB_B[ci]![ch.sq]! ^ ZOB_SIDE_B;
    let frest = ch.flipsLo;
    while (frest !== 0) {
      const bit = frest & -frest; frest ^= bit;
      const fsq = 31 - Math.clz32(bit);
      childHashA ^= ZOB_A[ci]![fsq]! ^ ZOB_A[oi]![fsq]!;
      childHashB ^= ZOB_B[ci]![fsq]! ^ ZOB_B[oi]![fsq]!;
    }
    frest = ch.flipsHi;
    while (frest !== 0) {
      const bit = frest & -frest; frest ^= bit;
      const fsq = 63 - Math.clz32(bit);
      childHashA ^= ZOB_A[ci]![fsq]! ^ ZOB_A[oi]![fsq]!;
      childHashB ^= ZOB_B[ci]![fsq]! ^ ZOB_B[oi]![fsq]!;
    }
    if (!exact && ENGINE_TUNING.patternEval) updatePatternIndices(ply, ch.sq, ch.flipsLo, ch.flipsHi, color);
    let score: number;
    if (i === 0) {
      score = -negamax(ch.nextPlo, ch.nextPhi, ch.nextOlo, ch.nextOhi, opponent(color), depth - 1, -beta, -alpha,
        exact, ply + 1, childHashA, childHashB, empties - 1, ch.childMovesLo, ch.childMovesHi, ch.hasChildMoves, ctx);
    } else {
      // Null-window search, re-search if it beats alpha inside the window.
      // Late moves are first probed at reduced depth (LMR, heuristic only);
      // any reduced search that beats alpha is re-searched at full depth
      // before its score is trusted, including fail-highs in null windows.
      const reduction =
        !exact && depth >= 5 && i >= 4 && ch.sq !== ttBestMove && !CORNERS.includes(ch.sq)
          ? i >= 9 ? 2 : 1
          : 0;
      score = -negamax(ch.nextPlo, ch.nextPhi, ch.nextOlo, ch.nextOhi, opponent(color), depth - 1 - reduction, -alpha - 1, -alpha,
        exact, ply + 1, childHashA, childHashB, empties - 1, ch.childMovesLo, ch.childMovesHi, ch.hasChildMoves, ctx);
      if (score > alpha && reduction > 0) {
        score = -negamax(ch.nextPlo, ch.nextPhi, ch.nextOlo, ch.nextOhi, opponent(color), depth - 1, -alpha - 1, -alpha,
          exact, ply + 1, childHashA, childHashB, empties - 1, ch.childMovesLo, ch.childMovesHi, ch.hasChildMoves, ctx);
      }
      if (score > alpha && score < beta) {
        score = -negamax(ch.nextPlo, ch.nextPhi, ch.nextOlo, ch.nextOhi, opponent(color), depth - 1, -beta, -alpha,
          exact, ply + 1, childHashA, childHashB, empties - 1, ch.childMovesLo, ch.childMovesHi, ch.hasChildMoves, ctx);
      }
    }
    if (score > best) {
      best = score;
      bestSq = ch.sq;
    }
    if (best > alpha) alpha = best;
    if (alpha >= beta) {
      ctx.history[ply & 1]![ch.sq]! += depth * depth;
      if (ctx.killers[ply * 2] !== ch.sq) {
        ctx.killers[ply * 2 + 1] = ctx.killers[ply * 2]!;
        ctx.killers[ply * 2] = ch.sq;
      }
      break;
    }
  }

  // Store in TT: update the matching entry if present; otherwise take the
  // depth-preferred slot when this search is at least as deep, else the
  // always-replace slot. A heuristic entry never evicts an exact entry for
  // the same position (nor the depth-preferred exact entry of another).
  let storeIdx = ttBase + 1;
  if (ttDepth[ttBase]! >= 0 && ttKey[ttBase] === hashB) storeIdx = ttBase;
  else if (ttDepth[ttBase + 1]! >= 0 && ttKey[ttBase + 1] === hashB) storeIdx = ttBase + 1;
  else if (depth >= ttDepth[ttBase]! && (exact || ttExact[ttBase] === 0 || ttDepth[ttBase]! < 0)) storeIdx = ttBase;
  const evictingOwnExact =
    ttDepth[storeIdx]! >= 0 && ttKey[storeIdx] === hashB && ttExact[storeIdx] === 1 && !exact;
  if (!evictingOwnExact) {
    ttKey[storeIdx] = hashB;
    ttDepth[storeIdx] = depth;
    ttFlag[storeIdx] = best <= alphaOrig ? 2 : best >= beta ? 1 : 0;
    ttExact[storeIdx] = exact ? 1 : 0;
    ttScore[storeIdx] = best;
    ttMove[storeIdx] = bestSq;
  }
  return best;
}

export interface AiChoice {
  move: number;
  /** Score from the mover's perspective, ~100 units = 1 disc. */
  score: number;
  depthReached: number;
  exact: boolean;
  nodes: number;
  /** Principal variation (squares, -1 = pass), starting with `move`. */
  pv?: number[];
  /** How the move was chosen, for the thinking display. */
  source?: "search" | "exact" | "book" | "forced" | "random";
}

/** Intermediate search state, yielded between iterative-deepening rounds. */
export interface SearchProgress {
  depth: number;
  /** Score from the mover's perspective, ~100 units = 1 disc. */
  score: number;
  move: number;
  pv: number[];
  exact: boolean;
}

/** Convert an engine score to disc equivalents (exact scores carry a win bonus). */
export function scoreToDiscs(score: number, exact: boolean): number {
  return exact ? (score - Math.sign(score) * 50) / 100 : score / 100;
}

export interface LevelSpec {
  /** Max iterative-deepening depth in midgame. */
  depth: number;
  /** Time budget per move (ms) for iterative deepening. */
  timeMs: number;
  /** Solve exactly when empties <= this. */
  exactEmpties: number;
  /** Time budget for exact solve (ms); falls back to depth search on timeout. */
  exactTimeMs: number;
  /** Randomness: pick uniformly among moves within this many units of best (0 = none). */
  blunderWindow: number;
  /** Probability of playing a uniformly random legal move. */
  randomRate: number;
  /** Opening variety: while discs <= openingDiscs, pick weighted-random among
   *  moves within this many units of best (0 = always best). */
  openingWindow: number;
  openingDiscs: number;
  /** Above exactEmpties up to this, first secure a heuristic move, then spend
   *  exactAttemptMs trying to solve exactly; keep the heuristic move on timeout. */
  exactAttemptEmpties: number;
  exactAttemptMs: number;
  preExactMs: number;
  /**
   * "Same level as you" opponent (level 5): instead of always playing the
   * search's best move, sample the move from the calibrated loss
   * distribution in MIRROR_BANDS (see pickMirror). Requires full-window
   * candidate scores in both heuristic and exact search.
   */
  mirror?: boolean;
}

export type AiLevel = 1 | 2 | 3 | 4 | 5;

/** Display name for a stored level (5 = the calibrated same-level AI). */
export function levelDisplayName(level: number): string {
  return level === 5 ? "あなたと同じレベル" : `Lv${level}`;
}

/**
 * Reconstruct the principal variation after a root search by following
 * transposition-table best moves. Every step is legality-checked; the line
 * stops where the table has no usable entry. -1 marks a pass.
 */
function pvFromBits(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  color: Color, firstMove: number, maxLen = 9, extend = false,
  extendUntil = 5, extendDeadline = Infinity, exactExtend = false,
): number[] {
  const pv: number[] = [];
  let pLo = Plo, pHi = Phi, oLo = Olo, oHi = Ohi;
  let side = color;
  let move = firstMove;
  for (let step = 0; step < maxLen; step++) {
    genMoves(pLo, pHi, oLo, oHi);
    const movesLo = gmLo, movesHi = gmHi;
    if ((movesLo | movesHi) === 0) {
      genMoves(oLo, oHi, pLo, pHi);
      if ((gmLo | gmHi) === 0) break;
      pv.push(-1);
      [pLo, oLo] = [oLo, pLo];
      [pHi, oHi] = [oHi, pHi];
      side = opponent(side);
      move = -2; // look up from TT next iteration
      continue;
    }
    if (move < 0) {
      const { a, b } = hashPosition(pLo, pHi, oLo, oHi, side);
      const base = (a & TT_MASK) * 2;
      move = -1;
      // Prefer the deeper / exact slot when both match.
      let bestDepth = -1;
      for (let e = base; e < base + 2; e++) {
        if (ttDepth[e]! >= 0 && ttKey[e] === b) {
          const d = ttDepth[e]! + (ttExact[e] === 1 ? 1000 : 0);
          if (d > bestDepth) { bestDepth = d; move = ttMove[e]!; }
        }
      }
      if (move < 0 || ((movesLo & BIT_LO[move]!) | (movesHi & BIT_HI[move]!)) === 0) {
        // TT entry was overwritten during the deep search: extend the line
        // with a quick shallow search so the displayed PV stays useful.
        if (!extend || pv.length >= extendUntil) break;
        if (performance.now() >= extendDeadline) break;
        const empties = 64 - popcountPair(pLo, pHi) - popcountPair(oLo, oHi);
        // In an exact analysis the extension must also solve exactly, or
        // the line would not match the exact score it is shown with.
        const exactSearch = exactExtend || empties <= 16;
        try {
          const res = searchRoot(
            pLo, pHi, oLo, oHi, side,
            exactSearch ? empties : 5,
            exactSearch,
            Math.min(performance.now() + 80, extendDeadline),
            empties,
            { nodeLimit: 400_000 },
          );
          move = res.move;
        } catch {
          break;
        }
        // Never trust an unchecked root result (deadline/node caps).
        if (move < 0 || ((movesLo & BIT_LO[move]!) | (movesHi & BIT_HI[move]!)) === 0) break;
      }
    }
    pv.push(move);
    genFlips(pLo, pHi, oLo, oHi, BIT_LO[move]!, BIT_HI[move]!);
    const flipsLo = gmLo, flipsHi = gmHi;
    const nextOLo = pLo | BIT_LO[move]! | flipsLo;
    const nextOHi = pHi | BIT_HI[move]! | flipsHi;
    pLo = oLo ^ flipsLo;
    pHi = oHi ^ flipsHi;
    oLo = nextOLo;
    oHi = nextOHi;
    side = opponent(side);
    move = -2;
  }
  return pv;
}

function pvFromBoard(board: Int8Array, color: Color, firstMove: number): number[] {
  const { Plo, Phi, Olo, Ohi } = boardToBits(board, color);
  return pvFromBits(Plo, Phi, Olo, Ohi, color, firstMove, 9, true);
}

export const LEVELS: Record<AiLevel, LevelSpec> = {
  // Lv1 初級: shallow + mistakes
  1: { depth: 2, timeMs: 150, exactEmpties: 6, exactTimeMs: 250, blunderWindow: 600, randomRate: 0.2, openingWindow: 0, openingDiscs: 0, exactAttemptEmpties: 6, exactAttemptMs: 0, preExactMs: 0 },
  // Lv2 中級
  2: { depth: 8, timeMs: 400, exactEmpties: 10, exactTimeMs: 600, blunderWindow: 80, randomRate: 0, openingWindow: 0, openingDiscs: 0, exactAttemptEmpties: 10, exactAttemptMs: 0, preExactMs: 0 },
  // Lv3 上級: deep search + exact solve in the endgame
  3: { depth: 20, timeMs: 1500, exactEmpties: 16, exactTimeMs: 3000, blunderWindow: 0, randomRate: 0, openingWindow: 45, openingDiscs: 12, exactAttemptEmpties: 17, exactAttemptMs: 1500, preExactMs: 700 },
  // Lv4 最強: deepest + earliest exact solve. Thresholds from measured solve
  // times (engine-tools/bench-exact.ts: 18 empties median ~0.7s, max ~2.5s
  // on desktop Bun; budgets leave headroom for slower phone CPUs, and a
  // timed-out attempt keeps the secured heuristic move).
  4: { depth: 24, timeMs: 3000, exactEmpties: 17, exactTimeMs: 4000, blunderWindow: 0, randomRate: 0, openingWindow: 28, openingDiscs: 12, exactAttemptEmpties: 18, exactAttemptMs: 2500, preExactMs: 900 },
  // Lv5 あなたと同じレベル: search strength matches the calibration
  // measurement (deep heuristic search, exact solve at <=16 empties), and
  // the move is sampled from the user's measured loss distribution
  // (MIRROR_BANDS) instead of always taking the best move. This is NOT a
  // claim of any external rating: it reproduces the disc-loss profile of
  // the user's saved Othello Quest 5-minute games.
  5: { depth: 14, timeMs: 1200, exactEmpties: 16, exactTimeMs: 4000, blunderWindow: 0, randomRate: 0, openingWindow: 45, openingDiscs: 12, exactAttemptEmpties: 16, exactAttemptMs: 0, preExactMs: 0, mirror: true },
};

interface RootResult {
  move: number;
  score: number;
  nodes: number;
  scored: Array<{ move: number; score: number }>;
}

/**
 * Root search at fixed depth. With `fullScores`, every move gets a full-window
 * score (needed for blunder/opening-variety selection); otherwise PVS with an
 * optional aspiration window around `aspiration` (previous iteration score).
 */
function searchRoot(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  color: Color,
  depth: number,
  exact: boolean,
  deadline: number,
  empties: number,
  opts: { fullScores?: boolean; aspiration?: number | null; orderHint?: Map<number, number>; nodeLimit?: number } = {},
): RootResult {
  const ctx: SearchContext = {
    nodes: 0,
    deadline,
    nodeLimit: opts.nodeLimit ?? 50_000_000,
    history: [new Int32Array(64), new Int32Array(64)],
    killers: new Int8Array(256).fill(-1),
    mpcAllowed: true,
  };
  const { a: hashA, b: hashB } = hashPosition(Plo, Phi, Olo, Ohi, color);
  setPatternIndices(Plo, Phi, Olo, Ohi, color, 0);
  genMoves(Plo, Phi, Olo, Ohi);
  const movesLo = gmLo, movesHi = gmHi;
  const ci = color === BLACK ? 0 : 1;
  const oi = 1 - ci;

  const children = makeChildren(
    Plo, Phi, Olo, Ohi, movesLo, movesHi, -1, exact, depth, 0, empties, ctx,
    exact ? undefined : (opts.orderHint ?? new Map()),
  );

  const runWindow = (alpha: number, beta: number): { scored: Array<{ move: number; score: number }>; best: number } => {
    const scored: Array<{ move: number; score: number }> = [];
    let best = -INF;
    let a = alpha;
    for (let i = 0; i < children.length; i++) {
      const ch = children[i]!;
      let childHashA = hashA ^ ZOB_A[ci]![ch.sq]! ^ ZOB_SIDE_A;
      let childHashB = hashB ^ ZOB_B[ci]![ch.sq]! ^ ZOB_SIDE_B;
      let frest = ch.flipsLo;
      while (frest !== 0) {
        const bit = frest & -frest; frest ^= bit;
        const fsq = 31 - Math.clz32(bit);
        childHashA ^= ZOB_A[ci]![fsq]! ^ ZOB_A[oi]![fsq]!;
        childHashB ^= ZOB_B[ci]![fsq]! ^ ZOB_B[oi]![fsq]!;
      }
      frest = ch.flipsHi;
      while (frest !== 0) {
        const bit = frest & -frest; frest ^= bit;
        const fsq = 63 - Math.clz32(bit);
        childHashA ^= ZOB_A[ci]![fsq]! ^ ZOB_A[oi]![fsq]!;
        childHashB ^= ZOB_B[ci]![fsq]! ^ ZOB_B[oi]![fsq]!;
      }
      if (!exact && ENGINE_TUNING.patternEval) updatePatternIndices(0, ch.sq, ch.flipsLo, ch.flipsHi, color);
      let score: number;
      if (opts.fullScores || i === 0) {
        score = -negamax(ch.nextPlo, ch.nextPhi, ch.nextOlo, ch.nextOhi, opponent(color), depth - 1,
          opts.fullScores ? -INF : -beta, opts.fullScores ? INF : -a,
          exact, 1, childHashA, childHashB, empties - 1, ch.childMovesLo, ch.childMovesHi, ch.hasChildMoves, ctx);
      } else {
        score = -negamax(ch.nextPlo, ch.nextPhi, ch.nextOlo, ch.nextOhi, opponent(color), depth - 1, -a - 1, -a,
          exact, 1, childHashA, childHashB, empties - 1, ch.childMovesLo, ch.childMovesHi, ch.hasChildMoves, ctx);
        if (score > a && score < beta) {
          score = -negamax(ch.nextPlo, ch.nextPhi, ch.nextOlo, ch.nextOhi, opponent(color), depth - 1, -beta, -a,
            exact, 1, childHashA, childHashB, empties - 1, ch.childMovesLo, ch.childMovesHi, ch.hasChildMoves, ctx);
        }
      }
      scored.push({ move: ch.sq, score });
      if (score > best) best = score;
      if (!opts.fullScores && best > a) a = best;
    }
    return { scored, best };
  };

  let result: { scored: Array<{ move: number; score: number }>; best: number };
  if (exact && !opts.fullScores && empties >= 18 && ENGINE_TUNING.wld) {
    // WLD pre-pass: settle win/draw/loss with a narrow window first (score
    // scale: win >= 250, draw = 0, loss <= -250), then solve the disc
    // difference inside the narrowed window. The TT retains the WLD search.
    const wld = runWindow(-100, 100);
    if (wld.best >= 100) result = runWindow(100, INF);
    else if (wld.best <= -100) result = runWindow(-INF, -100);
    else result = runWindow(-INF, INF);
  } else if (!opts.fullScores && opts.aspiration != null && depth >= 4 && !exact) {
    const lo = opts.aspiration - 140;
    const hi = opts.aspiration + 140;
    result = runWindow(lo, hi);
    if (result.best <= lo || result.best >= hi) {
      // Aspiration failed: re-search with a full window (TT makes it cheap).
      result = runWindow(-INF, INF);
    }
  } else {
    result = runWindow(-INF, INF);
  }
  const scored = result.scored.sort((x, y) => y.score - x.score);
  return { move: scored[0]!.move, score: scored[0]!.score, nodes: ctx.nodes, scored };
}

/**
 * Loss-distribution bands for the same-level AI, calibrated 2026-12-22 from
 * the user's 25 saved Othello Quest 5-minute games (694 user moves; losses
 * measured with a deep heuristic search above 16 empties and exact solving
 * at <=16, via engine-tools/measure-user.ts). Measured profile: opening /
 * middlegame is solid (mean loss ~0.3 discs, ~75% near-best, almost never
 * >=3), while the exact endgame is bimodal (~74% best move, but ~16% of
 * moves lose >=6 discs, mean ~2.5). A plain softmax over candidate losses
 * cannot reproduce that bimodality, so each band mixes a softmax component
 * (temperature in discs) with a blunder component (Gaussian over losses
 * >=1.5 discs, mu=10, sigma=7) taken with probability `blunderRate`.
 * Parameters were fit by simulating the picker over the candidate-loss
 * sets of the user's actual positions; see DATA-PLAN.md for the fit table.
 */
interface MirrorBand {
  /** Softmax temperature over candidate losses, in discs. */
  temperature: number;
  /** Probability of drawing from the blunder component instead. */
  blunderRate: number;
}
function mirrorBand(empties: number): MirrorBand {
  if (empties > 24) return { temperature: 0.45, blunderRate: 0.02 };
  if (empties > 16) return { temperature: 0.7, blunderRate: 0.08 };
  if (empties > 10) return { temperature: 2, blunderRate: 0.25 };
  return { temperature: 2, blunderRate: 0.2 };
}

/** Sample a move from the calibrated loss distribution (level 5). */
function pickMirror(res: RootResult, empties: number, depthReached: number, exact: boolean): AiChoice {
  const source = exact ? "exact" as const : "search" as const;
  if (res.scored.length <= 1) {
    return { move: res.move, score: res.score, depthReached, exact, nodes: res.nodes, source };
  }
  const band = mirrorBand(empties);
  const bestDiscs = scoreToDiscs(res.score, exact);
  const losses = res.scored.map((s) => Math.max(0, bestDiscs - scoreToDiscs(s.score, exact)));
  const softmax = (temperature: number): number[] => {
    const weights = losses.map((loss) => Math.exp(-loss / temperature));
    const total = weights.reduce((a, b) => a + b, 0);
    return weights.map((w) => w / total);
  };
  const nearBest = softmax(band.temperature);
  let probabilities = nearBest;
  if (band.blunderRate > 0) {
    // Blunder component: plausible-looking large losses (mu 10 discs).
    // When no candidate loses >=1.5 discs there is nothing to blunder
    // into, so it falls back to a tight softmax (as in the calibration).
    const weights = losses.map((loss) =>
      loss < 1.5 ? 0 : Math.exp(-((loss - 10) ** 2) / (2 * 7 * 7)),
    );
    const total = weights.reduce((a, b) => a + b, 0);
    const blunder = total > 0 ? weights.map((w) => w / total) : softmax(0.5);
    probabilities = losses.map(
      (_, i) => (1 - band.blunderRate) * nearBest[i]! + band.blunderRate * blunder[i]!,
    );
  }
  let r = Math.random();
  for (let i = 0; i < probabilities.length; i++) {
    r -= probabilities[i]!;
    if (r <= 0) {
      const pick = res.scored[i]!;
      return { move: pick.move, score: pick.score, depthReached, exact, nodes: res.nodes, source };
    }
  }
  const last = res.scored[res.scored.length - 1]!;
  return { move: last.move, score: last.score, depthReached, exact, nodes: res.nodes, source };
}

function pickWithBlunder(
  res: RootResult, spec: LevelSpec, depthReached: number, exact: boolean, empties: number,
): AiChoice {
  if (spec.mirror) return pickMirror(res, empties, depthReached, exact);
  const source = exact ? "exact" as const : "search" as const;
  if (spec.blunderWindow > 0 && res.scored.length > 1) {
    const candidates = res.scored.filter((s) => s.score >= res.score - spec.blunderWindow);
    const pick = candidates[Math.floor(Math.random() * candidates.length)]!;
    return { move: pick.move, score: pick.score, depthReached, exact, nodes: res.nodes, source };
  }
  return { move: res.move, score: res.score, depthReached, exact, nodes: res.nodes, source };
}

/** Weighted-random pick among near-best opening moves (variety, not weakness). */
function pickOpening(res: RootResult, window: number, depthReached: number): AiChoice {
  const candidates = res.scored.filter((s) => s.score >= res.score - window);
  if (candidates.length <= 1) {
    return { move: res.move, score: res.score, depthReached, exact: false, nodes: res.nodes };
  }
  const weights = candidates.map((s) => Math.exp(-(res.score - s.score) / 16));
  const total = weights.reduce((a, b) => a + b, 0);
  let r = Math.random() * total;
  for (let i = 0; i < candidates.length; i++) {
    r -= weights[i]!;
    if (r <= 0) {
      return { move: candidates[i]!.move, score: candidates[i]!.score, depthReached, exact: false, nodes: res.nodes };
    }
  }
  const last = candidates[candidates.length - 1]!;
  return { move: last.move, score: last.score, depthReached, exact: false, nodes: res.nodes };
}


/**
 * Exact solve in node-budgeted chunks, yielding between chunks so the UI
 * can paint / respond during a multi-second solve. A chunk that hits its
 * node cap is retried with a larger cap; the transposition table retains
 * completed subtrees, so retries are cheap. Throws SearchTimeout when the
 * overall deadline passes — callers then use their secured heuristic move.
 */
function* searchExactChunked(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  color: Color, empties: number, budgetMs: number,
  fullScores = false,
): Generator<undefined, RootResult> {
  const deadline = performance.now() + budgetMs;
  let nodeLimit = 150_000;
  for (;;) {
    try {
      return searchRoot(Plo, Phi, Olo, Ohi, color, empties, true, deadline, empties, { nodeLimit, fullScores });
    } catch (e) {
      if (!(e instanceof SearchTimeout)) throw e;
      // Total node cap beside the deadline, so a stalled clock cannot make
      // the chunked exact solve run unbounded.
      if (performance.now() >= deadline || nodeLimit > Math.max(2_000_000, budgetMs * 3500)) throw e;
      yield;
      nodeLimit *= 3;
    }
  }
}

interface SearchPlan {
  spec: LevelSpec;
  /** Opening variety applies (early game, strong levels). */
  opening: boolean;
  /** Played move squares so far, for opening-book lookup. */
  history?: number[];
}

/**
 * Core move choice shared by sync/async variants, as a generator that yields
 * between iterative-deepening rounds so the async variant can let the UI paint.
 * Every path returns a legal move: timed-out rounds/attempts are discarded in
 * favour of an already-secured heuristic move, and the shallowest searches
 * run without a deadline (their node counts are trivially bounded).
 */
function* chooseMoveGen(
  board: Int8Array,
  color: Color,
  plan: SearchPlan,
): Generator<SearchProgress | undefined, AiChoice> {
  const { spec } = plan;
  const { Plo, Phi, Olo, Ohi, empties } = boardToBits(board, color);
  genMoves(Plo, Phi, Olo, Ohi);
  const movesLo = gmLo, movesHi = gmHi;
  if ((movesLo | movesHi) === 0) throw new Error("chooseMove: no legal moves");
  const moveList: number[] = [];
  let rest = movesLo;
  while (rest !== 0) { const bit = rest & -rest; rest ^= bit; moveList.push(31 - Math.clz32(bit)); }
  rest = movesHi;
  while (rest !== 0) { const bit = rest & -rest; rest ^= bit; moveList.push(63 - Math.clz32(bit)); }
  if (moveList.length === 1) {
    // Forced move: answer immediately, no search at all.
    return { move: moveList[0]!, score: 0, depthReached: 0, exact: false, nodes: 0, pv: [moveList[0]!], source: "forced" };
  }
  if (spec.randomRate > 0 && Math.random() < spec.randomRate) {
    return {
      move: moveList[Math.floor(Math.random() * moveList.length)]!,
      score: 0, depthReached: 0, exact: false, nodes: 0, source: "random",
    };
  }

  // AI opening book (strong levels only): precomputed deep-search moves for
  // joseki positions and one-ply deviations, up to 22 discs. Weighted pick
  // among near-best book moves keeps some variety.
  if (spec.openingWindow > 0 && 64 - empties <= 22 && ENGINE_TUNING.aiBook) {
    const entries = bookMoves(board, color)?.filter((e) => moveList.includes(e.move));
    if (entries && entries.length > 0) {
      const bestScore = entries[0]!.score;
      const candidates = entries.filter((e) => e.score >= bestScore - ENGINE_TUNING.bookWindow);
      const weights = candidates.map((e) => Math.exp(-(bestScore - e.score) / 16));
      const total = weights.reduce((a, b) => a + b, 0);
      let r = Math.random() * total;
      let pick = candidates[candidates.length - 1]!;
      for (let i = 0; i < candidates.length; i++) {
        r -= weights[i]!;
        if (r <= 0) { pick = candidates[i]!; break; }
      }
      return {
        // Book scores are stored in display units (analyzePosition output,
        // quarter-disc quantised in book.ts); no rescaling here.
        move: pick.move, score: pick.score,
        depthReached: 0, exact: false, nodes: 0, source: "book",
      };
    }
  }

  // Exact endgame solve; on timeout fall through to heuristic search with a
  // reduced budget so total thinking time stays bounded. A failed exact
  // solve is never retried via the attempt path below.
  let fallbackBudget = spec.timeMs;
  let exactFailed = false;
  if (empties <= spec.exactEmpties) {
    try {
      const res = yield* searchExactChunked(Plo, Phi, Olo, Ohi, color, empties, spec.exactTimeMs, spec.mirror === true);
      return pickWithBlunder(res, spec, empties, true, empties);
    } catch (e) {
      if (!(e instanceof SearchTimeout)) throw e;
      exactFailed = true;
      fallbackBudget = Math.min(spec.timeMs, 800);
      yield;
    }
  }

  // Opening variety: full-window scores at a solid depth, weighted pick among
  // near-best moves. Positions this early are cheap to search deeply.
  if (plan.opening && spec.openingWindow > 0) {
    const deadline = performance.now() + spec.timeMs;
    let best: RootResult | null = null;
    let depthReached = 0;
    for (let depth = 4; depth <= 10; depth++) {
      try {
        best = searchRoot(Plo, Phi, Olo, Ohi, color, depth, false, depth === 4 ? Infinity : deadline, empties, { fullScores: true, nodeLimit: Math.max(300_000, spec.timeMs * 1200) });
        depthReached = depth;
      } catch (e) {
        if (e instanceof SearchTimeout) break;
        throw e;
      }
      if (performance.now() > deadline) break;
      yield { depth: depthReached, score: best.score, move: best.move, pv: pvFromBits(Plo, Phi, Olo, Ohi, color, best.move), exact: false };
    }
    if (best) {
      // Opening book: while the game is inside the joseki book, choose among
      // book moves (weighted toward the engine's favourite book move) so the
      // AI follows named joseki instead of drifting out of the book.
      const book = plan.history ? nextBookMoves(plan.history) : [];
      const bookScored = best.scored.filter((s) => book.includes(s.move));
      // Follow the book only when its best move is not clearly worse than
      // the engine's best (the expanded book contains some dubious lines).
      // The same-level AI leaves the book occasionally, like the user does
      // (measured book adherence ~92% where a book move exists).
      const mirrorDeviates = spec.mirror === true && Math.random() < 0.1;
      if (!mirrorDeviates && bookScored.length > 0 && bookScored[0]!.score >= best.score - 120) {
        const bestBookScore = bookScored[0]!.score;
        const candidates = bookScored.filter((s) => s.score >= bestBookScore - spec.openingWindow);
        const weights = candidates.map((s) => Math.exp(-(bestBookScore - s.score) / 16));
        const total = weights.reduce((a, b) => a + b, 0);
        let r = Math.random() * total;
        let pick = candidates[candidates.length - 1]!;
        for (let i = 0; i < candidates.length; i++) {
          r -= weights[i]!;
          if (r <= 0) { pick = candidates[i]!; break; }
        }
        return { move: pick.move, score: pick.score, depthReached, exact: false, nodes: best.nodes, source: "book" };
      }
      return spec.mirror
        ? pickMirror(best, empties, depthReached, false)
        : pickOpening(best, spec.openingWindow, depthReached);
    }
  }

  // Near the exact-solve frontier: secure a strong heuristic move first, then
  // spend the remaining budget trying to solve exactly. On timeout the
  // heuristic move stands, so thinking time stays bounded either way.
  if (!exactFailed && empties <= spec.exactAttemptEmpties && spec.exactAttemptMs > 0) {
    const heuristic = yield* iterativeDeepening(Plo, Phi, Olo, Ohi, color, empties, spec, spec.preExactMs);
    yield;
    try {
      const res = yield* searchExactChunked(Plo, Phi, Olo, Ohi, color, empties, spec.exactAttemptMs, spec.mirror === true);
      return pickWithBlunder(res, spec, empties, true, empties);
    } catch (e) {
      if (!(e instanceof SearchTimeout)) throw e;
      return pickWithBlunder(heuristic.res, spec, heuristic.depth, false, empties);
    }
  }

  const { res, depth } = yield* iterativeDeepening(Plo, Phi, Olo, Ohi, color, empties, spec, fallbackBudget);
  return pickWithBlunder(res, spec, depth, false, empties);
}

/**
 * Iterative deepening with predictive stopping: don't start a round that is
 * unlikely to finish inside the budget (its result would be discarded).
 * The depth-2 round runs without a deadline, so a result always exists.
 */
function* iterativeDeepening(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  color: Color,
  empties: number,
  spec: LevelSpec,
  budgetMs: number,
): Generator<SearchProgress | undefined, { res: RootResult; depth: number }> {
  const start = performance.now();
  const deadline = start + budgetMs;
  const fullScores = spec.blunderWindow > 0 || spec.mirror === true;
  let best: RootResult | null = null;
  let depthReached = 0;
  let orderHint: Map<number, number> | undefined;
  let aspiration: number | null = null;
  let lastRoundMs = 0;
  let spentNodes = 0;
  for (let depth = 2; depth <= spec.depth; depth++) {
    if (depth > 2 && best) {
      const elapsed = performance.now() - start;
      if (elapsed + lastRoundMs * 1.7 > budgetMs) break;
    }
    const roundStart = performance.now();
    try {
      const res = searchRoot(Plo, Phi, Olo, Ohi, color, depth, false, depth === 2 ? Infinity : deadline, empties, {
        fullScores,
        aspiration,
        orderHint,
        // Node cap as a second bound beside the wall-clock deadline: at the
        // measured ~0.3M NPS the deadline binds first, but if the clock
        // ever stalls (throttled/virtualised timers) the search still
        // cannot run away to full depth and freeze the UI.
        nodeLimit: Math.max(300_000, budgetMs * 1200 - spentNodes),
      });
      best = res;
      spentNodes += res.nodes;
      depthReached = depth;
      aspiration = res.score;
      orderHint = new Map(res.scored.map((s) => [s.move, s.score * 10]));
    } catch (e) {
      if (e instanceof SearchTimeout) break;
      throw e;
    }
    lastRoundMs = performance.now() - roundStart;
    if (performance.now() > deadline) break;
    if (best) {
      yield { depth: depthReached, score: best.score, move: best.move, pv: pvFromBits(Plo, Phi, Olo, Ohi, color, best.move), exact: false };
    } else {
      yield undefined;
    }
  }
  if (!best) {
    // Unreachable in practice (depth 2 has no deadline), but never return
    // without a move.
    best = searchRoot(Plo, Phi, Olo, Ohi, color, 2, false, Infinity, empties, { fullScores, nodeLimit: 50_000_000 });
    depthReached = 2;
  }
  return { res: best, depth: depthReached };
}

/** Choose a move for `color` at the given level. Board must have a legal move. */
export function chooseMove(
  board: Int8Array,
  color: Color,
  level: AiLevel,
  specOverride?: Partial<LevelSpec>,
  history?: number[],
): AiChoice {
  const spec = { ...LEVELS[level], ...specOverride };
  const { empty } = countStones(board);
  const discs = 64 - empty;
  const gen = chooseMoveGen(board, color, { spec, opening: discs <= spec.openingDiscs, history });
  let step = gen.next();
  while (!step.done) step = gen.next();
  const choice = step.value;
  if (!choice.pv) choice.pv = pvFromBoard(board, color, choice.move);
  return choice;
}

const yieldToUi = () => new Promise<void>((r) => setTimeout(r, 0));

/**
 * Async variant for the UI: yields between iterative-deepening rounds so the
 * thinking indicator can paint and the page stays responsive between depths.
 * `onProgress` receives intermediate depth/score/PV for the thinking display.
 */
export async function chooseMoveAsync(
  board: Int8Array,
  color: Color,
  level: AiLevel,
  opts: { history?: number[]; onProgress?: (p: SearchProgress) => void; isCancelled?: () => boolean } = {},
): Promise<AiChoice> {
  const spec = LEVELS[level];
  const { empty } = countStones(board);
  await yieldToUi();
  const gen = chooseMoveGen(board, color, { spec, opening: 64 - empty <= spec.openingDiscs, history: opts.history });
  let step = gen.next();
  while (!step.done) {
    if (step.value) opts.onProgress?.(step.value);
    await yieldToUi();
    if (opts.isCancelled?.()) {
      // Caller has moved on (undo/restart): stop burning CPU on this search.
      const legal = legalMoves(board, color);
      return { move: legal[0] ?? 0, score: 0, depthReached: 0, exact: false, nodes: 0, source: "forced" };
    }
    step = gen.next();
  }
  const choice = step.value;
  if (!choice.pv) choice.pv = pvFromBoard(board, color, choice.move);
  return choice;
}

const HINT_SPEC: LevelSpec = {
  depth: 22, timeMs: 2200, exactEmpties: 17, exactTimeMs: 4000,
  blunderWindow: 0, randomRate: 0, openingWindow: 0, openingDiscs: 0,
  exactAttemptEmpties: 18, exactAttemptMs: 2000, preExactMs: 800,
};

/** Hint: same strengthened engine, no randomness, slightly quicker than Lv4. */
export async function hintMoveAsync(board: Int8Array, color: Color): Promise<AiChoice> {
  await yieldToUi();
  const gen = chooseMoveGen(board, color, { spec: HINT_SPEC, opening: false });
  let step = gen.next();
  while (!step.done) {
    await yieldToUi();
    step = gen.next();
  }
  const choice = step.value;
  if (!choice.pv) choice.pv = pvFromBoard(board, color, choice.move);
  return choice;
}

export function hintMove(board: Int8Array, color: Color): AiChoice {
  const gen = chooseMoveGen(board, color, { spec: HINT_SPEC, opening: false });
  let step = gen.next();
  while (!step.done) step = gen.next();
  const choice = step.value;
  if (!choice.pv) choice.pv = pvFromBoard(board, color, choice.move);
  return choice;
}

// ---- Position analysis (thinking display / post-game review) ----------------

export interface CandidateScore {
  move: number;
  /** Score from the mover's perspective, ~100 units = 1 disc. */
  score: number;
  scoreDiscs: number;
  /**
   * Best-response line starting with this move (squares, -1 = pass), up to
   * 6 plies for the top 3 candidates; other candidates carry just [move].
   * Extracted from the same search's transposition table, so it is the
   * continuation the displayed score was computed from (exact when the
   * analysis is exact, an estimate otherwise; may be shorter than 6 plies
   * near the end of the game or if the table entry was overwritten).
   */
  pv: number[];
}

export interface PositionAnalysis {
  bestMove: number;
  /** Best score from the mover's perspective, ~100 units = 1 disc. */
  score: number;
  scoreDiscs: number;
  /** True when solved exactly to the end (disc values are then exact). */
  exact: boolean;
  depth: number;
  nodes: number;
  /** Every legal move with a full-window score, best first. */
  candidates: CandidateScore[];
  /** Principal variation (squares, -1 = pass), starting with bestMove. */
  pv: number[];
}

export interface AnalyzeOptions {
  /** Time budget in ms. Exact solving (<=16 empties) may use all of it. */
  budgetMs?: number;
  /** Max heuristic depth. */
  maxDepth?: number;
  /** Solve exactly at or below this many empties (default 16). */
  exactEmpties?: number;
  /** Extend a short PV with shallow searches (default true; off for bulk review). */
  pvExtend?: boolean;
}

function* analyzeGen(
  board: Int8Array,
  color: Color,
  opts: AnalyzeOptions,
): Generator<SearchProgress | undefined, PositionAnalysis> {
  const budgetMs = opts.budgetMs ?? 700;
  const exactEmpties = opts.exactEmpties ?? 16;
  const { Plo, Phi, Olo, Ohi, empties } = boardToBits(board, color);
  genMoves(Plo, Phi, Olo, Ohi);
  if ((gmLo | gmHi) === 0) throw new Error("analyzePosition: no legal moves");

  const toAnalysis = (res: RootResult, exact: boolean, depth: number): PositionAnalysis => {
    const extend = opts.pvExtend !== false;
    // All PV extension searches (only on TT misses, incl. the best line)
    // share one 150ms budget on top of the main search.
    const extendDeadline = performance.now() + 150;
    const pv = pvFromBits(Plo, Phi, Olo, Ohi, color, res.move, 9, extend, 6, extendDeadline, exact);
    const candidates = res.scored.map((s, i) => ({
      move: s.move,
      score: s.score,
      scoreDiscs: scoreToDiscs(s.score, exact),
      pv:
        s.move === res.move
          ? pv.slice(0, 6)
          : i < 3
            ? pvFromBits(Plo, Phi, Olo, Ohi, color, s.move, 6, extend, 6, extendDeadline, exact)
            : [s.move],
    }));
    return {
      bestMove: res.move,
      score: res.score,
      scoreDiscs: scoreToDiscs(res.score, exact),
      exact,
      depth,
      nodes: res.nodes,
      candidates,
      pv,
    };
  };

  if (empties <= exactEmpties) {
    try {
      // Full-window scores so the played move's exact loss is known, not a bound.
      const res = yield* searchExactChunked(Plo, Phi, Olo, Ohi, color, empties, budgetMs, true);
      return toAnalysis(res, true, empties);
    } catch (e) {
      if (!(e instanceof SearchTimeout)) throw e;
      yield undefined;
      // Fall through to a heuristic analysis, labelled as an estimate.
    }
  }
  const spec: LevelSpec = {
    depth: opts.maxDepth ?? 14, timeMs: budgetMs, exactEmpties: 0, exactTimeMs: 0,
    // blunderWindow > 0 forces full-window candidate scores in iterativeDeepening.
    blunderWindow: 1, randomRate: 0, openingWindow: 0, openingDiscs: 0,
    exactAttemptEmpties: 0, exactAttemptMs: 0, preExactMs: 0,
  };
  const { res, depth } = yield* iterativeDeepening(Plo, Phi, Olo, Ohi, color, empties, spec, Math.min(budgetMs, 900));
  return toAnalysis(res, false, depth);
}

/** Analyze a position: best move, all candidate scores, PV. Mover's perspective. */
export function analyzePosition(board: Int8Array, color: Color, opts: AnalyzeOptions = {}): PositionAnalysis {
  const gen = analyzeGen(board, color, opts);
  let step = gen.next();
  while (!step.done) step = gen.next();
  return step.value;
}

/** Async analysis that yields between search rounds so the UI stays responsive. */
export async function analyzePositionAsync(
  board: Int8Array,
  color: Color,
  opts: AnalyzeOptions & { isCancelled?: () => boolean } = {},
): Promise<PositionAnalysis> {
  await yieldToUi();
  const gen = analyzeGen(board, color, opts);
  let step = gen.next();
  while (!step.done) {
    await yieldToUi();
    if (opts.isCancelled?.()) throw new Error("analysis cancelled");
    step = gen.next();
  }
  return step.value;
}

/**
 * Fixed-depth full-window analysis in a single search (no iterative
 * deepening). Used by the offline training/book-generation tools; the UI
 * uses analyzePosition/Async with time budgets instead.
 */
export function analyzeFixedDepth(
  board: Int8Array,
  color: Color,
  depth: number,
  exactEmpties = 0,
): PositionAnalysis {
  const { Plo, Phi, Olo, Ohi, empties } = boardToBits(board, color);
  genMoves(Plo, Phi, Olo, Ohi);
  if ((gmLo | gmHi) === 0) throw new Error("analyzeFixedDepth: no legal moves");
  const exact = empties <= exactEmpties;
  const res = searchRoot(
    Plo, Phi, Olo, Ohi, color, exact ? empties : depth, exact,
    Infinity, empties, { fullScores: true, nodeLimit: 2_000_000_000 },
  );
  return {
    bestMove: res.move,
    score: res.score,
    scoreDiscs: scoreToDiscs(res.score, exact),
    exact,
    depth: exact ? empties : depth,
    nodes: res.nodes,
    candidates: res.scored.map((s, i) => ({
      move: s.move, score: s.score, scoreDiscs: scoreToDiscs(s.score, exact),
      pv: i < 3 ? pvFromBits(Plo, Phi, Olo, Ohi, color, s.move, 6, false) : [s.move],
    })),
    pv: pvFromBits(Plo, Phi, Olo, Ohi, color, res.move, 9, false),
  };
}

/**
 * Fixed-depth move choice in a single PVS search (exact at/below
 * `exactEmpties`). For offline self-play data generation; the UI uses
 * chooseMove/Async with time budgets.
 */
export function chooseFixedDepth(
  board: Int8Array,
  color: Color,
  depth: number,
  exactEmpties = 0,
): AiChoice {
  const { Plo, Phi, Olo, Ohi, empties } = boardToBits(board, color);
  genMoves(Plo, Phi, Olo, Ohi);
  if ((gmLo | gmHi) === 0) throw new Error("chooseFixedDepth: no legal moves");
  const exact = empties <= exactEmpties;
  const res = searchRoot(
    Plo, Phi, Olo, Ohi, color, exact ? empties : depth, exact,
    Infinity, empties, { nodeLimit: 2_000_000_000 },
  );
  return {
    move: res.move, score: res.score, depthReached: exact ? empties : depth,
    exact, nodes: res.nodes, source: exact ? "exact" : "search",
  };
}
