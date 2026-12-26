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
//  - 2-way transposition table in one Int32Array (Zobrist, two 32-bit
//    hashes, persisted across moves; depth-preferred + always-replace slots).
//    Heuristic and exact entries share the table but are tagged: the exact
//    solver never reads a heuristic score (only its best move, for ordering),
//    while heuristic search may reuse an exact score (same ~100/disc scale,
//    and strictly more accurate). See TT_EXACT.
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
  NET_DENSE_B64, NET_EMB_B64, NET_EXTRA, NET_K, NET_M, NET_MASK, NET_SCALES, NET_SLOTS_B64,
} from "./net-weights";
import {
  POL_EMB_B64, POL_EXTRA, POL_K, POL_PRESENT_B64, POL_SCALES,
} from "./policy-weights";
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

function popcountPair(lo: number, hi: number): number {
  lo = lo - ((lo >>> 1) & 0x55555555);
  hi = hi - ((hi >>> 1) & 0x55555555);
  // Two 4-bit counts per nibble pair still fit in a nibble (max 8).
  lo = ((lo & 0x33333333) + ((lo >>> 2) & 0x33333333) + (hi & 0x33333333) + ((hi >>> 2) & 0x33333333)) | 0;
  return Math.imul((lo & 0x0f0f0f0f) + ((lo >>> 4) & 0x0f0f0f0f), 0x01010101) >>> 24;
}

/** Legal moves for P against O, into gmLo/gmHi. */
function genMoves(Plo: number, Phi: number, Olo: number, Ohi: number): void {
  const Elo = ~(Plo | Olo), Ehi = ~(Phi | Ohi);
  const ilo = Olo & 0x7e7e7e7e, ihi = Ohi & 0x7e7e7e7e;
  // Horizontal: inner columns only, so nothing crosses a row/word boundary.
  let mlo = (ilo + ((Plo << 1) & ilo)) | 0, mhi = (ihi + ((Phi << 1) & ihi)) | 0;
  let x = (Plo >>> 1) & ilo, y = (Phi >>> 1) & ihi;
  x |= (x >>> 1) & ilo; y |= (y >>> 1) & ihi;
  let a = ilo & (ilo >>> 1), b = ihi & (ihi >>> 1);
  x |= (x >>> 2) & a; y |= (y >>> 2) & b; x |= (x >>> 2) & a; y |= (y >>> 2) & b;
  mlo |= x >>> 1; mhi |= y >>> 1;
  // Vertical +8
  x = (Plo << 8) & Olo; y = ((Phi << 8) | (Plo >>> 24)) & Ohi;
  y |= ((y << 8) | (x >>> 24)) & Ohi; x |= (x << 8) & Olo;
  a = Olo & (Olo << 8); b = Ohi & ((Ohi << 8) | (Olo >>> 24));
  y |= ((y << 16) | (x >>> 16)) & b; x |= (x << 16) & a; y |= ((y << 16) | (x >>> 16)) & b; x |= (x << 16) & a;
  mlo |= x << 8; mhi |= (y << 8) | (x >>> 24);
  // -8 : pair mask is the +8 mask shifted down
  let c = (a >>> 8) | (b << 24), d = b >>> 8;
  x = ((Plo >>> 8) | (Phi << 24)) & Olo; y = (Phi >>> 8) & Ohi;
  x |= ((x >>> 8) | (y << 24)) & Olo; y |= (y >>> 8) & Ohi;
  x |= ((x >>> 16) | (y << 16)) & c; y |= (y >>> 16) & d; x |= ((x >>> 16) | (y << 16)) & c; y |= (y >>> 16) & d;
  mlo |= (x >>> 8) | (y << 24); mhi |= y >>> 8;
  // +9
  x = (Plo << 9) & ilo; y = ((Phi << 9) | (Plo >>> 23)) & ihi;
  y |= ((y << 9) | (x >>> 23)) & ihi; x |= (x << 9) & ilo;
  a = ilo & (ilo << 9); b = ihi & ((ihi << 9) | (ilo >>> 23));
  y |= ((y << 18) | (x >>> 14)) & b; x |= (x << 18) & a; y |= ((y << 18) | (x >>> 14)) & b; x |= (x << 18) & a;
  mlo |= x << 9; mhi |= (y << 9) | (x >>> 23);
  c = (a >>> 9) | (b << 23); d = b >>> 9;
  x = ((Plo >>> 9) | (Phi << 23)) & ilo; y = (Phi >>> 9) & ihi;
  x |= ((x >>> 9) | (y << 23)) & ilo; y |= (y >>> 9) & ihi;
  x |= ((x >>> 18) | (y << 14)) & c; y |= (y >>> 18) & d; x |= ((x >>> 18) | (y << 14)) & c; y |= (y >>> 18) & d;
  mlo |= (x >>> 9) | (y << 23); mhi |= y >>> 9;
  // +7
  x = (Plo << 7) & ilo; y = ((Phi << 7) | (Plo >>> 25)) & ihi;
  y |= ((y << 7) | (x >>> 25)) & ihi; x |= (x << 7) & ilo;
  a = ilo & (ilo << 7); b = ihi & ((ihi << 7) | (ilo >>> 25));
  y |= ((y << 14) | (x >>> 18)) & b; x |= (x << 14) & a; y |= ((y << 14) | (x >>> 18)) & b; x |= (x << 14) & a;
  mlo |= x << 7; mhi |= (y << 7) | (x >>> 25);
  c = (a >>> 7) | (b << 25); d = b >>> 7;
  x = ((Plo >>> 7) | (Phi << 25)) & ilo; y = (Phi >>> 7) & ihi;
  x |= ((x >>> 7) | (y << 25)) & ilo; y |= (y >>> 7) & ihi;
  x |= ((x >>> 14) | (y << 18)) & c; y |= (y >>> 14) & d; x |= ((x >>> 14) | (y << 18)) & c; y |= (y >>> 14) & d;
  mlo |= (x >>> 7) | (y << 25); mhi |= y >>> 7;
  gmLo = mlo & Elo; gmHi = mhi & Ehi;
}

// Line lookup tables: for a square at position x of a line, LINE_OUTFLANK gives
// the squares just past an unbroken run of opponent discs (index: the six inner
// opponent bits) and LINE_BETWEEN the squares between x and those ends.
// Columns and diagonals are gathered into a byte with one multiplication.
const LINE_OUTFLANK = new Uint8Array(8 * 64), LINE_BETWEEN = new Uint8Array(8 * 256);
for (let x = 0; x < 8; x++) {
  for (let o6 = 0; o6 < 64; o6++) {
    const o = o6 << 1; let f = 0;
    let i = x + 1; while (i < 8 && (o >> i) & 1) i++; if (i < 8 && i > x + 1) f |= 1 << i;
    i = x - 1; while (i >= 0 && (o >> i) & 1) i--; if (i >= 0 && i < x - 1) f |= 1 << i; LINE_OUTFLANK[x * 64 + o6] = f;
  }
  for (let e = 0; e < 256; e++) { let f = 0; for (let i = 0; i < 8; i++) if ((e >> i) & 1) { for (let k = Math.min(i, x) + 1; k < Math.max(i, x); k++)f |= 1 << k; } LINE_BETWEEN[x * 256 + e] = f; }
}
const DIAG9_LO = new Int32Array(64), DIAG9_HI = new Int32Array(64), DIAG7_LO = new Int32Array(64), DIAG7_HI = new Int32Array(64);
for (let s = 0; s < 64; s++)for (let t = 0; t < 64; t++) {
  const r1 = s >> 3, c1 = s & 7, r2 = t >> 3, c2 = t & 7; if (s === t) continue;
  if (r1 - c1 === r2 - c2) { if (t < 32) DIAG9_LO[s]! |= 1 << t; else DIAG9_HI[s]! |= 1 << (t - 32); }
  if (r1 + c1 === r2 + c2) { if (t < 32) DIAG7_LO[s]! |= 1 << t; else DIAG7_HI[s]! |= 1 << (t - 32); }
}

/** Discs flipped when P plays the empty square sq, into gmLo/gmHi. No branches:
 *  they would be mispredicted about every third time. */
function flipsAt(sq: number, Plo: number, Phi: number, Olo: number, Ohi: number): void {
  const c = sq & 7, y = sq >> 3, rs = sq & 24, cb = c << 6, bb = c << 8;
  // row
  const low = sq < 32;
  let f = LINE_BETWEEN[bb | (LINE_OUTFLANK[cb | (((low ? Olo : Ohi) >>> (rs + 1)) & 63)]! & ((low ? Plo : Phi) >>> rs))]! << rs;
  let flo = low ? f : 0, fhi = low ? 0 : f;
  // column
  f = LINE_BETWEEN[(y << 8) | (
    LINE_OUTFLANK[(y << 6) | ((Math.imul(((Olo >>> c) & 0x01010101) | (((Ohi >>> c) & 0x01010101) << 4), 0x01020408) >>> 25) & 63)]! &
    (Math.imul(((Plo >>> c) & 0x01010101) | (((Phi >>> c) & 0x01010101) << 4), 0x01020408) >>> 24))]!;
  flo |= (Math.imul(f & 15, 0x00204081) & 0x01010101) << c;
  fhi |= (Math.imul(f >>> 4, 0x00204081) & 0x01010101) << c;
  // diagonals
  let ml = DIAG9_LO[sq]!, mh = DIAG9_HI[sq]!;
  f = Math.imul(LINE_BETWEEN[bb | (
    LINE_OUTFLANK[cb | ((Math.imul((Olo & ml) | (Ohi & mh), 0x01010101) >>> 25) & 63)]! &
    (Math.imul((Plo & ml) | (Phi & mh), 0x01010101) >>> 24))]!, 0x01010101);
  flo |= f & ml;
  fhi |= f & mh;
  ml = DIAG7_LO[sq]!; mh = DIAG7_HI[sq]!;
  f = Math.imul(LINE_BETWEEN[bb | (
    LINE_OUTFLANK[cb | ((Math.imul((Olo & ml) | (Ohi & mh), 0x01010101) >>> 25) & 63)]! &
    (Math.imul((Plo & ml) | (Phi & mh), 0x01010101) >>> 24))]!, 0x01010101);
  gmLo = flo | (f & ml);
  gmHi = fhi | (f & mh);
}

/** As flipsAt, for a single-bit move (mvlo, mvhi). */
function genFlips(Plo: number, Phi: number, Olo: number, Ohi: number, mvlo: number, mvhi: number): void {
  flipsAt(mvlo !== 0 ? 31 - Math.clz32(mvlo) : 63 - Math.clz32(mvhi), Plo, Phi, Olo, Ohi);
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

// ---- Pattern evaluation -----------------------------------------------------
// Board patterns (edges, lines, diagonals, corner blocks) feed a small neural
// net trained offline on tournament games (engine-tools/). Their ternary
// indices are maintained incrementally down the search tree (patStack[ply]),
// so a leaf evaluation is one table lookup per pattern plus a 16-unit layer.

// SQUARE_PATTERNS flattened: entries SQ_FROM[sq] .. SQ_FROM[sq + 1] - 1 give
// the instance and the digit weight (3^position) of each pattern through sq.
const SQ_FROM = new Int32Array(65);
SQUARE_PATTERNS.forEach((list, sq) => { SQ_FROM[sq + 1] = SQ_FROM[sq]! + list.length; });
const SQ_INST = Int32Array.from(SQUARE_PATTERNS.flat(), ([ii]) => ii);
const SQ_POW = Int32Array.from(SQUARE_PATTERNS.flat(), ([, pos]) => POW3[pos]!);
/** First state number of each instance's pattern class: a pattern state is this
 *  plus the ternary index, i.e. a row of the net's table. */
const INST_BASE = (() => {
  const base: number[] = [];
  let n = 0;
  for (const pc of PATTERN_CLASSES) { base.push(n); n += pc.size; }
  return Int32Array.from(PATTERN_INSTANCES, (inst) => base[inst.cls]!);
})();
// Per-ply pattern states (Black perspective), updated incrementally.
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
    out[ii] = INST_BASE[ii]! + idx;
  }
}

/** Derive patStack[ply+1] from patStack[ply] after `color` plays `sq`. */
function updatePatternIndices(
  ply: number, sq: number, flipsLo: number, flipsHi: number, color: Color,
): void {
  const parent = patStack[ply]!;
  const child = patStack[ply + 1]!;
  for (let j = 0; j < NUM_INSTANCES; j += 2) { child[j] = parent[j]!; child[j + 1] = parent[j + 1]!; }
  // Placed disc: digit 0 -> color. Flipped discs: opponent -> color (±1).
  for (let k = SQ_FROM[sq]!, end = SQ_FROM[sq + 1]!; k < end; k++) {
    child[SQ_INST[k]!]! += color * SQ_POW[k]!;
  }
  const delta = color === BLACK ? -1 : 1;
  let rest = flipsLo;
  while (rest !== 0) {
    const bit = rest & -rest; rest ^= bit;
    const fsq = 31 - Math.clz32(bit);
    for (let k = SQ_FROM[fsq]!, end = SQ_FROM[fsq + 1]!; k < end; k++) {
      child[SQ_INST[k]!]! += delta * SQ_POW[k]!;
    }
  }
  rest = flipsHi;
  while (rest !== 0) {
    const bit = rest & -rest; rest ^= bit;
    const fsq = 63 - Math.clz32(bit);
    for (let k = SQ_FROM[fsq]!, end = SQ_FROM[fsq + 1]!; k < end; k++) {
      child[SQ_INST[k]!]! += delta * SQ_POW[k]!;
    }
  }
}

/** Pattern evaluation from P's perspective; patIdx = patStack[ply]. */
function evaluatePatternBits(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  empties: number, myMob: number, oppMob: number,
  color: Color, patIdx: Int32Array,
): number {
  // Potential mobility: empty squares adjacent to the other side's discs.
  const Elo = ~(Plo | Olo), Ehi = ~(Phi | Ohi);
  dilate(Olo, Ohi);
  const myPot = popcountPair(gmLo & Elo, gmHi & Ehi);
  dilate(Plo, Phi);
  const oppPot = popcountPair(gmLo & Elo, gmHi & Ehi);
  return evaluateNet(stageOf(64 - empties), 64 - empties, myMob < 31 ? myMob : 31, oppMob < 31 ? oppMob : 31,
    myPot < 47 ? myPot : 47, oppPot < 47 ? oppPot : 47, color, patIdx);
}

// ---- Embedding net ------------------------------------------------------------
// Every pattern index (and mobility / potential / disc count) looks up an
// 8-vector; the vectors are summed and a stage-specific layer of NET_M clipped
// ReLUs turns the sum into discs. A pattern vector is stored as two doubles of
// four components each (as digits of a mixed-radix integer below 2^52, see
// ensureNetTables), so two additions per pattern sum all eight. Vectors are stored
// with the side to move as digit 1; White gets a colour-swapped table.
const NET_OUT = 1600; // net output 1.0 = 16 discs
let netFlat: Float64Array[] = []; // [color - 1][pattern state * 2 + word]
let netExtra = new Float64Array(0); // [row * 8 + lane]
/** Mixed-radix digits: a word is (d0 + r * d1) + 2^26 * (d2 + r' * d3). */
let netR0 = 1, netR1 = 1, netR2 = 1, netR3 = 1;
let netQ0 = 1, netQ1 = 1, netQ2 = 1, netQ3 = 1; // their inverses
let netW1: Float64Array[] = [];
let netB1: Float64Array[] = [];
let netW2: Float64Array[] = [];

function ensureNetTables(): boolean {
  if (netFlat.length > 0) return true;
  if (NET_K !== 8 || NET_MASK !== (1 << PATTERN_CLASSES.length) - 1) throw new Error("net inference is written for 8 dimensions and all patterns");
  const bin = atob(NET_EMB_B64);
  const present = atob(NET_SLOTS_B64);
  const rank = new Int32Array(present.length * 8); // slot -> 1 + position in NET_EMB_B64, 0 = zero vector
  for (let i = 0, n = 0; i < rank.length; i++) if (present.charCodeAt(i >> 3) >> (i & 7) & 1) rank[i] = ++n;
  const rawTotal = PATTERN_CLASSES.reduce((n, pc) => n + pc.size, 0);
  // Range of each component's sum over all patterns.
  const min = new Array<number>(8).fill(0), range = new Array<number>(8).fill(1);
  const classMin: number[][] = [];
  let first = 0;
  for (const pc of PATTERN_CLASSES) {
    const lo = new Array<number>(8).fill(0), hi = new Array<number>(8).fill(0);
    for (let i = first; i < first + pc.canonSize; i++) {
      if (rank[i] === 0) continue;
      for (let k = 0; k < 8; k++) {
        const v = bin.charCodeAt((rank[i]! - 1) * 8 + k) << 24 >> 24;
        if (v < lo[k]!) lo[k] = v;
        if (v > hi[k]!) hi[k] = v;
      }
    }
    for (let k = 0; k < 8; k++) { min[k]! += lo[k]! * pc.instances.length; range[k]! += (hi[k]! - lo[k]!) * pc.instances.length; }
    classMin.push(lo); first += pc.canonSize;
  }
  // The widest component shares 26 bits with the narrowest, and so on.
  const byRange = [0, 1, 2, 3, 4, 5, 6, 7].sort((x, y) => range[y]! - range[x]!);
  const lane = [0, 1, 2, 3].flatMap((k) => [byRange[k]!, byRange[7 - k]!]); // lane -> component
  for (let l = 0; l < 8; l += 2) {
    if (range[lane[l]!]! * range[lane[l + 1]!]! > 2 ** 26) throw new Error("net components too large to pack into doubles");
  }
  [netR0, netR1, netR2, netR3] = [range[lane[0]!]!, range[lane[2]!]!, range[lane[4]!]!, range[lane[6]!]!];
  [netQ0, netQ1, netQ2, netQ3] = [1 / netR0, 1 / netR1, 1 / netR2, 1 / netR3];
  const radix = [1, netR0, 2 ** 26, 2 ** 26 * netR1, 1, netR2, 2 ** 26, 2 ** 26 * netR3];
  const own = new Float64Array(rawTotal * 2), swapped = new Float64Array(rawTotal * 2);
  let raw = 0, slot = 0;
  PATTERN_CLASSES.forEach((pc, c) => {
    const { size, canon } = pc, lo = classMin[c]!;
    const comp = new Int32Array(size); // state with colours swapped
    for (let pow = 1; pow < size; pow *= 3) {
      for (let i = 0; i < pow; i++) { comp[pow + i] = comp[i]! + 2 * pow; comp[2 * pow + i] = comp[i]! + pow; }
    }
    for (let i = 0; i < size; i++) {
      const at = (rank[slot + canon[i]!]! - 1) * 8;
      for (let word = 0; word < 2; word++) {
        let v = 0;
        for (let l = word * 4; l < word * 4 + 4; l++) {
          const k = lane[l]!;
          v += ((at < 0 ? 0 : bin.charCodeAt(at + k) << 24 >> 24) - lo[k]!) * radix[l]!;
        }
        own[(raw + i) * 2 + word] = v;
        swapped[(raw + comp[i]!) * 2 + word] = v;
      }
    }
    raw += pc.size; slot += pc.canonSize;
  });
  // The disc-count rows also add back what classMin took off the patterns.
  netExtra = Float64Array.from(NET_EXTRA, (_, i) => NET_EXTRA[(i & ~7) + lane[i & 7]!]! + (i >= 160 * 8 ? min[lane[i & 7]!]! : 0));
  const dense = new Float32Array(Uint8Array.from(atob(NET_DENSE_B64), (ch) => ch.charCodeAt(0)).buffer);
  const step = NET_M * 10;
  for (let s = 0; s < NUM_STAGES; s++) {
    const d = dense.subarray(s * step, (s + 1) * step);
    netW1.push(Float64Array.from({ length: NET_M * 8 }, (_, i) => d[(i & ~7) + lane[i & 7]!]! * NET_SCALES[lane[i & 7]!]!));
    netB1.push(Float64Array.from(d.subarray(NET_M * 8, NET_M * 9)));
    netW2.push(Float64Array.from(d.subarray(NET_M * 9), (v) => v * NET_OUT));
  }
  netFlat = [own, swapped];
  ensurePolicyTables();
  return true;
}

/** Net output in engine units from the mover's perspective. */
function evaluateNet(
  stage: number, discs: number, myMob: number, oppMob: number, myPot: number, oppPot: number,
  color: Color, patIdx: Int32Array,
): number {
  const flat = netFlat[color - 1]!;
  let s0 = 0, s1 = 0, t0 = 0, t1 = 0;
  for (let j = 0; j < NUM_INSTANCES; j += 2) {
    const p = patIdx[j]! << 1, q = patIdx[j + 1]! << 1;
    s0 += flat[p]!; s1 += flat[p + 1]!;
    t0 += flat[q]!; t1 += flat[q + 1]!;
  }
  s0 += t0; s1 += t1;
  // Split into digits (adding 0.5 keeps the quotients clear of rounding).
  const h0 = Math.floor(s0 * 2 ** -26), l0 = s0 - h0 * 2 ** 26;
  const h1 = Math.floor(s1 * 2 ** -26), l1 = s1 - h1 * 2 ** 26;
  const d1 = Math.floor((l0 + 0.5) * netQ0), d3 = Math.floor((h0 + 0.5) * netQ1);
  const d5 = Math.floor((l1 + 0.5) * netQ2), d7 = Math.floor((h1 + 0.5) * netQ3);
  const x = netExtra;
  const i0 = myMob << 3, i1 = (32 + oppMob) << 3, i2 = (64 + myPot) << 3, i3 = (112 + oppPot) << 3, i4 = (160 + discs) << 3;
  const a0 = l0 - d1 * netR0 + x[i0]! + x[i1]! + x[i2]! + x[i3]! + x[i4]!;
  const a1 = d1 + x[i0 + 1]! + x[i1 + 1]! + x[i2 + 1]! + x[i3 + 1]! + x[i4 + 1]!;
  const a2 = h0 - d3 * netR1 + x[i0 + 2]! + x[i1 + 2]! + x[i2 + 2]! + x[i3 + 2]! + x[i4 + 2]!;
  const a3 = d3 + x[i0 + 3]! + x[i1 + 3]! + x[i2 + 3]! + x[i3 + 3]! + x[i4 + 3]!;
  const a4 = l1 - d5 * netR2 + x[i0 + 4]! + x[i1 + 4]! + x[i2 + 4]! + x[i3 + 4]! + x[i4 + 4]!;
  const a5 = d5 + x[i0 + 5]! + x[i1 + 5]! + x[i2 + 5]! + x[i3 + 5]! + x[i4 + 5]!;
  const a6 = h1 - d7 * netR3 + x[i0 + 6]! + x[i1 + 6]! + x[i2 + 6]! + x[i3 + 6]! + x[i4 + 6]!;
  const a7 = d7 + x[i0 + 7]! + x[i1 + 7]! + x[i2 + 7]! + x[i3 + 7]! + x[i4 + 7]!;
  const w = netW1[stage]!, b = netB1[stage]!, v = netW2[stage]!;
  let sum = 0;
  for (let i = 0, o = 0; i < NET_M; i++, o += 8) {
    const h = b[i]! + w[o]! * a0 + w[o + 1]! * a1 + w[o + 2]! * a2 + w[o + 3]! * a3 +
      w[o + 4]! * a4 + w[o + 5]! * a5 + w[o + 6]! * a6 + w[o + 7]! * a7;
    if (h > 0) sum += h < 1 ? h * v[i]! : v[i]!;
  }
  return sum;
}

/** Static evaluation dispatch (pattern when enabled and weights present). */
// ---- Policy net ---------------------------------------------------------------
// Predicts which move a deeper search would choose. A move is scored from the
// board patterns running through its square, the kind of square and the
// opponent's mobility after it. Only used to order (and reduce) moves.
const POL_STEP = 100; // logit 1.0 = 100 order units
let polTable: Int16Array[] = []; // [color - 1][base of (class, position) + raw index]
let polBase = new Int32Array(0); // parallel to SQ_INST: base for that square's place in the pattern, minus INST_BASE
let polExtra = new Int32Array(0);
const POL_TYPE = Int32Array.from({ length: 64 }, (_, sq) => {
  const c = Math.min(sq & 7, 7 - (sq & 7)), r = Math.min(sq >> 3, 7 - (sq >> 3));
  const x = Math.min(c, r), y = Math.max(c, r);
  return (y * (y + 1)) / 2 + x;
});

function ensurePolicyTables(): void {
  if (polTable.length > 0) return;
  const present = atob(POL_PRESENT_B64), emb = atob(POL_EMB_B64);
  const rank = new Int32Array(present.length * 8);
  for (let i = 0, n = 0; i < rank.length; i++) if (present.charCodeAt(i >> 3) >> (i & 7) & 1) rank[i] = ++n;
  const total = PATTERN_CLASSES.reduce((n, pc) => n + pc.size * pc.symmetry.length, 0);
  const own = new Int16Array(total), swapped = new Int16Array(total);
  const slot = new Int32Array(total).fill(-1);
  const value = Int16Array.from({ length: 256 }, (_, b) => Math.round((b << 24 >> 24) * POL_SCALES[0]! * POL_STEP));
  const bases: number[][] = [];
  let off = 0, next = 0;
  for (const pc of PATTERN_CLASSES) {
    const n = pc.symmetry.length, base = pc.symmetry.map((_, p) => off + p * pc.size);
    bases.push(base); off += n * pc.size;
    // State i mirrored and with colours swapped, built digit by digit.
    const sym = new Int32Array(pc.size), comp = new Int32Array(pc.size);
    for (let k = 0; k < n; k++) {
      const pow = POW3[k]!, to = POW3[pc.symmetry.indexOf(k)]!;
      for (let i = 0; i < pow; i++) {
        sym[pow + i] = sym[i]! + to; sym[2 * pow + i] = sym[i]! + 2 * to;
        comp[pow + i] = comp[i]! + 2 * pow; comp[2 * pow + i] = comp[i]! + pow;
      }
    }
    // Only states in which the move's square p is empty.
    for (let p = 0; p < n; p++) {
      const from = base[p]!, mirror = base[pc.symmetry[p]!]!, pow = POW3[p]!;
      for (let hi = 0; hi < pc.size; hi += 3 * pow) for (let i = hi; i < hi + pow; i++) {
        const at = from + i, twin = mirror + sym[i]!;
        let id = slot[at]!;
        if (id < 0) {
          id = slot[twin]!;
          if (id < 0) id = next++;
          slot[at] = id;
        }
        slot[twin] = id;
        const e = rank[id]! - 1;
        if (e < 0) continue;
        const v = value[emb.charCodeAt(e * POL_K)]!;
        own[at] = v; swapped[from + comp[i]!] = v;
      }
    }
  }
  polBase = Int32Array.from(SQUARE_PATTERNS.flat(), ([ii, pos]) => bases[PATTERN_INSTANCES[ii]!.cls]![pos]! - INST_BASE[ii]!);
  polExtra = Int32Array.from({ length: 3 * 42 }, (_, i) => Math.round(POL_EXTRA[i * POL_K]! * POL_SCALES[0]! * POL_STEP));
  polTable = [own, swapped];
}

/** Policy logit (in 1/POL_STEP) of playing `sq`, given the pattern indices. */
function policyScore(sq: number, discs: number, oppMob: number, color: Color, patIdx: Int32Array): number {
  const t = polTable[color - 1]!;
  const x = discs < 24 ? 0 : discs < 42 ? 42 : 84;
  let v = polExtra[x + POL_TYPE[sq]!]! + polExtra[x + 10 + (oppMob < 31 ? oppMob : 31)]!;
  for (let k = SQ_FROM[sq]!, end = SQ_FROM[sq + 1]!; k < end; k++) v += t[polBase[k]! + patIdx[SQ_INST[k]!]!]!;
  return v;
}

function evaluateBits(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  empties: number, myMob: number, oppMob: number,
  color: Color, ply: number,
): number {
  if (ENGINE_TUNING.patternEval && ensureNetTables()) {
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
  if (ENGINE_TUNING.patternEval && ensureNetTables()) {
    const patIdx = new Int32Array(NUM_INSTANCES);
    patternIndicesFromBoard(board, patIdx);
    for (let ii = 0; ii < NUM_INSTANCES; ii++) patIdx[ii]! += INST_BASE[ii]!;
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
// Signed, like every hash in the search: uint32 values would leave int32 range.
const ZOB_A: Int32Array[] = [new Int32Array(64), new Int32Array(64)];
const ZOB_B: Int32Array[] = [new Int32Array(64), new Int32Array(64)];
for (let c = 0; c < 2; c++) {
  for (let sq = 0; sq < 64; sq++) {
    ZOB_A[c]![sq] = randA();
    ZOB_B[c]![sq] = randB();
  }
}
const ZOB_SIDE_A = randA();
const ZOB_SIDE_B = randB();

// 2-way transposition table in one Int32Array (no per-entry objects, so no GC
// pressure on mobile Safari): each slot holds a depth-preferred entry and an
// always-replace entry, which raises the hit rate versus a single-entry table
// of the same size. An entry is four consecutive words, so that a probe
// touches one cache line: hashB, score, meta, static evaluation.
//   meta = (depth + 1) << 12 | exact << 10 | flag << 8 | move + 1, 0 = unused
//   exact: 1 if from the exact solver; flag: 0 exact, 1 lower, 2 upper bound
const TT_SLOTS = 1 << 19;
const TT_MASK = TT_SLOTS - 1;
const TT_WORDS = TT_SLOTS * 8;
const TT_EXACT = 1 << 10;
/** "Not computed" mark for a static evaluation. */
const NO_EVAL = 0x7fffffff;
let tt = new Int32Array(TT_WORDS);

// Small cache of static evaluations (512 KB, direct-mapped), asked before any
// work is done for a leaf. Two words per entry: hashB, and hashA with its low
// 16 bits (they are the index) replaced by the value. It only saves time:
// search results and node counts do not depend on it.
const EV_MASK = (1 << 16) - 1;
const evCache = new Int32Array((EV_MASK + 1) * 2);
/** Cached static evaluation, NO_EVAL = none. */
function evProbe(hashA: number, hashB: number): number {
  const at = (hashA & EV_MASK) << 1;
  const w = evCache[at + 1]!;
  return evCache[at] === hashB && (w ^ hashA) >>> 16 === 0 ? w << 16 >> 16 : NO_EVAL;
}
function evStore(hashA: number, hashB: number, v: number): void {
  if (v << 16 >> 16 !== v) return;
  const at = (hashA & EV_MASK) << 1;
  evCache[at] = hashB;
  evCache[at + 1] = (hashA & ~EV_MASK) | (v & EV_MASK);
}

/**
 * Swap the active transposition table. The app uses the default table; the
 * offline A/B harness gives each engine configuration its own table so
 * entries from one evaluation function never contaminate the other.
 */
const ttRegistry = new Map<string, Int32Array>();
let ttCurrentId = "default";
export function selectTranspositionTable(id: string): void {
  if (id === ttCurrentId) return;
  ttRegistry.set(ttCurrentId, tt);
  evCache.fill(0);
  tt = ttRegistry.get(id) ?? new Int32Array(TT_WORDS);
  ttCurrentId = id;
}

/** Forget all transposition-table entries (offline calibration harness). */
export function clearTranspositionTable(): void {
  tt.fill(0);
  evCache.fill(0);
}

/** Tuning switches, exposed for the offline benchmark harness (engine-tools).
 *  Defaults are the measured-best configuration (engine-tools/bench-exact.ts). */
export const ENGINE_TUNING = {
  /** Order moves with the policy net from this depth up; below it, and with
   *  policy off, moves are ordered by position and reply count. */
  policy: true,
  orderDepth: 3,
  /** Search a move one ply (two plies) shallower when its policy logit is
   *  polGap / 100 (twice that) below the best move's; from polRedDepth up. */
  polGap: 300,
  polRedDepth: 5,
  /** Once the search depth is within endSelect plies of the end, search to the
   *  end of the game with probabilistic pruning instead (0 = off). */
  endSelect: 10,
  /** In such a search, solve exactly from this many empties on. */
  endSolve: 10,
  /** Factor on the pruning margins END_T, and extra factor when cutting on the
   *  static evaluation alone. */
  endT: 1,
  endEval: 1.5,
  /** In such a search, look for a refutation among the children already in the
   *  table, and order the others by few replies and static evaluation as well. */
  endOrder: true,
  /** Use the learned evaluation (net-weights.ts) instead of the hand-tuned heuristic. */
  patternEval: true,
  /** Blend factor: 1 = pure learned evaluation, 0 = pure heuristic. Blending
   *  did not measurably help and the heuristic is most of the cost of a leaf. */
  patternBlend: 1,
  /** Output scale of the evaluation. The net is fit in discs, so 1 means
   *  100 units = 1 disc of expected final difference. */
  evalScale: 1,
  /** Multi-ProbCut margin in sigmas of the shallow-search residual (0 = MPC
   *  off; LOWER = narrower margin = more pruning). */
  mpcSelectivity: 1.0,
  /** Margin in sigmas for cutting on the static evaluation alone. Wider than
   *  mpcSelectivity because no search confirms the cut. */
  mpcEvalMargin: 1.8,
  /** Late-move reductions in the heuristic search. Off: with MPC active from
   *  depth 3 they no longer add playing strength. */
  lmr: false,
  /** Book-move variety window (units); book scores are quarter-disc
   *  quantized, so keep this below one quantum to play (near-)best only. */
  bookWindow: 12,
};

/** ProbCut tables, indexed by search depth and printed by
 *  `bun engine-tools/calibrate-mpc.ts`; re-run it after any change to the
 *  evaluation. SHALLOW: probe depth, same parity as the deep search so the
 *  odd/even swing cancels (no bias term needed). SIGMA: [phase band][depth]
 *  std of deep - probe. EVAL_*: bias/std of deep - static evaluation. */
const MPC_SHALLOW = [0, 0, 0, 1, 2, 1, 2, 3, 4, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 9, 8, 9, 10, 9, 10, 11, 12, 11, 12, 13, 14];
const MPC_SIGMA = [
  [0, 0, 0, 218, 184, 264, 222, 197, 179, 220, 200, 186, 217, 201, 188, 178, 200, 189, 180, 172, 189, 181, 174, 189, 182, 175, 169, 182, 176, 170, 165],
  [0, 0, 0, 245, 206, 297, 250, 221, 201, 248, 225, 209, 244, 226, 212, 200, 225, 213, 202, 194, 213, 204, 196, 213, 204, 197, 190, 204, 197, 191, 186],
  [0, 0, 0, 286, 241, 347, 292, 259, 235, 289, 263, 244, 285, 264, 247, 234, 263, 248, 236, 226, 249, 238, 228, 248, 238, 230, 222, 238, 230, 223, 217],
];
const MPC_EVAL_BIAS = [0, -188, -53, -127, -54, -106, -60, -86, -55, -78, -55, -78, -55, -78, -55, -78, -55, -78, -55, -78, -55, -78, -55, -78, -55, -78, -55, -78, -55, -78, -55];
const MPC_EVAL_SIGMA = [0, 270, 275, 345, 340, 374, 380, 399, 383, 393, 405, 415, 426, 435, 444, 453, 461, 469, 476, 483, 490, 497, 504, 510, 516, 522, 527, 533, 538, 544, 549];
/** Game-phase band of MPC_SIGMA (must match BANDS in calibrate-mpc.ts). */
const mpcBand = (empties: number): number => (empties >= 40 ? 0 : empties >= 30 ? 1 : 2);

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
  return { a, b };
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
  childMovesLo: number; // opponent's legal moves in child
  childMovesHi: number;
  order: number;
}

function makeChildren(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  movesLo: number, movesHi: number,
  orderHint?: Map<number, number>,
): Child[] {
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
    genMoves(nextPlo, nextPhi, nextOlo, nextOhi);
    const childMovesLo = gmLo, childMovesHi = gmHi;
    // Previous iteration scores when available (heuristic root only; deeper
    // nodes are generated by negamaxMid).
    let order = (orderHint?.get(sq) ?? POS[sq]! * 20) - popcountPair(childMovesLo, childMovesHi) * 30;
    if (CORNERS.includes(sq)) order += 50000;
    children.push({
      sq, flipsLo, flipsHi, nextPlo, nextPhi, nextOlo, nextOhi,
      childMovesLo, childMovesHi, order,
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

// ---- Exact endgame solver ---------------------------------------------------
// Separate from the heuristic negamax. Works in final-disc-difference units
// (raw difference, empties are not awarded to the winner) and converts to
// engine score units only for the transposition table and the root result.
// The mapping is monotone, so windows and TT flags keep their meaning.

// Parameters measured on cached 18/20-empties positions. Ordering children by
// static evaluation or shallow searches was tried and did not pay for itself,
// so inside the tree the solver is independent of the evaluation function.
/** Null-window nodes at/below this many empties skip the TT entirely. */
const EX_SHALLOW = 6;
/** Probe all children in the TT before searching from this many empties. */
const EX_ETC = 8;
/** Below this alpha (discs) the stability bound practically never cuts. */
const EX_STABILITY_ALPHA = 1;
/** Heuristic depth used at the root for move order and a first score guess. */
const EX_ROOT_DEPTH = 3;
/** Initial half-width of the root aspiration window, in discs. */
const EX_ASPIRATION = 3;

/** Child record in exStack: sq, flips (2), child P/O (4), child moves (2),
 *  order, child hash (2). */
const EX_F = 12;
const EX_STRIDE = 34 * EX_F;
const EX_MAX_PLY = 128;
const exStack = new Int32Array(EX_STRIDE * EX_MAX_PLY);
/** Next node count at which the clock and node cap are checked. */
let exNextCheck = 0;

const discsToScore = (d: number): number => (d > 0 ? d * 100 + 50 : d < 0 ? d * 100 - 50 : 0);
const scoreToExactDiscs = (s: number): number => (s > 0 ? (s - 50) / 100 : s < 0 ? (s + 50) / 100 : 0) | 0;

/** Twice the discs flipped by playing `x` on a line whose own discs are the
 *  given byte and whose every other square is the opponent's. */
const LAST_FLIPS = new Uint8Array(8 * 256);
for (let x = 0; x < 8; x++) {
  for (let own = 0; own < 256; own++) {
    let n = 0;
    for (let i = x + 1; i < 8; i++) if ((own >> i) & 1) { n += i - x - 1; break; }
    for (let i = x - 1; i >= 0; i--) if ((own >> i) & 1) { n += x - i - 1; break; }
    LAST_FLIPS[x * 256 + own] = 2 * n;
  }
}
const NEIGHBOR_LO = new Int32Array(64);
const NEIGHBOR_HI = new Int32Array(64);
for (let sq = 0; sq < 64; sq++) {
  dilate(BIT_LO[sq]!, BIT_HI[sq]!);
  NEIGHBOR_LO[sq] = gmLo;
  NEIGHBOR_HI[sq] = gmHi;
}

function exCheckLimits(ctx: SearchContext): void {
  exNextCheck = ctx.nodes + 2048;
  if (performance.now() > ctx.deadline || ctx.nodes > ctx.nodeLimit) throw new SearchTimeout();
}

/** Twice the flips of playing the board's only empty square `sq`. */
function lastFlips(sq: number, Plo: number, Phi: number): number {
  const c = sq & 7;
  const cb = c << 8;
  return LAST_FLIPS[cb | (((sq < 32 ? Plo : Phi) >>> (sq & 24)) & 255)]! +
    LAST_FLIPS[((sq >> 3) << 8) | (Math.imul(((Plo >>> c) & 0x01010101) | (((Phi >>> c) & 0x01010101) << 4), 0x01020408) >>> 24)]! +
    LAST_FLIPS[cb | (Math.imul((Plo & DIAG9_LO[sq]!) | (Phi & DIAG9_HI[sq]!), 0x01010101) >>> 24)]! +
    LAST_FLIPS[cb | (Math.imul((Plo & DIAG7_LO[sq]!) | (Phi & DIAG7_HI[sq]!), 0x01010101) >>> 24)]!;
}

/** One empty square left, P to move. */
function solve1(Plo: number, Phi: number, sq: number, alpha: number): number {
  const diff = 2 * popcountPair(Plo, Phi) - 63;
  const n = lastFlips(sq, Plo, Phi);
  if (n !== 0) return diff + 1 + n;
  // P cannot move: the value is at most `diff`.
  if (diff <= alpha) return diff;
  const m = lastFlips(sq, ~Plo, ~Phi);
  return m !== 0 ? diff - 1 - m : diff;
}

function solve2(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  s1: number, s2: number, alpha: number, beta: number, passed: boolean, ctx: SearchContext,
): number {
  ctx.nodes++;
  let best = -99;
  if ((NEIGHBOR_LO[s1]! & Olo) | (NEIGHBOR_HI[s1]! & Ohi)) {
    flipsAt(s1, Plo, Phi, Olo, Ohi);
    if ((gmLo | gmHi) !== 0) {
      ctx.nodes++;
      best = -solve1(Olo ^ gmLo, Ohi ^ gmHi, s2, -beta);
      if (best >= beta) return best;
    }
  }
  if ((NEIGHBOR_LO[s2]! & Olo) | (NEIGHBOR_HI[s2]! & Ohi)) {
    flipsAt(s2, Plo, Phi, Olo, Ohi);
    if ((gmLo | gmHi) !== 0) {
      ctx.nodes++;
      const v = -solve1(Olo ^ gmLo, Ohi ^ gmHi, s1, -beta);
      if (v > best) best = v;
    }
  }
  if (best !== -99) return best;
  if (passed) return popcountPair(Plo, Phi) - popcountPair(Olo, Ohi);
  return -solve2(Olo, Ohi, Plo, Phi, s1, s2, -beta, -alpha, true, ctx);
}

/** Three empties, s1 < s2 < s3. Order: odd-sized quadrants first; the last two
 *  by row half, then from high to low. */
function solve3(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  s1: number, s2: number, s3: number, alpha: number, beta: number, passed: boolean, ctx: SearchContext,
): number {
  if (++ctx.nodes >= exNextCheck) exCheckLimits(ctx);
  // Two in one quadrant: the third comes first, the pair keeps its order.
  let a = s1, b = s2, c = s3;
  if (!passed) {
    const q1 = QUAD_BIT[s1]!, q2 = QUAD_BIT[s2]!, q3 = QUAD_BIT[s3]!;
    if (q1 === q2) { if (q1 !== q3) { a = s3; b = s1; c = s2; } }
    else if (q1 === q3) { a = s2; b = s1; }
  }
  let best = -99;
  if ((NEIGHBOR_LO[a]! & Olo) | (NEIGHBOR_HI[a]! & Ohi)) {
    flipsAt(a, Plo, Phi, Olo, Ohi);
    const fLo = gmLo, fHi = gmHi;
    if ((fLo | fHi) !== 0) {
      best = -solve2(Olo ^ fLo, Ohi ^ fHi, Plo | BIT_LO[a]! | fLo, Phi | BIT_HI[a]! | fHi,
        (b ^ 31) < (c ^ 31) ? b : c, (b ^ 31) < (c ^ 31) ? c : b, -beta, -alpha, false, ctx);
      if (best >= beta) return best;
      if (best > alpha) alpha = best;
    }
  }
  if ((NEIGHBOR_LO[b]! & Olo) | (NEIGHBOR_HI[b]! & Ohi)) {
    flipsAt(b, Plo, Phi, Olo, Ohi);
    const fLo = gmLo, fHi = gmHi;
    if ((fLo | fHi) !== 0) {
      const v = -solve2(Olo ^ fLo, Ohi ^ fHi, Plo | BIT_LO[b]! | fLo, Phi | BIT_HI[b]! | fHi,
        (a ^ 31) < (c ^ 31) ? a : c, (a ^ 31) < (c ^ 31) ? c : a, -beta, -alpha, false, ctx);
      if (v > best) {
        if (v >= beta) return v;
        best = v;
        if (v > alpha) alpha = v;
      }
    }
  }
  if ((NEIGHBOR_LO[c]! & Olo) | (NEIGHBOR_HI[c]! & Ohi)) {
    flipsAt(c, Plo, Phi, Olo, Ohi);
    const fLo = gmLo, fHi = gmHi;
    if ((fLo | fHi) !== 0) {
      const v = -solve2(Olo ^ fLo, Ohi ^ fHi, Plo | BIT_LO[c]! | fLo, Phi | BIT_HI[c]! | fHi,
        (a ^ 31) < (b ^ 31) ? a : b, (a ^ 31) < (b ^ 31) ? b : a, -beta, -alpha, false, ctx);
      if (v > best) best = v;
    }
  }
  if (best !== -99) return best;
  if (passed) return popcountPair(Plo, Phi) - popcountPair(Olo, Ohi);
  return -solve3(Olo, Ohi, Plo, Phi, a, b, c, -beta, -alpha, true, ctx);
}

/** The 4x4 quadrant of a square as one bit, and the squares of a set of quadrants. */
const QUAD_BIT = Int32Array.from({ length: 64 }, (_, sq) => 1 << ((sq >> 5) * 2 + ((sq >> 2) & 1)));
const QUADS_LO = Int32Array.from({ length: 16 }, (_, q) => ((q & 1) !== 0 ? 0x0f0f0f0f : 0) | ((q & 2) !== 0 ? 0xf0f0f0f0 : 0));
const QUADS_HI = Int32Array.from({ length: 16 }, (_, q) => QUADS_LO[q >> 2]!);

/** Quadrants with an odd number of empties, as a set of QUAD_BITs. */
function oddQuadrants(Elo: number, Ehi: number): number {
  let q = Elo ^ (Elo >>> 16); q ^= q >>> 8; q ^= q >>> 2; q ^= q >>> 1;
  let r = Ehi ^ (Ehi >>> 16); r ^= r >>> 8; r ^= r >>> 2; r ^= r >>> 1;
  return (q & 1) | ((q >>> 3) & 2) | ((r & 1) << 2) | ((r >>> 1) & 8);
}

/** Number of the lowest bit of (lo, hi). */
function lowestSquare(lo: number, hi: number): number {
  return lo !== 0 ? 31 - Math.clz32(lo & -lo) : 63 - Math.clz32(hi & -hi);
}

/**
 * Few empties: no TT, no move generation, no sorting. Walks the empty squares
 * directly, those in odd-sized quadrants (`odd`, see oddQuadrants) first.
 */
function solveSmall(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  empties: number, odd: number, alpha: number, beta: number, passed: boolean, ctx: SearchContext,
): number {
  const Elo = ~(Plo | Olo);
  const Ehi = ~(Phi | Ohi);
  if (empties <= 3) {
    if (empties <= 1) {
      ctx.nodes++;
      if (empties === 0) return popcountPair(Plo, Phi) - popcountPair(Olo, Ohi);
      return solve1(Plo, Phi, lowestSquare(Elo, Ehi), alpha);
    }
    const s1 = lowestSquare(Elo, Ehi);
    const rLo = Elo ^ BIT_LO[s1]!, rHi = Ehi ^ BIT_HI[s1]!;
    const s2 = lowestSquare(rLo, rHi);
    if (empties === 2) return solve2(Plo, Phi, Olo, Ohi, (s1 ^ s2) < 32 ? s2 : s1, (s1 ^ s2) < 32 ? s1 : s2, alpha, beta, passed, ctx);
    return solve3(Plo, Phi, Olo, Ohi, s1, s2, lowestSquare(rLo ^ BIT_LO[s2]!, rHi ^ BIT_HI[s2]!), alpha, beta, passed, ctx);
  }
  if (++ctx.nodes >= exNextCheck) exCheckLimits(ctx);

  let best = -99;
  let rLo = Elo & QUADS_LO[odd]!, rHi = Ehi & QUADS_HI[odd]!;
  const lateLo = Elo ^ rLo, lateHi = Ehi ^ rHi;
  for (let pass = 0; pass < 2; pass++) {
    while ((rLo | rHi) !== 0) {
      const sq = lowestSquare(rLo, rHi);
      const bitLo = BIT_LO[sq]!, bitHi = BIT_HI[sq]!;
      rLo ^= bitLo; rHi ^= bitHi;
      if (((NEIGHBOR_LO[sq]! & Olo) | (NEIGHBOR_HI[sq]! & Ohi)) === 0) continue;
      flipsAt(sq, Plo, Phi, Olo, Ohi);
      const fLo = gmLo, fHi = gmHi;
      if ((fLo | fHi) === 0) continue;
      const cPlo = Olo ^ fLo, cPhi = Ohi ^ fHi, cOlo = Plo | bitLo | fLo, cOhi = Phi | bitHi | fHi;
      let v: number;
      if (empties === 4) {
        let eLo = Elo ^ bitLo, eHi = Ehi ^ bitHi;
        const s1 = lowestSquare(eLo, eHi);
        eLo ^= BIT_LO[s1]!; eHi ^= BIT_HI[s1]!;
        const s2 = lowestSquare(eLo, eHi);
        v = -solve3(cPlo, cPhi, cOlo, cOhi, s1, s2, lowestSquare(eLo ^ BIT_LO[s2]!, eHi ^ BIT_HI[s2]!), -beta, -alpha, false, ctx);
      } else {
        v = -solveSmall(cPlo, cPhi, cOlo, cOhi, empties - 1, odd ^ QUAD_BIT[sq]!, -beta, -alpha, false, ctx);
      }
      if (v > best) {
        best = v;
        if (v > alpha) {
          if (v >= beta) return v;
          alpha = v;
        }
      }
    }
    rLo = lateLo;
    rHi = lateHi;
  }
  if (best !== -99) return best;
  if (passed) return popcountPair(Plo, Phi) - popcountPair(Olo, Ohi);
  return -solveSmall(Olo, Ohi, Plo, Phi, empties, odd, -beta, -alpha, true, ctx);
}

/** Zobrist change when the disc on a square is flipped. */
const ZOB_FLIP_A = new Int32Array(64);
const ZOB_FLIP_B = new Int32Array(64);
for (let sq = 0; sq < 64; sq++) {
  ZOB_FLIP_A[sq] = ZOB_A[0]![sq]! ^ ZOB_A[1]![sq]!;
  ZOB_FLIP_B[sq] = ZOB_B[0]![sq]! ^ ZOB_B[1]![sq]!;
}

/** Hash of the position after `color` plays sq flipping (fLo, fHi), into exHashA/B. */
let exHashA = 0;
let exHashB = 0;
function exChildHash(hashA: number, hashB: number, color: Color, sq: number, fLo: number, fHi: number): void {
  const ci = color - 1;
  let a = hashA ^ ZOB_A[ci]![sq]! ^ ZOB_SIDE_A;
  let b = hashB ^ ZOB_B[ci]![sq]! ^ ZOB_SIDE_B;
  while (fLo !== 0) {
    const s = 31 - Math.clz32(fLo);
    fLo ^= 1 << s;
    a ^= ZOB_FLIP_A[s]!;
    b ^= ZOB_FLIP_B[s]!;
  }
  while (fHi !== 0) {
    const s = 31 - Math.clz32(fHi);
    fHi ^= 1 << s;
    a ^= ZOB_FLIP_A[s + 32]!;
    b ^= ZOB_FLIP_B[s + 32]!;
  }
  exHashA = a;
  exHashB = b;
}

const EX_DONE = -2_000_000_000;

/** Write the children for the given moves to exStack from `at` on (squares,
 *  flips and boards only); returns the end of the list. */
function exChildren(
  Plo: number, Phi: number, Olo: number, Ohi: number, restLo: number, restHi: number, at: number,
): number {
  while ((restLo | restHi) !== 0) {
    const sq = lowestSquare(restLo, restHi);
    const bitLo = BIT_LO[sq]!, bitHi = BIT_HI[sq]!;
    restLo ^= bitLo; restHi ^= bitHi;
    flipsAt(sq, Plo, Phi, Olo, Ohi);
    const fLo = gmLo, fHi = gmHi;
    exStack[at] = sq;
    exStack[at + 1] = fLo;
    exStack[at + 2] = fHi;
    exStack[at + 3] = Olo ^ fLo;
    exStack[at + 4] = Ohi ^ fHi;
    exStack[at + 5] = Plo | bitLo | fLo;
    exStack[at + 6] = Phi | bitHi | fHi;
    at += EX_F;
  }
  return at;
}

/** Generate the replies of the listed children and set their order values.
 *  `done` is a move that has been searched already. */
function exOrder(base: number, end: number, odd: number, done: number): void {
  for (let c = base; c < end; c += EX_F) {
    const sq = exStack[c]!;
    if (sq === done) { exStack[c + 9] = EX_DONE; continue; }
    genMoves(exStack[c + 3]!, exStack[c + 4]!, exStack[c + 5]!, exStack[c + 6]!);
    const mLo = gmLo, mHi = gmHi;
    exStack[c + 7] = mLo;
    exStack[c + 8] = mHi;
    // Fewest replies first, corner replies counting half extra; then odd
    // quadrants (parity) and the positional weight of the square.
    exStack[c + 9] = -popcountPair(mLo, mHi) * 1000 - popcountPair(mLo & CORNER_LO, mHi & CORNER_HI) * 500 + POS[sq]! * 10 +
      ((QUAD_BIT[sq]! & odd) !== 0 ? 500 : 0);
  }
}

/**
 * Exact PVS node, P (= color) to move, value in final discs. `moves` are P's
 * legal moves.
 */
function solveExact(
  Plo: number, Phi: number, Olo: number, Ohi: number, color: Color,
  alpha: number, beta: number, ply: number, hashA: number, hashB: number,
  empties: number, movesLo: number, movesHi: number, ctx: SearchContext,
): number {
  const nullWindow = beta - alpha <= 1;
  // Open-window nodes keep using the TT down to 5 empties so the displayed
  // exact lines (flag-0 entries) reach as far as before.
  if (empties <= (nullWindow ? EX_SHALLOW : 4)) {
    return solveSmall(Plo, Phi, Olo, Ohi, empties, oddQuadrants(~(Plo | Olo), ~(Phi | Ohi)), alpha, beta, false, ctx);
  }
  if (++ctx.nodes >= exNextCheck) exCheckLimits(ctx);

  if ((movesLo | movesHi) === 0) {
    genMoves(Olo, Ohi, Plo, Phi);
    if ((gmLo | gmHi) === 0) return popcountPair(Plo, Phi) - popcountPair(Olo, Ohi);
    return -solveExact(
      Olo, Ohi, Plo, Phi, opponent(color), -beta, -alpha, ply + 1,
      hashA ^ ZOB_SIDE_A, hashB ^ ZOB_SIDE_B, empties, gmLo, gmHi, ctx,
    );
  }

  // Stability: the opponent keeps its stable discs, so P ends at most at
  // 64 - 2 * stable. Only worth computing when alpha is within reach.
  if (nullWindow && alpha >= EX_STABILITY_ALPHA) {
    stableDiscs(Olo, Ohi);
    const upper = 64 - 2 * popcountPair(gmLo, gmHi);
    if (upper <= alpha) return upper;
  }

  const ttBase = (hashA & TT_MASK) << 3;
  let ttBestMove = -1;
  for (let e = ttBase; e < ttBase + 8; e += 4) {
    const meta = tt[e + 2]!;
    if (tt[e] === hashB && meta !== 0) {
      ttBestMove = (meta & 255) - 1;
      if ((meta & TT_EXACT) !== 0) {
        const v = scoreToExactDiscs(tt[e + 1]!);
        const flag = (meta >> 8) & 3;
        if (flag === 0) return v;
        if (flag === 1 ? v >= beta : v <= alpha) return v;
      }
      break;
    }
  }

  // Children live in this ply's slice of exStack. The table's move is searched
  // before the others are generated and ordered: it often cuts. From EX_ETC
  // empties on, a child already in the table may refute without any search.
  const base = ply * EX_STRIDE;
  const useEtc = nullWindow && empties >= EX_ETC;
  const needHash = !nullWindow || empties - 1 > EX_SHALLOW;
  const opp = opponent(color);
  const ttFirst = ttBestMove >= 0 && ((movesLo & BIT_LO[ttBestMove]!) | (movesHi & BIT_HI[ttBestMove]!)) !== 0;
  let end = base;
  if (useEtc) {
    end = exChildren(Plo, Phi, Olo, Ohi, movesLo, movesHi, base);
    for (let c = base; c < end; c += EX_F) {
      exChildHash(hashA, hashB, color, exStack[c]!, exStack[c + 1]!, exStack[c + 2]!);
      const cb = (exHashA & TT_MASK) << 3;
      for (let e = cb; e < cb + 8; e += 4) {
        const meta = tt[e + 2]!;
        if (tt[e] === exHashB && meta !== 0) {
          if ((meta & TT_EXACT) !== 0 && (meta & 0x100) === 0) {
            const v = -scoreToExactDiscs(tt[e + 1]!);
            if (v >= beta) return v;
          }
          break;
        }
      }
      exStack[c + 10] = exHashA;
      exStack[c + 11] = exHashB;
    }
  } else if (ttFirst) exChildren(Plo, Phi, Olo, Ohi, BIT_LO[ttBestMove]!, BIT_HI[ttBestMove]!, base);

  const alphaOrig = alpha;
  let best = -99;
  let bestSq = -1;
  const count = popcountPair(movesLo, movesHi);
  for (let i = 0; i < count; i++) {
    let c = base;
    if (i === 0 && ttFirst) {
      while (exStack[c] !== ttBestMove) c += EX_F;
      genMoves(exStack[c + 3]!, exStack[c + 4]!, exStack[c + 5]!, exStack[c + 6]!);
      exStack[c + 7] = gmLo;
      exStack[c + 8] = gmHi;
    } else {
      if (i === (ttFirst ? 1 : 0)) {
        if (!useEtc) end = exChildren(Plo, Phi, Olo, Ohi, movesLo, movesHi, base);
        exOrder(base, end, oddQuadrants(~(Plo | Olo), ~(Phi | Ohi)), ttFirst ? ttBestMove : -1);
      }
      // Selection sort step: most nodes cut off after a move or two.
      let top = EX_DONE;
      for (let j = base; j < end; j += EX_F) {
        if (exStack[j + 9]! > top) { top = exStack[j + 9]!; c = j; }
      }
      exStack[c + 9] = EX_DONE;
    }
    const sq = exStack[c]!;
    const cPlo = exStack[c + 3]!, cPhi = exStack[c + 4]!, cOlo = exStack[c + 5]!, cOhi = exStack[c + 6]!;
    const mLo = exStack[c + 7]!, mHi = exStack[c + 8]!;
    let hA = 0, hB = 0;
    if (useEtc) { hA = exStack[c + 10]!; hB = exStack[c + 11]!; }
    else if (needHash) {
      exChildHash(hashA, hashB, color, sq, exStack[c + 1]!, exStack[c + 2]!);
      hA = exHashA; hB = exHashB;
    }
    let v: number;
    if (i === 0 || nullWindow) {
      v = -solveExact(cPlo, cPhi, cOlo, cOhi, opp, -beta, -alpha, ply + 1, hA, hB, empties - 1, mLo, mHi, ctx);
    } else {
      v = -solveExact(cPlo, cPhi, cOlo, cOhi, opp, -alpha - 1, -alpha, ply + 1, hA, hB, empties - 1, mLo, mHi, ctx);
      if (v > alpha && v < beta) {
        // v is a proven lower bound; keep the window open around it so the
        // re-search stores a flag-0 entry.
        v = -solveExact(cPlo, cPhi, cOlo, cOhi, opp, -beta, 1 - v, ply + 1, hA, hB, empties - 1, mLo, mHi, ctx);
      }
    }
    if (v > best) {
      best = v;
      bestSq = sq;
      if (v > alpha) {
        alpha = v;
        if (v >= beta) break;
      }
    }
  }

  // Same replacement policy as the heuristic search.
  let e = ttBase + 4;
  const m0 = tt[ttBase + 2]!;
  if (m0 !== 0 && tt[ttBase] === hashB) e = ttBase;
  else if (tt[ttBase + 6] !== 0 && tt[ttBase + 4] === hashB) e = ttBase + 4;
  else if (empties + 1 >= m0 >> 12) e = ttBase;
  tt[e] = hashB;
  tt[e + 1] = discsToScore(best);
  tt[e + 2] = (empties + 1) << 12 | TT_EXACT | (best <= alphaOrig ? 0x200 : best >= beta ? 0x100 : 0) | (bestSq + 1);
  tt[e + 3] = NO_EVAL;
  return best;
}
/**
 * Exact root search. With `fullScores` every move gets its exact score;
 * otherwise only the best one is exact and the rest are upper bounds.
 */
function searchRootExact(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  color: Color, empties: number, fullScores: boolean, ctx: SearchContext,
): RootResult {
  exNextCheck = 0;
  const { a: hashA, b: hashB } = hashPosition(Plo, Phi, Olo, Ohi, color);
  setPatternIndices(Plo, Phi, Olo, Ohi, color, 0);
  genMoves(Plo, Phi, Olo, Ohi);
  let restLo = gmLo, restHi = gmHi;
  const opp = opponent(color);

  interface RootChild {
    sq: number; cPlo: number; cPhi: number; cOlo: number; cOhi: number;
    mLo: number; mHi: number; hA: number; hB: number;
    guess: number; score: number;
  }
  const children: RootChild[] = [];
  while ((restLo | restHi) !== 0) {
    let sq: number;
    if (restLo !== 0) { sq = 31 - Math.clz32(restLo); restLo ^= BIT_LO[sq]!; }
    else { sq = 63 - Math.clz32(restHi); restHi ^= BIT_HI[sq]!; }
    flipsAt(sq, Plo, Phi, Olo, Ohi);
    const fLo = gmLo, fHi = gmHi;
    const cPlo = Olo ^ fLo, cPhi = Ohi ^ fHi;
    const cOlo = Plo | BIT_LO[sq]! | fLo, cOhi = Phi | BIT_HI[sq]! | fHi;
    genMoves(cPlo, cPhi, cOlo, cOhi);
    const mLo = gmLo, mHi = gmHi;
    exChildHash(hashA, hashB, color, sq, fLo, fHi);
    const hA = exHashA, hB = exHashB;
    let guess = -popcountPair(mLo, mHi) * 100;
    if (empties >= 10) {
      updatePatternIndices(0, sq, fLo, fHi, color);
      midEnter(1, 1, NO_EVAL);
      guess = -negamaxMid(cPlo, cPhi, cOlo, cOhi, opp, Math.min(EX_ROOT_DEPTH, empties - 6), -INF, INF, 1,
        hA, hB, empties - 1, mLo, mHi, true, ctx);
    }
    children.push({ sq, cPlo, cPhi, cOlo, cOhi, mLo, mHi, hA, hB, guess, score: 0 });
  }
  children.sort((x, y) => y.guess - x.guess);

  const solveChild = (ch: RootChild, alpha: number, beta: number): number => {
    return -solveExact(ch.cPlo, ch.cPhi, ch.cOlo, ch.cOhi, opp, -beta, -alpha, 1, ch.hA, ch.hB, empties - 1, ch.mLo, ch.mHi, ctx);
  };
  /** Repeat `search` with moving windows until the value is strictly inside. */
  const aspirate = (guess: number, search: (alpha: number, beta: number) => number): number => {
    let step = EX_ASPIRATION;
    let lo = -65, hi = 65;
    if (empties >= 10) {
      const g = Math.max(-60, Math.min(60, Math.round(guess / 100)));
      lo = g - step; hi = g + step;
    }
    for (;;) {
      const v = search(lo, hi);
      if (v > lo && v < hi) return v;
      step *= 2;
      // v is a proven bound on the failing side.
      if (v <= lo) { hi = v + 1; lo = Math.max(-65, v - step); }
      else { lo = v - 1; hi = Math.min(65, v + step); }
    }
  };

  if (fullScores) {
    for (const ch of children) ch.score = aspirate(ch.guess, (a, b) => solveChild(ch, a, b));
  } else {
    aspirate(children[0]!.guess, (lo, hi) => {
      let best = -99;
      let a = lo;
      for (let i = 0; i < children.length; i++) {
        const ch = children[i]!;
        let v: number;
        if (i === 0) v = solveChild(ch, a, hi);
        else {
          v = solveChild(ch, a, a + 1);
          if (v > a && v < hi) v = solveChild(ch, v - 1, hi);
        }
        ch.score = v;
        if (v > best) best = v;
        if (v > a) a = v;
        if (v >= hi) {
          // Failed high: try this move first in the re-search.
          children.splice(i, 1);
          children.unshift(ch);
          break;
        }
      }
      return best;
    });
  }
  const scored = children
    .map((ch) => ({ move: ch.sq, score: discsToScore(ch.score) }))
    .sort((x, y) => y.score - x.score);
  return { move: scored[0]!.move, score: scored[0]!.score, nodes: ctx.nodes, scored };
}

// ---- Heuristic (midgame) search ---------------------------------------------
// Split from the exact solver: same PVS/TT conventions, but no per-node
// allocation. Children live in flat per-ply arrays, flips are generated only
// when a move is actually tried (below ORDER_DEPTH), and pattern indices are
// derived only once the child has missed in the transposition table.

const MID_W = 34; // max legal moves per position (33) + 1
const MID_PLIES = 80; // same bound as patStack
const midSq = new Int32Array(MID_PLIES * MID_W);
const midFLo = new Int32Array(MID_PLIES * MID_W);
const midFHi = new Int32Array(MID_PLIES * MID_W);
const midMLo = new Int32Array(MID_PLIES * MID_W);
const midMHi = new Int32Array(MID_PLIES * MID_W);
const midOrd = new Int32Array(MID_PLIES * MID_W);
/** Child hashes, filled in only where the children are looked up early. */
const midHA = new Int32Array(MID_PLIES * MID_W);
const midHB = new Int32Array(MID_PLIES * MID_W);
/** 1 when patStack[ply] matches the position being searched at that ply. */
const midPatValid = new Uint8Array(MID_PLIES + 1);
/** Static evaluation of the position at this ply and of each child (for the
 *  side to move there), NO_EVAL = not computed. */
const midEv = new Int32Array(MID_PLIES + 1);
const midChildEv = new Int32Array(MID_PLIES * MID_W);
/** What this ply's slice of the mid* arrays holds for the position: 0 nothing,
 *  1 the moves (flips where already generated, else 0), 2 also all flips, child
 *  moves and policy scores. Probes and re-searches of a node share it. */
const midGen = new Uint8Array(MID_PLIES + 1);
/** Move played from this ply (index into the mid* arrays). */
const midCur = new Int32Array(MID_PLIES + 1);
/** Order values are in sixteenths, the step of the history bonus. */
const POS_ORDER = Int32Array.from(POS, (v, sq) => 16 * (v * 20 + (CORNERS.includes(sq) ? 50000 : 0)));
const midPol = new Int32Array(MID_W * MID_PLIES);
// Error of a search of depth d (0 = static evaluation) as a prediction of the
// final result at 13-20 empties: mean and standard deviation in units.
const END_BIAS = [40, -20, 30, 50, 0, 45, 0, 45, 5, 40, 5];
const END_SIGMA = [770, 690, 620, 565, 510, 485, 455, 435, 415, 385, 365];
/** Margins (sigmas) of the successive passes over the ending; the pass after
 *  the last one searches without pruning and is exact. */
const END_T = [1.0, 1.5, 2.2];
let endPass = 0;

/** Largest final disc difference whose score does not exceed `score`. */
function discsBelow(score: number): number {
  const d = score >= 150 ? Math.floor((score - 50) / 100) : score >= 0 ? 0 : Math.min(-1, Math.floor((score + 50) / 100));
  return d < -65 ? -65 : d > 65 ? 65 : d;
}

const IS_CORNER = Uint8Array.from(POS, (_, sq) => (CORNERS.includes(sq) ? 1 : 0));

const ORD_DONE = -0x80000000;

/** A new position at `ply`: forget what was cached for the previous one. */
function midEnter(ply: number, patValid: number, ev: number): void {
  midPatValid[ply] = patValid;
  midEv[ply] = ev;
  midGen[ply] = 0;
}

function midCountLeaf(ctx: SearchContext): void {
  ctx.nodes++;
  if ((ctx.nodes & 2047) === 0 && (performance.now() > ctx.deadline || ctx.nodes > ctx.nodeLimit)) {
    throw new SearchTimeout();
  }
}

/** Fill in all flips, child moves and policy scores of this ply's move list. */
function midGenerate(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  color: Color, ply: number, base: number, end: number, empties: number, usePol: boolean,
): void {
  for (let c = base; c < end; c++) {
    const sq = midSq[c]!;
    if ((midFLo[c]! | midFHi[c]!) === 0) {
      flipsAt(sq, Plo, Phi, Olo, Ohi);
      midFLo[c] = gmLo; midFHi[c] = gmHi;
    }
    const fLo = midFLo[c]!, fHi = midFHi[c]!;
    genMoves(Olo ^ fLo, Ohi ^ fHi, Plo | BIT_LO[sq]! | fLo, Phi | BIT_HI[sq]! | fHi);
    midMLo[c] = gmLo; midMHi[c] = gmHi;
    if (usePol) midPol[c] = policyScore(sq, 64 - empties, popcountPair(gmLo, gmHi), color, patStack[ply]!);
  }
  midGen[ply] = 2;
}

/** Leaf value after the parent has filled patStack[ply]. */
function midLeaf(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  color: Color, ply: number, empties: number, ctx: SearchContext,
): number {
  midCountLeaf(ctx);
  genMoves(Plo, Phi, Olo, Ohi);
  const mLo = gmLo, mHi = gmHi;
  genMoves(Olo, Ohi, Plo, Phi);
  if ((mLo | mHi | gmLo | gmHi) === 0) {
    const diff = popcountPair(Plo, Phi) - popcountPair(Olo, Ohi);
    return diff * 100 + Math.sign(diff) * 50;
  }
  return evaluateBits(Plo, Phi, Olo, Ohi, empties, popcountPair(mLo, mHi), popcountPair(gmLo, gmHi), color, ply);
}

/** Static evaluation of the position at `ply`, computed once. */
function midEval(
  Plo: number, Phi: number, Olo: number, Ohi: number, movesLo: number, movesHi: number,
  color: Color, ply: number, empties: number, hashA: number, hashB: number,
): number {
  let ev = midEv[ply]!;
  if (ev === NO_EVAL) {
    ev = evProbe(hashA, hashB);
    if (ev !== NO_EVAL) return midEv[ply] = ev;
    if (midPatValid[ply] === 0) midDerivePatterns(ply, color);
    genMoves(Olo, Ohi, Plo, Phi);
    ev = evaluateBits(Plo, Phi, Olo, Ohi, empties, popcountPair(movesLo, movesHi), popcountPair(gmLo, gmHi), color, ply);
    midEv[ply] = ev;
    evStore(hashA, hashB, ev);
  }
  return ev;
}

function midStore(ttBase: number, hashB: number, depth: number, flag: number, score: number, move: number, ev: number): void {
  // Update the matching entry if present; otherwise take the depth-preferred
  // slot when at least as deep, else the always-replace slot. A heuristic
  // entry never evicts an exact entry from the depth-preferred slot, nor any
  // exact entry for the same position.
  const m0 = tt[ttBase + 2]!, m1 = tt[ttBase + 6]!;
  let i = ttBase + 4, old = m1;
  if (m0 !== 0 && tt[ttBase] === hashB) { i = ttBase; old = m0; }
  else if (m1 !== 0 && tt[ttBase + 4] === hashB) i = ttBase + 4;
  else if (m0 === 0 || (depth + 1 >= m0 >> 12 && (m0 & TT_EXACT) === 0)) { i = ttBase; old = m0; }
  if ((old & TT_EXACT) !== 0 && tt[i] === hashB) return;
  tt[i] = hashB;
  tt[i + 1] = score;
  tt[i + 2] = (depth + 1) << 12 | flag << 8 | (move + 1);
  tt[i + 3] = ev;
}

/** Best move stored for the position, -1 = none. */
function ttMoveOf(ttBase: number, hashB: number): number {
  if (tt[ttBase] === hashB && tt[ttBase + 2] !== 0) return (tt[ttBase + 2]! & 255) - 1;
  if (tt[ttBase + 4] === hashB && tt[ttBase + 6] !== 0) return (tt[ttBase + 6]! & 255) - 1;
  return -1;
}

/**
 * Heuristic negamax with PVS and Multi-ProbCut. Score from P's perspective.
 * `movesLo/Hi`: legal moves for P if the parent already computed them.
 */
function negamaxMid(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  color: Color,
  depth: number,
  alpha: number,
  beta: number,
  ply: number,
  hashA: number,
  hashB: number,
  empties: number,
  movesLo: number,
  movesHi: number,
  hasMyMoves: boolean,
  ctx: SearchContext,
): number {
  if (depth <= 0) {
    let v = evProbe(hashA, hashB);
    if (v !== NO_EVAL) { midCountLeaf(ctx); return v; }
    if (midPatValid[ply] === 0) midDerivePatterns(ply, color);
    v = midLeaf(Plo, Phi, Olo, Ohi, color, ply, empties, ctx);
    evStore(hashA, hashB, v);
    return v;
  }
  if (++ctx.nodes >= exNextCheck) exCheckLimits(ctx);
  // Searching to the end of the game: scores are final discs, moves are still
  // pruned by probability (END_SIGMA) and the last plies are solved exactly.
  const toEnd = depth >= empties;
  if (!hasMyMoves) {
    genMoves(Plo, Phi, Olo, Ohi);
    movesLo = gmLo; movesHi = gmHi;
  }
  const opp = (3 - color) as Color;
  if ((movesLo | movesHi) === 0) {
    genMoves(Olo, Ohi, Plo, Phi);
    const oppLo = gmLo, oppHi = gmHi;
    if ((oppLo | oppHi) === 0) {
      const diff = popcountPair(Plo, Phi) - popcountPair(Olo, Ohi);
      return diff * 100 + Math.sign(diff) * 50;
    }
    // Pass: board unchanged.
    if (midPatValid[ply] === 0) midDerivePatterns(ply, color);
    patStack[ply + 1]!.set(patStack[ply]!);
    midEnter(ply + 1, 1, NO_EVAL);
    return -negamaxMid(Olo, Ohi, Plo, Phi, opp, toEnd ? depth : depth - 1, -beta, -alpha,
      ply + 1, hashA ^ ZOB_SIDE_A, hashB ^ ZOB_SIDE_B, empties, oppLo, oppHi, true, ctx);
  }

  if (toEnd && empties <= ENGINE_TUNING.endSolve) {
    return discsToScore(solveExact(Plo, Phi, Olo, Ohi, color, discsBelow(alpha), -discsBelow(-beta), ply, hashA, hashB,
      empties, movesLo, movesHi, ctx));
  }
  if (depth === 1) return mid1(Plo, Phi, Olo, Ohi, color, alpha, beta, ply, hashA, hashB, empties, movesLo, movesHi, ctx);
  // Results of a stricter pass over the ending count as deeper ones.
  const ttd = toEnd ? empties + 20 * endPass : depth;
  const ttBase = (hashA & TT_MASK) << 3;
  let ttBestMove = -1;
  for (let e = ttBase; e < ttBase + 8; e += 4) {
    const meta = tt[e + 2]!;
    if (tt[e] === hashB && meta !== 0) {
      if (midEv[ply] === NO_EVAL) midEv[ply] = tt[e + 3]!;
      ttBestMove = (meta & 255) - 1;
      if (meta >> 12 > ttd || (meta & TT_EXACT) !== 0) {
        const s = tt[e + 1]!;
        const flag = (meta >> 8) & 3;
        if (flag === 0) return s;
        if (flag === 1 && s >= beta) return s;
        if (flag === 2 && s <= alpha) return s;
      }
      break;
    }
  }

  // Multi-ProbCut (null windows only). The static evaluation comes first: it
  // cuts by itself when far outside the window, and otherwise decides which
  // of the two shallow probes is worth running at all. Probes may nest.
  const t = ENGINE_TUNING.mpcSelectivity;
  if (toEnd && beta - alpha <= 1 && endPass < END_T.length) {
    const ev = midEval(Plo, Phi, Olo, Ohi, movesLo, movesHi, color, ply, empties, hashA, hashB) + END_BIAS[0]!;
    const k = END_T[endPass]! * ENGINE_TUNING.endT;
    const wide = k * ENGINE_TUNING.endEval * END_SIGMA[0]!;
    let cut = 0;
    if (ev - wide >= beta) cut = 1;
    else if (ev + wide <= alpha) cut = -1;
    else {
      const shallow = Math.min(END_SIGMA.length - 1, (empties >> 2) * 2 - 2 + (empties & 1));
      const margin = Math.round(k * END_SIGMA[shallow]!), slack = END_SIGMA[0]! * 0.7;
      const hi = beta + margin - END_BIAS[shallow]!, lo = alpha - margin - END_BIAS[shallow]!;
      if (ev + slack >= hi && negamaxMid(Plo, Phi, Olo, Ohi, color, shallow, hi - 1, hi,
        ply, hashA, hashB, empties, movesLo, movesHi, true, ctx) >= hi) cut = 1;
      else if (ev - slack <= lo && negamaxMid(Plo, Phi, Olo, Ohi, color, shallow, lo, lo + 1,
        ply, hashA, hashB, empties, movesLo, movesHi, true, ctx) <= lo) cut = -1;
    }
    if (cut !== 0) {
      const bound = cut > 0 ? beta : alpha;
      midStore(ttBase, hashB, ttd, cut > 0 ? 1 : 2, bound, ttBestMove, midEv[ply]!);
      return bound;
    }
    if (ttBestMove < 0) {
      ttBestMove = ttMoveOf(ttBase, hashB);
    }
  } else if (t > 0 && beta - alpha <= 1 && empties > depth && depth < MPC_SHALLOW.length) {
    const ev = midEval(Plo, Phi, Olo, Ohi, movesLo, movesHi, color, ply, empties, hashA, hashB);
    const deepGuess = ev + MPC_EVAL_BIAS[depth]!;
    const evalMargin = ENGINE_TUNING.mpcEvalMargin * MPC_EVAL_SIGMA[depth]!;
    let cut = 0;
    if (deepGuess - evalMargin >= beta) cut = 1;
    else if (deepGuess + evalMargin <= alpha) cut = -1;
    else if (depth >= 3) {
      const shallow = MPC_SHALLOW[depth]!;
      const margin = Math.round(t * MPC_SIGMA[mpcBand(empties)]![depth]!);
      const guess = ev + MPC_EVAL_BIAS[shallow]!;
      const slack = MPC_EVAL_SIGMA[shallow]!;
      const hi = beta + margin, lo = alpha - margin;
      if (guess + slack >= hi && negamaxMid(Plo, Phi, Olo, Ohi, color, shallow, hi - 1, hi,
        ply, hashA, hashB, empties, movesLo, movesHi, true, ctx) >= hi) cut = 1;
      else if (guess - slack <= lo && negamaxMid(Plo, Phi, Olo, Ohi, color, shallow, lo, lo + 1,
        ply, hashA, hashB, empties, movesLo, movesHi, true, ctx) <= lo) cut = -1;
    }
    if (cut !== 0) {
      const bound = cut > 0 ? beta : alpha;
      midStore(ttBase, hashB, ttd, cut > 0 ? 1 : 2, bound, ttBestMove, midEv[ply]!);
      return bound;
    }
    // A failed probe still leaves a good first move in the table.
    if (ttBestMove < 0) {
      ttBestMove = ttMoveOf(ttBase, hashB);
    }
  }

  if (midPatValid[ply] === 0) midDerivePatterns(ply, color);
  const base = ply * MID_W;
  const hist = ctx.history[ply & 1]!;
  const k0 = ctx.killers[ply * 2]!, k1 = ctx.killers[ply * 2 + 1]!;
  const usePol = ENGINE_TUNING.policy;
  const full = depth >= (usePol ? ENGINE_TUNING.orderDepth : ORDER_DEPTH);
  let n = 0, ttAt = -1;
  if (midGen[ply] === 0) {
    for (let rest = movesLo; rest !== 0; n++) {
      const sq = 31 - Math.clz32(rest & -rest); rest &= rest - 1;
      if (sq === ttBestMove) ttAt = base + n;
      midSq[base + n] = sq;
      midFLo[base + n] = 0; midFHi[base + n] = 0; midChildEv[base + n] = NO_EVAL;
    }
    for (let rest = movesHi; rest !== 0; n++) {
      const sq = 63 - Math.clz32(rest & -rest); rest &= rest - 1;
      if (sq === ttBestMove) ttAt = base + n;
      midSq[base + n] = sq;
      midFLo[base + n] = 0; midFHi[base + n] = 0; midChildEv[base + n] = NO_EVAL;
    }
    midGen[ply] = 1;
  } else {
    n = popcountPair(movesLo, movesHi);
    for (let c = base; c < base + n; c++) if (midSq[c] === ttBestMove) ttAt = c;
  }
  const end = base + n;
  // The table's move is searched before the others are generated and ordered:
  // it often cuts. (Without the policy net the order depends on the history,
  // which that search changes, so everything is ordered first.)
  const ttFirst = ttAt >= 0 && (usePol || !full);
  let topPol = -INF;

  const zca = ZOB_A[color - 1]!, zcb = ZOB_B[color - 1]!;
  const zoa = ZOB_A[2 - color]!, zob = ZOB_B[2 - color]!;
  const alphaOrig = alpha;
  let best = -INF;
  let bestSq = -1;

  for (let i = 0; i < n; i++) {
    let c = base;
    if (i === 0 && ttFirst) c = ttAt;
    else {
      if (i === (ttFirst ? 1 : 0)) {
        if (full && midGen[ply] !== 2) midGenerate(Plo, Phi, Olo, Ohi, color, ply, base, end, empties, usePol);
        if (toEnd && full && ENGINE_TUNING.endOrder) {
          for (let j = base; j < end; j++) {
            if (ttFirst && j === ttAt) continue;
            exChildHash(hashA, hashB, color, midSq[j]!, midFLo[j]!, midFHi[j]!);
            midHA[j] = exHashA; midHB[j] = exHashB;
            const cb = (exHashA & TT_MASK) << 3;
            for (let e = cb; e < cb + 8; e += 4) {
              const meta = tt[e + 2]!;
              if (tt[e] === exHashB && meta !== 0) {
                if ((meta >> 12 >= ttd || (meta & TT_EXACT) !== 0) && (meta & 0x100) === 0 && -tt[e + 1]! >= beta) return -tt[e + 1]!;
                if (midChildEv[j] === NO_EVAL) midChildEv[j] = tt[e + 3]!;
                break;
              }
            }
          }
          for (let j = base; j < end; j++) {
            if (midChildEv[j] !== NO_EVAL || ttFirst && j === ttAt) continue;
            const hA = midHA[j]!, hB = midHB[j]!, known = evProbe(hA, hB);
            if (known !== NO_EVAL) { midCountLeaf(ctx); midChildEv[j] = known; continue; }
            const sq = midSq[j]!, fLo = midFLo[j]!, fHi = midFHi[j]!;
            updatePatternIndices(ply, sq, fLo, fHi, color);
            const v = midLeaf(Olo ^ fLo, Ohi ^ fHi, Plo | BIT_LO[sq]! | fLo, Phi | BIT_HI[sq]! | fHi, opp, ply + 1, empties - 1, ctx);
            midChildEv[j] = v;
            evStore(hA, hB, v);
          }
        }
        for (let j = base; j < end; j++) {
          const sq = midSq[j]!;
          let order: number;
          if (full && usePol) {
            const v = midPol[j]!;
            if (v > topPol) topPol = v;
            order = v * 160;
            if (toEnd && ENGINE_TUNING.endOrder && midChildEv[j] !== NO_EVAL) order -= popcountPair(midMLo[j]!, midMHi[j]!) * 6400 + midChildEv[j]! * 16;
            if (sq === ttBestMove) order += 16_000_000;
          } else {
            order = POS_ORDER[sq]! + (hist[sq]! < 4000 ? hist[sq]! : 4000);
            if (sq === ttBestMove) order += 16_000_000;
            else if (sq === k0 || sq === k1) order += 128_000;
            if (full) order -= popcountPair(midMLo[j]!, midMHi[j]!) * 960;
          }
          if (full && (midMLo[j]! | midMHi[j]!) === 0) order += 320_000; // forcing a pass
          midOrd[j] = order;
        }
        if (ttFirst) midOrd[ttAt] = ORD_DONE;
      }
      // Lazy selection: most cut nodes only ever need the first move or two.
      let top = ORD_DONE;
      for (let j = base; j < end; j++) if (midOrd[j]! > top) { top = midOrd[j]!; c = j; }
      midOrd[c] = ORD_DONE;
    }
    const sq = midSq[c]!;
    if (i === 0) bestSq = sq;
    const bLo = BIT_LO[sq]!, bHi = BIT_HI[sq]!;
    if ((midFLo[c]! | midFHi[c]!) === 0) {
      flipsAt(sq, Plo, Phi, Olo, Ohi);
      midFLo[c] = gmLo; midFHi[c] = gmHi;
    }
    const fLo = midFLo[c]!, fHi = midFHi[c]!;
    const nPlo = Olo ^ fLo, nPhi = Ohi ^ fHi;
    const nOlo = Plo | bLo | fLo, nOhi = Phi | bHi | fHi;
    let score: number;
    {
      let hA = hashA ^ zca[sq]! ^ ZOB_SIDE_A;
      let hB = hashB ^ zcb[sq]! ^ ZOB_SIDE_B;
      let f = fLo;
      while (f !== 0) {
        const bit = f & -f; f ^= bit;
        const q = 31 - Math.clz32(bit);
        hA ^= zca[q]! ^ zoa[q]!; hB ^= zcb[q]! ^ zob[q]!;
      }
      f = fHi;
      while (f !== 0) {
        const bit = f & -f; f ^= bit;
        const q = 63 - Math.clz32(bit);
        hA ^= zca[q]! ^ zoa[q]!; hB ^= zcb[q]! ^ zob[q]!;
      }
      midCur[ply] = c;
      midEnter(ply + 1, 0, midChildEv[c]!);
      // At i = 0 the child moves may not have been generated yet.
      const known = midGen[ply] === 2;
      const mLo = midMLo[c]!, mHi = midMHi[c]!;
      if (i === 0) {
        score = -negamaxMid(nPlo, nPhi, nOlo, nOhi, opp, depth - 1, -beta, -alpha,
          ply + 1, hA, hB, empties - 1, mLo, mHi, known, ctx);
      } else {
        // Null-window search; late moves first at reduced depth, and any
        // reduced search beating alpha is repeated at full depth.
        const reduction = usePol && !toEnd && ENGINE_TUNING.polGap > 0 && full && depth >= ENGINE_TUNING.polRedDepth && sq !== ttBestMove
          ? (topPol - midPol[c]! > 2 * ENGINE_TUNING.polGap ? 2 : topPol - midPol[c]! > ENGINE_TUNING.polGap ? 1 : 0)
          : ENGINE_TUNING.lmr && !toEnd && depth >= 5 && i >= 4 && sq !== ttBestMove && IS_CORNER[sq] === 0
          ? (i >= 9 ? 2 : 1) : 0;
        score = -negamaxMid(nPlo, nPhi, nOlo, nOhi, opp, depth - 1 - reduction, -alpha - 1, -alpha,
          ply + 1, hA, hB, empties - 1, mLo, mHi, known, ctx);
        if (score > alpha && reduction > 0) {
          score = -negamaxMid(nPlo, nPhi, nOlo, nOhi, opp, depth - 1, -alpha - 1, -alpha,
            ply + 1, hA, hB, empties - 1, mLo, mHi, known, ctx);
        }
        if (score > alpha && score < beta) {
          score = -negamaxMid(nPlo, nPhi, nOlo, nOhi, opp, depth - 1, -beta, -alpha,
            ply + 1, hA, hB, empties - 1, mLo, mHi, known, ctx);
        }
      }
    }
    if (score > best) { best = score; bestSq = sq; }
    if (best > alpha) alpha = best;
    if (alpha >= beta) {
      hist[sq]! += depth * depth;
      if (k0 !== sq) {
        ctx.killers[ply * 2 + 1] = ctx.killers[ply * 2]!;
        ctx.killers[ply * 2] = sq;
      }
      break;
    }
  }
  midStore(ttBase, hashB, ttd, best <= alphaOrig ? 2 : best >= beta ? 1 : 0, best, bestSq, midEv[ply]!);
  return best;
}

/** negamaxMid for depth 1 with legal moves: the same search, but the children
 *  are leaves. About half of all inner nodes end up here. */
function mid1(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  color: Color, alpha: number, beta: number, ply: number, hashA: number, hashB: number,
  empties: number, movesLo: number, movesHi: number, ctx: SearchContext,
): number {
  const ttBase = (hashA & TT_MASK) << 3;
  let ttBestMove = -1;
  for (let e = ttBase; e < ttBase + 8; e += 4) {
    const meta = tt[e + 2]!;
    if (tt[e] === hashB && meta !== 0) {
      if (midEv[ply] === NO_EVAL) midEv[ply] = tt[e + 3]!;
      ttBestMove = (meta & 255) - 1;
      if (meta >> 12 > 1 || (meta & TT_EXACT) !== 0) {
        const s = tt[e + 1]!;
        const flag = (meta >> 8) & 3;
        if (flag === 0) return s;
        if (flag === 1 && s >= beta) return s;
        if (flag === 2 && s <= alpha) return s;
      }
      break;
    }
  }
  if (ENGINE_TUNING.mpcSelectivity > 0 && beta - alpha <= 1) {
    const guess = midEval(Plo, Phi, Olo, Ohi, movesLo, movesHi, color, ply, empties, hashA, hashB) + MPC_EVAL_BIAS[1]!;
    const margin = ENGINE_TUNING.mpcEvalMargin * MPC_EVAL_SIGMA[1]!;
    const cut = guess - margin >= beta ? 1 : guess + margin <= alpha ? 2 : 0;
    if (cut !== 0) {
      const bound = cut === 1 ? beta : alpha;
      midStore(ttBase, hashB, 1, cut, bound, ttBestMove, midEv[ply]!);
      return bound;
    }
  }
  const base = ply * MID_W;
  const hist = ctx.history[ply & 1]!;
  const k0 = ctx.killers[ply * 2]!, k1 = ctx.killers[ply * 2 + 1]!;
  const fresh = midGen[ply] === 0;
  let end = base, c = base, top = ORD_DONE;
  for (let lo = movesLo, hi = movesHi; (lo | hi) !== 0; end++) {
    let sq: number;
    if (lo !== 0) { sq = 31 - Math.clz32(lo & -lo); lo &= lo - 1; }
    else { sq = 63 - Math.clz32(hi & -hi); hi &= hi - 1; }
    if (fresh) {
      midSq[end] = sq;
      midFLo[end] = 0; midFHi[end] = 0; midChildEv[end] = NO_EVAL;
    }
    const h = hist[sq]!;
    const order = POS_ORDER[sq]! + (h < 4000 ? h : 4000) + (sq === ttBestMove ? 1_000_000_000 : sq === k0 || sq === k1 ? 128_000 : 0);
    midOrd[end] = order;
    if (order > top) { top = order; c = end; }
  }
  if (fresh) midGen[ply] = 1;

  const opp = (3 - color) as Color;
  const alphaOrig = alpha;
  let best = -INF;
  let bestSq = midSq[c]!;
  for (;;) {
    const sq = midSq[c]!;
    midOrd[c] = ORD_DONE;
    let v = midChildEv[c]!;
    if (v !== NO_EVAL) midCountLeaf(ctx);
    else {
      let fLo = midFLo[c]!, fHi = midFHi[c]!;
      if ((fLo | fHi) === 0) {
        flipsAt(sq, Plo, Phi, Olo, Ohi);
        fLo = gmLo; fHi = gmHi;
        midFLo[c] = fLo; midFHi[c] = fHi;
      }
      exChildHash(hashA, hashB, color, sq, fLo, fHi);
      const hA = exHashA, hB = exHashB;
      v = evProbe(hA, hB);
      if (v !== NO_EVAL) midCountLeaf(ctx);
      else {
        if (midPatValid[ply] === 0) midDerivePatterns(ply, color);
        updatePatternIndices(ply, sq, fLo, fHi, color);
        v = midLeaf(Olo ^ fLo, Ohi ^ fHi, Plo | BIT_LO[sq]! | fLo, Phi | BIT_HI[sq]! | fHi, opp, ply + 1, empties - 1, ctx);
        evStore(hA, hB, v);
      }
      midChildEv[c] = v;
    }
    v = -v;
    if (v > best) { best = v; bestSq = sq; }
    if (best > alpha) alpha = best;
    if (alpha >= beta) {
      hist[sq]!++;
      if (k0 !== sq) {
        ctx.killers[ply * 2 + 1] = k0;
        ctx.killers[ply * 2] = sq;
      }
      break;
    }
    top = ORD_DONE;
    for (let j = base; j < end; j++) if (midOrd[j]! > top) { top = midOrd[j]!; c = j; }
    if (top === ORD_DONE) break;
  }
  midStore(ttBase, hashB, 1, best <= alphaOrig ? 2 : best >= beta ? 1 : 0, best, bestSq, midEv[ply]!);
  return best;
}

/** Fill patStack[ply] from its parent; `color` is the side to move at `ply`. */
function midDerivePatterns(ply: number, color: Color): void {
  const c = midCur[ply - 1]!;
  updatePatternIndices(ply - 1, midSq[c]!, midFLo[c]!, midFHi[c]!, (3 - color) as Color);
  midPatValid[ply] = 1;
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
  /** Play from the AI opening book (book.ts). */
  solvedBook?: boolean;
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
      const base = (a & TT_MASK) << 3;
      move = -1;
      // Prefer the deeper / exact slot when both match. A line labelled as
      // exact may only follow entries whose move is proven best: bound
      // entries (flag 1/2) carry a cutoff or merely first-tried move.
      const provenOnly = extend && exactExtend;
      let bestDepth = -1;
      for (let e = base; e < base + 8; e += 4) {
        const meta = tt[e + 2]!;
        if (meta !== 0 && tt[e] === b) {
          const exact = (meta & TT_EXACT) !== 0;
          if (provenOnly && (!exact || (meta & 0x300) !== 0)) continue;
          const d = (meta >> 12) - 1 + (exact ? 1000 : 0);
          if (d > bestDepth) { bestDepth = d; move = (meta & 255) - 1; }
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
  1: { depth: 2, timeMs: 150, exactEmpties: 6, exactTimeMs: 250, blunderWindow: 525, randomRate: 0.2, openingWindow: 0, openingDiscs: 0, exactAttemptEmpties: 6, exactAttemptMs: 0, preExactMs: 0 },
  // Lv2 中級
  2: { depth: 8, timeMs: 400, exactEmpties: 10, exactTimeMs: 600, blunderWindow: 92, randomRate: 0, openingWindow: 0, openingDiscs: 0, exactAttemptEmpties: 10, exactAttemptMs: 0, preExactMs: 0 },
  // Lv3 上級: deep search + exact solve in the endgame
  // (time-limited: budgets were cut by the factor the search got faster, to keep the strength)
  3: { depth: 20, timeMs: 1100, exactEmpties: 16, exactTimeMs: 3000, blunderWindow: 0, randomRate: 0, openingWindow: 200, openingDiscs: 12, exactAttemptEmpties: 17, exactAttemptMs: 1250, preExactMs: 540 },
  // Lv4 最強: deepest + earliest exact solve. Desktop Bun, 20 positions per
  // size: 18 empties median ~0.3s, max ~2s; 19 empties median ~1.2s; 20
  // empties solved about half the time in 4s, so 19-20 are only attempts
  // that keep the secured heuristic move on timeout. Not measured on phones.
  4: { depth: 24, timeMs: 3000, exactEmpties: 18, exactTimeMs: 4000, blunderWindow: 0, randomRate: 0, openingWindow: 120, openingDiscs: 12, exactAttemptEmpties: 20, exactAttemptMs: 2500, preExactMs: 900, solvedBook: true },
  // Lv5 あなたと同じレベル: search strength matches the calibration
  // measurement (deep heuristic search, exact solve at <=16 empties), and
  // the move is sampled from the user's measured loss distribution
  // (MIRROR_BANDS) instead of always taking the best move. This is NOT a
  // claim of any external rating: it reproduces the disc-loss profile of
  // the user's saved Othello Quest 5-minute games.
  5: { depth: 14, timeMs: 1080, exactEmpties: 16, exactTimeMs: 4000, blunderWindow: 0, randomRate: 0, openingWindow: 360, openingDiscs: 12, exactAttemptEmpties: 16, exactAttemptMs: 0, preExactMs: 0, mirror: true },
};

/**
 * How much wider the spread between candidate moves is under the current
 * evaluation than under the one the level parameters were tuned with, which
 * understated disc differences. blunderWindow is
 * stated on that older scale and converted here when it meets heuristic
 * scores. The windows of levels 1 and 2 were then adjusted until they scored
 * about even against their previous versions. Exact scores
 * are real discs and need no conversion. Measured by engine-tools/score-spread.ts.
 */
const HEURISTIC_SPREAD = 8;
/** The same for level 5 (pickMirror), set so that it scores about even against
 *  its previous version. */
const MIRROR_SPREAD = 7.2;

/** Follow the joseki book only while its best move is within this many units
 *  (3 discs) of the engine's best move. */
const BOOK_TOLERANCE = 300;
/** Softmax temperature (units) of the opening-variety picks. */
const OPENING_TEMPERATURE = 60;

/** Half-width of the root aspiration window around the previous score. */
const ASPIRATION = 200;

interface RootResult {
  move: number;
  score: number;
  nodes: number;
  scored: Array<{ move: number; score: number }>;
  /** Set when the round ran out of time after its first move(s). */
  partial?: boolean;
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
  opts: { fullScores?: boolean; aspiration?: number | null; orderHint?: Map<number, number>; nodeLimit?: number; allowPartial?: boolean } = {},
): RootResult {
  const ctx: SearchContext = {
    nodes: 0,
    deadline,
    nodeLimit: opts.nodeLimit ?? 50_000_000,
    history: [new Int32Array(64), new Int32Array(64)],
    killers: new Int8Array(256).fill(-1),
  };
  ensureNetTables();
  if (exact) return searchRootExact(Plo, Phi, Olo, Ohi, color, empties, opts.fullScores === true, ctx);
  const { a: hashA, b: hashB } = hashPosition(Plo, Phi, Olo, Ohi, color);
  exNextCheck = 0;
  setPatternIndices(Plo, Phi, Olo, Ohi, color, 0);
  genMoves(Plo, Phi, Olo, Ohi);
  const movesLo = gmLo, movesHi = gmHi;
  const ci = color === BLACK ? 0 : 1;
  const oi = 1 - ci;

  const children = makeChildren(
    Plo, Phi, Olo, Ohi, movesLo, movesHi, opts.orderHint,
  );

  // Moves finished by the window being searched, kept for a timed-out round.
  let scored: Array<{ move: number; score: number }> = [];
  let windowLo = -INF;
  const runWindow = (alpha: number, beta: number): { scored: Array<{ move: number; score: number }>; best: number } => {
    scored = [];
    windowLo = alpha;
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
      updatePatternIndices(0, ch.sq, ch.flipsLo, ch.flipsHi, color);
      midEnter(1, 1, NO_EVAL);
      const child = (d: number, lo: number, hi: number): number =>
        -negamaxMid(ch.nextPlo, ch.nextPhi, ch.nextOlo, ch.nextOhi, opponent(color), d, lo, hi,
          1, childHashA, childHashB, empties - 1, ch.childMovesLo, ch.childMovesHi, true, ctx);
      let score: number;
      if (opts.fullScores || i === 0) {
        score = child(depth - 1, opts.fullScores ? -INF : -beta, opts.fullScores ? INF : -a);
      } else {
        score = child(depth - 1, -a - 1, -a);
        if (score > a && score < beta) score = child(depth - 1, -beta, -a);
      }
      scored.push({ move: ch.sq, score });
      if (score > best) best = score;
      if (!opts.fullScores && best > a) a = best;
    }
    return { scored, best };
  };

  let result: { scored: Array<{ move: number; score: number }>; best: number };
  try {
    if (!opts.fullScores && opts.aspiration != null && depth >= 4) {
      const lo = opts.aspiration - ASPIRATION;
      const hi = opts.aspiration + ASPIRATION;
      result = runWindow(lo, hi);
      if (result.best <= lo || result.best >= hi) {
        // Aspiration failed: re-search with a full window (TT makes it cheap).
        result = runWindow(-INF, INF);
      }
    } else {
      result = runWindow(-INF, INF);
    }
  } catch (e) {
    // Out of time mid-round. The previous best move is searched first, so once
    // it has a real score (not a fail-low bound) the best finished move is at
    // least as well founded as the previous round's choice.
    if (!(e instanceof SearchTimeout) || !opts.allowPartial || opts.fullScores) throw e;
    let top: { move: number; score: number } | undefined;
    for (const c of scored) if (!top || c.score > top.score) top = c;
    if (!top || top.score <= windowLo) throw e;
    return { move: top.move, score: top.score, nodes: ctx.nodes, scored: scored.sort((x, y) => y.score - x.score), partial: true };
  }
  scored = result.scored.sort((x, y) => y.score - x.score);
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
  const spread = exact ? 1 : MIRROR_SPREAD;
  const losses = res.scored.map((s) => Math.max(0, bestDiscs - scoreToDiscs(s.score, exact)) / spread);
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
    const window = spec.blunderWindow * (exact ? 1 : HEURISTIC_SPREAD);
    const candidates = res.scored.filter((s) => s.score >= res.score - window);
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
  const weights = candidates.map((s) => Math.exp(-(res.score - s.score) / OPENING_TEMPERATURE));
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


/** Longest stretch of midgame search (ms) before yielding to the UI; grows
 *  within a round so that every round can finish. */
const UI_SLICE_MS = 200;

/** Exact-solve chunk size in nodes (~0.1s on desktop Bun). */
const EXACT_CHUNK_NODES = 500_000;

/**
 * Exact solve in node-budgeted chunks, yielding between chunks so the UI
 * can paint / respond during a multi-second solve. A chunk that hits its
 * node cap is restarted; the transposition table retains completed subtrees,
 * so each chunk continues roughly where the last one stopped. Chunks grow
 * slowly so that progress is guaranteed. Throws SearchTimeout when the
 * overall deadline passes — callers then use their secured heuristic move.
 */
function* searchExactChunked(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  color: Color, empties: number, budgetMs: number,
  fullScores = false,
): Generator<undefined, RootResult> {
  const deadline = performance.now() + budgetMs;
  let nodeLimit = EXACT_CHUNK_NODES;
  let spent = 0;
  for (;;) {
    try {
      const res = searchRoot(Plo, Phi, Olo, Ohi, color, empties, true, deadline, empties, { nodeLimit, fullScores });
      res.nodes += spent;
      return res;
    } catch (e) {
      if (!(e instanceof SearchTimeout)) throw e;
      spent += nodeLimit;
      // Total node cap beside the deadline, so a stalled clock cannot make
      // the chunked exact solve run unbounded. Set well above the measured
      // 5-8M nodes/s so the deadline binds first.
      if (performance.now() >= deadline || spent > Math.max(4_000_000, budgetMs * 20_000)) throw e;
      yield;
      nodeLimit = Math.ceil(nodeLimit * 1.1);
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

  // AI opening book (strongest level only): moves from lines that were played
  // out, solved exactly from 26 empties on and minimaxed back, together with
  // the published weak solution of Othello. Equally good moves are picked at
  // random, which keeps some variety.
  if (spec.solvedBook === true && empties > 26) {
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
      if (!mirrorDeviates && bookScored.length > 0 && bookScored[0]!.score >= best.score - BOOK_TOLERANCE) {
        const bestBookScore = bookScored[0]!.score;
        const candidates = bookScored.filter((s) => s.score >= bestBookScore - spec.openingWindow);
        const weights = candidates.map((s) => Math.exp(-(bestBookScore - s.score) / OPENING_TEMPERATURE));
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

  const { res, depth, exact } = yield* iterativeDeepening(Plo, Phi, Olo, Ohi, color, empties, spec, fallbackBudget);
  return pickWithBlunder(res, spec, depth, exact, empties);
}

/** A finished round of iterative deepening; pass >= 0: to the end of the game. */
export interface SearchRound {
  depth: number;
  pass: number;
  move: number;
  score: number;
}

/**
 * Iterative deepening with predictive stopping. With fullScores a timed-out
 * round is useless, so one is only started if it should finish. Otherwise a
 * round pays off once its first moves are done, and is started more readily.
 * The depth-2 round runs without a deadline, so a result always exists.
 */
function* iterativeDeepening(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  color: Color,
  empties: number,
  spec: LevelSpec,
  budgetMs: number,
): Generator<SearchProgress | undefined, { res: RootResult; depth: number; exact: boolean; endPass: number; rounds: SearchRound[] }> {
  const start = performance.now();
  const deadline = start + budgetMs;
  const fullScores = spec.blunderWindow > 0 || spec.mirror === true;
  let best: RootResult | null = null;
  let depthReached = 0;
  let orderHint: Map<number, number> | undefined;
  let aspiration: number | null = null;
  let lastRoundMs = 0;
  let spentNodes = 0;
  // Close enough to the end, stop deepening and search to the end of the game
  // instead, pruning less in each pass; the last pass prunes nothing.
  const lastMid = !fullScores && ENGINE_TUNING.endSelect > 0 && spec.depth >= 20
    ? Math.max(6, empties - ENGINE_TUNING.endSelect) : 99;
  let exact = false;
  let passReached = 0;
  const rounds: SearchRound[] = [];
  for (let step = 2; step <= (lastMid === 99 ? spec.depth : lastMid + END_T.length + 1); step++) {
    const pass = step - lastMid - 1;
    const depth = pass >= 0 ? empties : step;
    if (pass < 0 && depth > spec.depth) { step = lastMid; continue; }
    endPass = Math.max(0, pass);
    if (depth > 2 && best) {
      const elapsed = performance.now() - start;
      if (elapsed + lastRoundMs * (fullScores ? 1.7 : 1) > budgetMs) break;
    }
    const roundStart = performance.now();
    try {
      let res: RootResult | null = null;
      // Long rounds run in slices with a yield in between, so the page can
      // paint. A slice that runs out restarts the round; the transposition
      // table replays the finished part almost for free.
      for (let slice = UI_SLICE_MS; res === null; slice *= 1.25) {
        const sliceEnd = depth === 2 ? Infinity : Math.min(deadline, performance.now() + slice);
        try {
          res = searchRoot(Plo, Phi, Olo, Ohi, color, depth, false, sliceEnd, empties, {
            fullScores,
            aspiration,
            orderHint,
            allowPartial: best !== null && sliceEnd >= deadline,
            // Node cap as a second bound beside the wall-clock deadline: if
            // the clock ever stalls (throttled/virtualised timers) the search
            // still cannot run away to full depth and freeze the UI.
            nodeLimit: Math.max(300_000, budgetMs * (pass >= 0 ? 20_000 : 2400) - spentNodes),
          });
        } catch (e) {
          // Stop at the real deadline, or when the node cap was what ran out.
          if (!(e instanceof SearchTimeout) || sliceEnd >= deadline || performance.now() < sliceEnd) throw e;
          yield undefined;
        }
      }
      if (res.partial) {
        best = res; // depthReached stays at the last completed round
        break;
      }
      best = res;
      spentNodes += res.nodes;
      depthReached = depth;
      exact = pass === END_T.length;
      passReached = Math.max(0, pass);
      rounds.push({ depth, pass, move: res.move, score: res.score });
      aspiration = res.score;
      orderHint = new Map(res.scored.map((s) => [s.move, s.score * 10]));
      orderHint.set(res.move, INF); // previous best is always searched first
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
  return { res: best, depth: depthReached, exact, endPass: passReached, rounds };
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
  depth: 22, timeMs: 2200, exactEmpties: 18, exactTimeMs: 4000,
  blunderWindow: 0, randomRate: 0, openingWindow: 0, openingDiscs: 0,
  exactAttemptEmpties: 20, exactAttemptMs: 2000, preExactMs: 800,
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
  /** Results of the search rounds behind the value (scores without win bonus);
   *  empty when the value is exact. */
  rounds: SearchRound[];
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
  /**
   * The move that was played. Above exactEmpties, most of the budget then goes
   * into a deeper search of just the best move and this one, so the loss
   * between them is more accurate; other moves keep shallower scores.
   */
  focusMove?: number;
  /**
   * With focusMove, when a game is reviewed from its end to its start: the
   * analysis of the next position with a move, and whether the same side moves
   * there (the opponent had to pass). It gives the value of the played move,
   * so the whole budget goes into the best move.
   */
  next?: { analysis: PositionAnalysis; sameSide: boolean };
}

/** Shares of the budget with a focusMove: all moves, the best move, the played move. */
const FOCUS_WIDE = 0.2, FOCUS_DEEP = 0.45, FOCUS_PLAYED = 0.35;
/** Share of the budget for all moves when the next position's analysis is known. */
const NEXT_WIDE = 0.15;
/** If the played move then leads all others by this many units, it is taken as
 *  the best without a deeper search. */
const NEXT_CLEAR = 300;

/** A score in units of 1/100 disc: searches to the end of the game add a win bonus. */
function withoutBonus(score: number, toEnd: boolean): number {
  return toEnd ? Math.sign(score) * Math.max(0, Math.abs(score) - 50) : score;
}

/** Value a position had in the round comparable to one of this depth and pass. */
function valueInRound(a: PositionAnalysis, depth: number, pass: number): number {
  let found = a.rounds[0];
  if (!found) return a.scoreDiscs * 100;
  for (const r of a.rounds) if (r.pass < 0 ? r.depth <= depth : r.pass <= pass) found = r;
  return found.score;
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
  const onlyMove = popcountPair(gmLo, gmHi) === 1;

  const toAnalysis = (res: RootResult, exact: boolean, depth: number, rounds: SearchRound[] = []): PositionAnalysis => {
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
      rounds: rounds.map((r) => ({ ...r, score: withoutBonus(r.score, r.pass >= 0) })),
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
  const focus = opts.focusMove;
  if (focus !== undefined && opts.next) {
    // Reviewing backwards: the played move is worth what the next position is.
    const after = opts.next.analysis, sign = opts.next.sameSide ? 1 : -1;
    const played = sign * after.scoreDiscs * 100;
    const inherit = (scored: RootResult["scored"], nodes: number): PositionAnalysis =>
      toAnalysis({ move: focus, score: played, nodes, scored }, false, after.depth + 1,
        after.rounds.map((r) => ({ depth: r.depth + 1, pass: -1, move: focus, score: sign * r.score })));
    if (onlyMove) return inherit([{ move: focus, score: played }], 0);
    const wide = yield* iterativeDeepening(Plo, Phi, Olo, Ohi, color, empties, spec, budgetMs * NEXT_WIDE);
    const wideOf = (sq: number) => wide.res.scored.find((c) => c.move === sq)?.score ?? wide.res.score;
    /** Scores of all moves, given those of the best and the played move. */
    const scoresFor = (best: number, bestScore: number, playedScore: number) => {
      const shift = bestScore - wideOf(best);
      return wide.res.scored.map((c) => ({
        move: c.move,
        score: c.move === best ? bestScore : c.move === focus ? playedScore : Math.min(bestScore, c.score + shift),
      })).sort((x, y) => y.score - x.score || Number(y.move === best) - Number(x.move === best));
    };
    if (wide.res.move === focus && wide.res.score - wide.res.scored[1]!.score >= NEXT_CLEAR) {
      return inherit(scoresFor(focus, played, played), wide.res.nodes);
    }
    const deep = yield* iterativeDeepening(Plo, Phi, Olo, Ohi, color, empties, { ...spec, depth: 24, blunderWindow: 0 }, budgetMs * (1 - NEXT_WIDE));
    const last = deep.rounds[deep.rounds.length - 1] ?? { depth: deep.depth, pass: -1, move: deep.res.move, score: deep.res.score };
    let best = last.move, score: number, loss: number;
    if (last.pass >= 0) {
      score = withoutBonus(last.score, true);
      loss = best === focus ? 0 : Math.max(0, score - played);
    } else {
      // Values swing between odd and even depths: average the last two rounds,
      // each compared with the next position's round of one ply less.
      const two = deep.rounds.length > 0 ? deep.rounds.slice(-2) : [last];
      score = two.reduce((sum, r) => sum + r.score, 0) / two.length;
      loss = best === focus ? 0 : two.reduce((sum, r) =>
        sum + (r.move === focus ? 0 : Math.max(0, r.score - sign * valueInRound(after, r.depth - 1, -1))), 0) / two.length;
    }
    if (loss === 0) {
      if (last.pass >= 0) score = Math.max(score, best === focus ? score : played);
      best = focus;
    }
    return toAnalysis({ move: best, score, nodes: wide.res.nodes + deep.res.nodes, scored: scoresFor(best, score, score - loss) },
      false, deep.depth, deep.rounds);
  }
  if (focus === undefined || onlyMove) {
    const { res, depth, rounds } = yield* iterativeDeepening(Plo, Phi, Olo, Ohi, color, empties, spec, Math.min(budgetMs, 900));
    return toAnalysis(res, false, depth, rounds);
  }
  const wide = yield* iterativeDeepening(Plo, Phi, Olo, Ohi, color, empties, spec, budgetMs * FOCUS_WIDE);
  const deep = yield* iterativeDeepening(Plo, Phi, Olo, Ohi, color, empties, { ...spec, depth: 24, blunderWindow: 0 }, budgetMs * FOCUS_DEEP);
  const wideOf = (sq: number) => wide.res.scored.find((c) => c.move === sq)?.score ?? wide.res.score;
  let best = { move: deep.res.move, score: deep.res.score };
  let played = best;
  if (focus !== best.move) {
    // Until the deeper search below succeeds, use the loss seen by the wide one.
    played = { move: focus, score: best.score - Math.max(0, wideOf(best.move) - wideOf(focus)) };
    const after = boardToBits(applyMove(board, focus, color).board, opponent(color));
    genMoves(after.Plo, after.Phi, after.Olo, after.Ohi);
    if ((gmLo | gmHi) !== 0 && !deep.res.partial) {
      endPass = deep.endPass; // as selective as the search that valued the best move
      const deadline = performance.now() + budgetMs * FOCUS_PLAYED;
      for (let slice = UI_SLICE_MS; ; slice *= 1.25) {
        const sliceEnd = Math.min(deadline, performance.now() + slice);
        try {
          const reply = searchRoot(after.Plo, after.Phi, after.Olo, after.Ohi, opponent(color), deep.depth - 1, false, sliceEnd,
            empties - 1, { aspiration: -played.score, nodeLimit: Math.max(300_000, budgetMs * 20_000) });
          played = { move: focus, score: -reply.score };
          break;
        } catch (e) {
          if (!(e instanceof SearchTimeout)) throw e;
          if (sliceEnd >= deadline || performance.now() < sliceEnd) break;
          yield undefined;
          endPass = deep.endPass;
        }
      }
    }
    if (played.score > best.score) best = played;
  }
  // Scores of a search to the end of the game carry the win bonus; drop it.
  const units = (score: number) => withoutBonus(score, deep.depth >= empties);
  const shift = best.score - wideOf(best.move);
  const scored = wide.res.scored.map((c) => ({
    move: c.move,
    score: units(c.move === best.move ? best.score : c.move === focus ? played.score : Math.min(best.score, c.score + shift)),
  })).sort((x, y) => y.score - x.score || Number(y.move === best.move) - Number(x.move === best.move));
  return toAnalysis({ move: best.move, score: units(best.score), nodes: wide.res.nodes + deep.res.nodes, scored }, false, deep.depth, deep.rounds);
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
    rounds: [],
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
