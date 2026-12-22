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
//  - transposition table (Zobrist, two 32-bit hashes, persisted across moves).
//    Heuristic and exact entries share the table but are tagged: the exact
//    solver never reads a heuristic score (only its best move, for ordering),
//    while heuristic search may reuse an exact score (same ~100/disc scale,
//    and strictly more accurate). See ttExact.
//  - move ordering: TT move, corners, opponent-mobility (child move lists are
//    reused so ordering costs no extra move generation), killers, history
//  - late move reductions (heuristic search only, never in the exact solver;
//    a reduced search that beats alpha is always re-searched at full depth)
//  - iterative deepening with predictive time management; a timed-out round
//    is discarded and the previous round's move stands
//  - exact endgame solver (disc-difference maximisation) with the same TT;
//    near the frontier a heuristic move is secured first, then exact solving
//    is attempted with the remaining budget and abandoned on timeout
// Evaluation adds, over plain mobility/position: stable discs, potential
// mobility, frontier discs, conditional corner-adjacency (C/X) danger,
// wing-shape penalty on edges, empty-region parity, phase-weighted disc count.

import { nextBookMoves } from "./joseki";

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

/** Static evaluation from P's (side to move) perspective. */
function evaluateBits(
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
  return evaluateBits(Plo, Phi, Olo, Ohi, empties, myMob, oppMob);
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

const TT_SIZE = 1 << 20;
const TT_MASK = TT_SIZE - 1;
const ttKey = new Uint32Array(TT_SIZE); // hashB verification
const ttDepth = new Int8Array(TT_SIZE).fill(-1);
const ttFlag = new Uint8Array(TT_SIZE); // 0 exact, 1 lower bound, 2 upper bound
const ttExact = new Uint8Array(TT_SIZE); // 1 if from the exact solver
const ttScore = new Int32Array(TT_SIZE);
const ttMove = new Int8Array(TT_SIZE).fill(-1);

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
  ctx: SearchContext, orderHint?: Map<number, number>,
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
  if ((ctx.nodes & 2047) === 0 && (Date.now() > ctx.deadline || ctx.nodes > ctx.nodeLimit)) {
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
    if (!exact && depth <= 0) return evaluateBits(Plo, Phi, Olo, Ohi, empties, 0, popcountPair(oppLo, oppHi));
    return -negamax(
      Olo, Ohi, Plo, Phi, opponent(color), depth - 1, -beta, -alpha, exact,
      ply + 1, hashA ^ ZOB_SIDE_A, hashB ^ ZOB_SIDE_B, empties, oppLo, oppHi, true, ctx,
    );
  }
  if (!exact && depth <= 0) {
    genMoves(Olo, Ohi, Plo, Phi);
    return evaluateBits(Plo, Phi, Olo, Ohi, empties, popcountPair(movesLo, movesHi), popcountPair(gmLo, gmHi));
  }

  // Transposition table probe. The exact solver only trusts exact entries;
  // heuristic search may also reuse exact scores (same scale, more accurate).
  const ttIndex = hashA & TT_MASK;
  let ttBestMove = -1;
  if (ttDepth[ttIndex]! >= 0 && ttKey[ttIndex] === hashB) {
    ttBestMove = ttMove[ttIndex]!;
    if (ttDepth[ttIndex]! >= depth && (!exact || ttExact[ttIndex] === 1)) {
      const s = ttScore[ttIndex]!;
      const flag = ttFlag[ttIndex]!;
      if (flag === 0) return s;
      if (flag === 1 && s >= beta) return s;
      if (flag === 2 && s <= alpha) return s;
    }
  }

  const children = makeChildren(Plo, Phi, Olo, Ohi, movesLo, movesHi, ttBestMove, exact, depth, ply, ctx);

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

  // Store in TT (depth-preferred replacement). Never let a heuristic entry
  // evict an exact entry for the same position.
  const sameKey = ttKey[ttIndex] === hashB;
  if (!sameKey || exact || ttExact[ttIndex] === 0 || depth >= ttDepth[ttIndex]!) {
    if (depth >= ttDepth[ttIndex]! - 2 || !sameKey) {
      ttKey[ttIndex] = hashB;
      ttDepth[ttIndex] = depth;
      ttFlag[ttIndex] = best <= alphaOrig ? 2 : best >= beta ? 1 : 0;
      ttExact[ttIndex] = exact ? 1 : 0;
      ttScore[ttIndex] = best;
      ttMove[ttIndex] = bestSq;
    }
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
}

/**
 * Reconstruct the principal variation after a root search by following
 * transposition-table best moves. Every step is legality-checked; the line
 * stops where the table has no usable entry. -1 marks a pass.
 */
function pvFromBits(
  Plo: number, Phi: number, Olo: number, Ohi: number,
  color: Color, firstMove: number, maxLen = 9, extend = false,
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
      const idx = a & TT_MASK;
      move = ttDepth[idx]! >= 0 && ttKey[idx] === b ? ttMove[idx]! : -1;
      if (move < 0 || ((movesLo & BIT_LO[move]!) | (movesHi & BIT_HI[move]!)) === 0) {
        // TT entry was overwritten during the deep search: extend the line
        // with a quick shallow search so the displayed PV stays useful.
        if (!extend || pv.length >= 5) break;
        const empties = 64 - popcountPair(pLo, pHi) - popcountPair(oLo, oHi);
        try {
          const res = searchRoot(
            pLo, pHi, oLo, oHi, side,
            empties <= 16 ? empties : 5,
            empties <= 16,
            Date.now() + 80,
            empties,
            {},
          );
          move = res.move;
        } catch {
          break;
        }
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

export const LEVELS: Record<1 | 2 | 3 | 4, LevelSpec> = {
  // Lv1 初級: shallow + mistakes
  1: { depth: 2, timeMs: 150, exactEmpties: 6, exactTimeMs: 250, blunderWindow: 600, randomRate: 0.2, openingWindow: 0, openingDiscs: 0, exactAttemptEmpties: 6, exactAttemptMs: 0, preExactMs: 0 },
  // Lv2 中級
  2: { depth: 8, timeMs: 400, exactEmpties: 10, exactTimeMs: 600, blunderWindow: 80, randomRate: 0, openingWindow: 0, openingDiscs: 0, exactAttemptEmpties: 10, exactAttemptMs: 0, preExactMs: 0 },
  // Lv3 上級: deep search + exact solve in the endgame
  3: { depth: 20, timeMs: 1500, exactEmpties: 15, exactTimeMs: 2500, blunderWindow: 0, randomRate: 0, openingWindow: 45, openingDiscs: 12, exactAttemptEmpties: 16, exactAttemptMs: 1500, preExactMs: 700 },
  // Lv4 最強: deepest + earliest exact solve
  4: { depth: 24, timeMs: 3000, exactEmpties: 16, exactTimeMs: 4000, blunderWindow: 0, randomRate: 0, openingWindow: 28, openingDiscs: 12, exactAttemptEmpties: 17, exactAttemptMs: 2200, preExactMs: 1100 },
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
  };
  const { a: hashA, b: hashB } = hashPosition(Plo, Phi, Olo, Ohi, color);
  genMoves(Plo, Phi, Olo, Ohi);
  const movesLo = gmLo, movesHi = gmHi;
  const ci = color === BLACK ? 0 : 1;
  const oi = 1 - ci;

  const children = makeChildren(
    Plo, Phi, Olo, Ohi, movesLo, movesHi, -1, exact, depth, 0, ctx,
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
  if (!opts.fullScores && opts.aspiration != null && depth >= 4 && !exact) {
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

function pickWithBlunder(res: RootResult, spec: LevelSpec, depthReached: number, exact: boolean): AiChoice {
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
  const deadline = Date.now() + budgetMs;
  let nodeLimit = 150_000;
  for (;;) {
    try {
      return searchRoot(Plo, Phi, Olo, Ohi, color, empties, true, deadline, empties, { nodeLimit, fullScores });
    } catch (e) {
      if (!(e instanceof SearchTimeout)) throw e;
      if (Date.now() >= deadline) throw e;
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

  // Exact endgame solve; on timeout fall through to heuristic search with a
  // reduced budget so total thinking time stays bounded. A failed exact
  // solve is never retried via the attempt path below.
  let fallbackBudget = spec.timeMs;
  let exactFailed = false;
  if (empties <= spec.exactEmpties) {
    try {
      const res = yield* searchExactChunked(Plo, Phi, Olo, Ohi, color, empties, spec.exactTimeMs);
      return pickWithBlunder(res, spec, empties, true);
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
    const deadline = Date.now() + spec.timeMs;
    let best: RootResult | null = null;
    let depthReached = 0;
    for (let depth = 4; depth <= 10; depth++) {
      try {
        best = searchRoot(Plo, Phi, Olo, Ohi, color, depth, false, depth === 4 ? Infinity : deadline, empties, { fullScores: true, nodeLimit: 50_000_000 });
        depthReached = depth;
      } catch (e) {
        if (e instanceof SearchTimeout) break;
        throw e;
      }
      if (Date.now() > deadline) break;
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
      if (bookScored.length > 0 && bookScored[0]!.score >= best.score - 120) {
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
      return pickOpening(best, spec.openingWindow, depthReached);
    }
  }

  // Near the exact-solve frontier: secure a strong heuristic move first, then
  // spend the remaining budget trying to solve exactly. On timeout the
  // heuristic move stands, so thinking time stays bounded either way.
  if (!exactFailed && empties <= spec.exactAttemptEmpties && spec.exactAttemptMs > 0) {
    const heuristic = yield* iterativeDeepening(Plo, Phi, Olo, Ohi, color, empties, spec, spec.preExactMs);
    yield;
    try {
      const res = yield* searchExactChunked(Plo, Phi, Olo, Ohi, color, empties, spec.exactAttemptMs);
      return pickWithBlunder(res, spec, empties, true);
    } catch (e) {
      if (!(e instanceof SearchTimeout)) throw e;
      return pickWithBlunder(heuristic.res, spec, heuristic.depth, false);
    }
  }

  const { res, depth } = yield* iterativeDeepening(Plo, Phi, Olo, Ohi, color, empties, spec, fallbackBudget);
  return pickWithBlunder(res, spec, depth, false);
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
  const start = Date.now();
  const deadline = start + budgetMs;
  const fullScores = spec.blunderWindow > 0;
  let best: RootResult | null = null;
  let depthReached = 0;
  let orderHint: Map<number, number> | undefined;
  let aspiration: number | null = null;
  let lastRoundMs = 0;
  for (let depth = 2; depth <= spec.depth; depth++) {
    if (depth > 2 && best) {
      const elapsed = Date.now() - start;
      if (elapsed + lastRoundMs * 1.7 > budgetMs) break;
    }
    const roundStart = Date.now();
    try {
      const res = searchRoot(Plo, Phi, Olo, Ohi, color, depth, false, depth === 2 ? Infinity : deadline, empties, {
        fullScores,
        aspiration,
        orderHint,
        nodeLimit: 50_000_000,
      });
      best = res;
      depthReached = depth;
      aspiration = res.score;
      orderHint = new Map(res.scored.map((s) => [s.move, s.score * 10]));
    } catch (e) {
      if (e instanceof SearchTimeout) break;
      throw e;
    }
    lastRoundMs = Date.now() - roundStart;
    if (Date.now() > deadline) break;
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
  level: 1 | 2 | 3 | 4,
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
  level: 1 | 2 | 3 | 4,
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
  depth: 22, timeMs: 2200, exactEmpties: 16, exactTimeMs: 4000,
  blunderWindow: 0, randomRate: 0, openingWindow: 0, openingDiscs: 0,
  exactAttemptEmpties: 17, exactAttemptMs: 2000, preExactMs: 900,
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

  const toAnalysis = (res: RootResult, exact: boolean, depth: number): PositionAnalysis => ({
    bestMove: res.move,
    score: res.score,
    scoreDiscs: scoreToDiscs(res.score, exact),
    exact,
    depth,
    nodes: res.nodes,
    candidates: res.scored.map((s) => ({ move: s.move, score: s.score, scoreDiscs: scoreToDiscs(s.score, exact) })),
    pv: pvFromBits(Plo, Phi, Olo, Ohi, color, res.move, 9, opts.pvExtend !== false),
  });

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
