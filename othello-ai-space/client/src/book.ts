// AI opening book: precomputed best moves (separate from the named-joseki
// learning book in joseki.ts). Positions are canonicalised under the 8 board
// symmetries; entries store the top moves in canonical orientation.
// Entries come from self-play lines solved exactly at 26 empties (book-data.ts).

import type { Color } from "./othello";
import { BOOK_B64, BOOK_ENTRIES } from "./book-data";

const BLACK = 1;

// Dihedral transforms: PERM[t][sq] = square that sq maps to under transform t.
const PERM: number[][] = [];
for (let t = 0; t < 8; t++) {
  const perm: number[] = [];
  for (let sq = 0; sq < 64; sq++) {
    let r = (sq / 8) | 0;
    let c = sq % 8;
    if (t & 1) [r, c] = [c, r]; // transpose
    if (t & 2) r = 7 - r; // flip rows
    if (t & 4) c = 7 - c; // flip cols
    perm.push(r * 8 + c);
  }
  PERM.push(perm);
}
const INV_PERM: number[][] = PERM.map((perm) => {
  const inv = new Array<number>(64);
  perm.forEach((image, sq) => { inv[image] = sq; });
  return inv;
});

/**
 * Canonical form of a position: the transform whose board encoding
 * (black bits, white bits) is lexicographically smallest, plus a 32-bit
 * FNV-1a hash of the canonical board + side to move.
 */
export function canonicalPosition(
  board: Int8Array,
  color: Color,
): { hash: number; transform: number; canonical: Int8Array } {
  let bestT = 0;
  let bestKey: number[] | null = null;
  let bestBoard: Int8Array | null = null;
  for (let t = 0; t < 8; t++) {
    const perm = PERM[t]!;
    const canon = new Int8Array(64);
    for (let sq = 0; sq < 64; sq++) canon[perm[sq]!] = board[sq]!;
    // Lexicographic key: black lo/hi, white lo/hi as unsigned pairs.
    let blo = 0, bhi = 0, wlo = 0, whi = 0;
    for (let sq = 0; sq < 64; sq++) {
      const v = canon[sq]!;
      if (v === 0) continue;
      if (sq < 32) { if (v === BLACK) blo |= 1 << sq; else wlo |= 1 << sq; }
      else if (v === BLACK) bhi |= 1 << (sq - 32);
      else whi |= 1 << (sq - 32);
    }
    const key = [blo >>> 0, bhi >>> 0, wlo >>> 0, whi >>> 0];
    if (
      bestKey === null ||
      key[0]! < bestKey[0]! ||
      (key[0] === bestKey[0] && (key[1]! < bestKey[1]! ||
        (key[1] === bestKey[1] && (key[2]! < bestKey[2]! ||
          (key[2] === bestKey[2] && key[3]! < bestKey[3]!)))))
    ) {
      bestKey = key;
      bestT = t;
      bestBoard = canon;
    }
  }
  let hash = 0x811c9dc5;
  const canon = bestBoard!;
  for (let sq = 0; sq < 64; sq++) {
    hash ^= canon[sq]! + 1;
    hash = Math.imul(hash, 0x01000193);
  }
  hash ^= color;
  hash = Math.imul(hash, 0x01000193);
  return { hash: hash >>> 0, transform: bestT, canonical: canon };
}

/** Map a square from canonical orientation back to the real board. */
export function unmapSquare(canonicalSq: number, transform: number): number {
  return INV_PERM[transform]![canonicalSq]!;
}

/** Map a square from the real board into canonical orientation. */
export function mapSquare(sq: number, transform: number): number {
  return PERM[transform]![sq]!;
}

export interface BookMove {
  move: number;
  /** Score in engine units (~100 = 1 disc), mover's perspective. */
  score: number;
}

// Entry layout (10 bytes): hash u32 LE, then 3 x (move u8, score i8 in
// quarter-disc units). Move 0xff = no move.
const ENTRY_BYTES = 10;
let bookBytes: Uint8Array | null = null;
let bookHashes: Uint32Array | null = null;

function ensureBook(): boolean {
  if (bookBytes) return true;
  if (!BOOK_B64 || (BOOK_ENTRIES as number) === 0) return false;
  const bin = atob(BOOK_B64);
  bookBytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bookBytes[i] = bin.charCodeAt(i);
  bookHashes = new Uint32Array(BOOK_ENTRIES);
  for (let e = 0; e < BOOK_ENTRIES; e++) {
    const o = e * ENTRY_BYTES;
    bookHashes[e] = (bookBytes[o]! | (bookBytes[o + 1]! << 8) |
      (bookBytes[o + 2]! << 16) | (bookBytes[o + 3]! << 24)) >>> 0;
  }
  return true;
}

/** Book moves for a position (best first), or null when not in the book. */
export function bookMoves(board: Int8Array, color: Color): BookMove[] | null {
  if (!ensureBook()) return null;
  const { hash, transform } = canonicalPosition(board, color);
  // Binary search over sorted hashes.
  let lo = 0, hi = BOOK_ENTRIES - 1, found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const h = bookHashes![mid]!;
    if (h === hash) { found = mid; break; }
    if (h < hash) lo = mid + 1;
    else hi = mid - 1;
  }
  if (found < 0) return null;
  const out: BookMove[] = [];
  const o = found * ENTRY_BYTES;
  for (let i = 0; i < 3; i++) {
    const mv = bookBytes![o + 4 + i * 2]!;
    if (mv === 0xff) break;
    const scoreQ = (bookBytes![o + 5 + i * 2]! << 24) >> 24;
    out.push({ move: unmapSquare(mv, transform), score: scoreQ * 25 });
  }
  return out.length ? out : null;
}
