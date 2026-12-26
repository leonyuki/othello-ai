// Pattern definitions for the Logistello/Edax-style pattern evaluation.
//
// Each pattern class is a set of board locations (instances) sharing one
// weight table. A location's squares are encoded as a ternary index
// (digit per square: 0 empty, 1 black, 2 white; index = sum digit_i * 3^i),
// and the evaluation is the sum of table lookups over all instances, plus
// mobility terms. Weights are learned offline (see engine-tools/) and stored
// Int8-quantized in pattern-weights.ts, split into stages by disc count.
//
// Mirror/transpose symmetry inside a pattern is folded: the canonical index
// is min(index, symmetric index), halving each table. Colour antisymmetry
// (W[complement(i)] = -W[i]) holds by construction: only one slot of each
// complementary pair is stored, and indices can be kept from Black's
// perspective with the sum signed by the side to move.

export interface PatternClass {
  name: string;
  /** Square lists per instance; digit position = list position. */
  instances: number[][];
  /** Symmetry permutation of digit positions (mirror / transpose). */
  symmetry: number[];
  /** 3^(number of squares). */
  size: number;
  /** Number of canonical (symmetry-folded) indices. */
  canonSize: number;
  /** Map raw ternary index -> canonical slot. */
  canon: Int32Array;
  /** Number of stored weights (one per colour-complementary slot pair). */
  storeSize: number;
  /** Map raw ternary index -> +-(stored weight number + 1); 0 = weight 0. */
  stored: Int32Array;
}

function row(r: number): number[] {
  return Array.from({ length: 8 }, (_, c) => r * 8 + c);
}
function col(c: number): number[] {
  return Array.from({ length: 8 }, (_, r) => r * 8 + c);
}
function diag(start: number, step: number, len: number): number[] {
  return Array.from({ length: len }, (_, i) => start + step * i);
}
const mirror8 = [7, 6, 5, 4, 3, 2, 1, 0];
const reverse = (n: number) => Array.from({ length: n }, (_, i) => n - 1 - i);

function makeClass(name: string, instances: number[][], symmetry: number[]): PatternClass {
  const n = instances[0]!.length;
  const size = 3 ** n;
  const canon = new Int32Array(size);
  // Canonical slot assignment: iterate raw indices, fold by symmetry.
  const slotOf = new Int32Array(size).fill(-1);
  let next = 0;
  const digits = new Int8Array(n);
  for (let idx = 0; idx < size; idx++) {
    let rest = idx;
    for (let i = 0; i < n; i++) { digits[i] = rest % 3; rest = (rest / 3) | 0; }
    let sym = 0;
    let pow = 1;
    for (let i = 0; i < n; i++) { sym += digits[symmetry[i]!]! * pow; pow *= 3; }
    const key = Math.min(idx, sym);
    if (slotOf[key] === -1) slotOf[key] = next++;
    canon[idx] = slotOf[key]!;
  }
  // Colour complement: swap digits 1 and 2. Slots are visited in canonical
  // order; the first of each pair gets the next stored weight.
  const slotStored = new Int32Array(next);
  const seen = new Uint8Array(next);
  let storeSize = 0;
  const stored = new Int32Array(size);
  for (let idx = 0; idx < size; idx++) {
    const slot = canon[idx]!;
    if (seen[slot] === 0) {
      let rest = idx, comp = 0, pow = 1;
      for (let i = 0; i < n; i++) {
        const d = rest % 3; rest = (rest / 3) | 0;
        comp += (d === 0 ? 0 : 3 - d) * pow; pow *= 3;
      }
      const other = canon[comp]!;
      seen[slot] = 1; seen[other] = 1;
      if (other !== slot) {
        slotStored[slot] = ++storeSize;
        slotStored[other] = -storeSize;
      }
    }
    stored[idx] = slotStored[slot]!;
  }
  return { name, instances, symmetry, size, canonSize: next, canon, storeSize, stored };
}

export const PATTERN_CLASSES: PatternClass[] = [
  // Edge (8) + the two X squares behind the corners.
  makeClass("edge10", [
    [0, 1, 2, 3, 4, 5, 6, 7, 9, 14],
    [56, 57, 58, 59, 60, 61, 62, 63, 49, 54],
    [0, 8, 16, 24, 32, 40, 48, 56, 9, 49],
    [7, 15, 23, 31, 39, 47, 55, 63, 14, 54],
  ], [7, 6, 5, 4, 3, 2, 1, 0, 9, 8]),
  // Second line from each edge (contains C/X squares).
  makeClass("row2", [row(1), row(6), col(1), col(6)], mirror8),
  // Third line.
  makeClass("row3", [row(2), row(5), col(2), col(5)], mirror8),
  // Central lines.
  makeClass("row4", [row(3), row(4), col(3), col(4)], mirror8),
  makeClass("diag8", [diag(0, 9, 8), diag(7, 7, 8)], reverse(8)),
  makeClass("diag7", [diag(1, 9, 7), diag(8, 9, 7), diag(6, 7, 7), diag(15, 7, 7)], reverse(7)),
  makeClass("diag6", [diag(2, 9, 6), diag(16, 9, 6), diag(5, 7, 6), diag(23, 7, 6)], reverse(6)),
  makeClass("diag5", [diag(3, 9, 5), diag(24, 9, 5), diag(4, 7, 5), diag(31, 7, 5)], reverse(5)),
  // Corner 3x3 blocks, corner at position 0, oriented inward.
  makeClass("corner9", [
    [0, 1, 2, 8, 9, 10, 16, 17, 18],
    [7, 6, 5, 15, 14, 13, 23, 22, 21],
    [56, 57, 58, 48, 49, 50, 40, 41, 42],
    [63, 62, 61, 55, 54, 53, 47, 46, 45],
  ], [0, 3, 6, 1, 4, 7, 2, 5, 8]),
  // Corner 2x5 blocks along each edge, corner at position 0.
  makeClass("corner10", [
    [0, 1, 8], [0, 8, 1], [7, -1, 8], [7, 8, -1],
    [56, 1, -8], [56, -8, 1], [63, -1, -8], [63, -8, -1],
  ].map(([corner, along, inward]) => [0, 1].flatMap((r) =>
    [0, 1, 2, 3, 4].map((i) => corner! + along! * i + inward! * r))),
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
];

/** Every pattern instance evaluated per leaf. */
export const PATTERN_INSTANCES: Array<{ cls: number; squares: number[] }> = [];
PATTERN_CLASSES.forEach((pc, cls) => {
  for (const squares of pc.instances) PATTERN_INSTANCES.push({ cls, squares });
});
export const NUM_INSTANCES = PATTERN_INSTANCES.length;

/** Per square: [instanceIndex, digitPosition] pairs it belongs to. */
export const SQUARE_PATTERNS: Array<Array<readonly [number, number]>> = Array.from(
  { length: 64 }, () => [],
);
PATTERN_INSTANCES.forEach((inst, ii) => {
  inst.squares.forEach((sq, pos) => {
    SQUARE_PATTERNS[sq]!.push([ii, pos] as const);
  });
});

export const POW3 = [1, 3, 9, 27, 81, 243, 729, 2187, 6561, 19683, 59049];

/** Stage split by disc count: stage s covers STAGE_STARTS[s] ..
 *  STAGE_STARTS[s + 1] - 1 discs. engine-tools/train-wthor.cpp takes the same
 *  list on its command line and export-weights.ts checks that they agree. */
export const STAGE_STARTS = [4, 16, 22, 28, 34, 40, 46, 52];
export const NUM_STAGES = STAGE_STARTS.length;
const STAGE_OF = Uint8Array.from({ length: 65 }, (_, discs) =>
  Math.max(0, STAGE_STARTS.filter((start) => start <= discs).length - 1));
export function stageOf(discs: number): number {
  return STAGE_OF[discs]!;
}

/** Ternary indices (Black perspective) for every instance, from an array board. */
export function patternIndicesFromBoard(board: Int8Array, out: Int32Array): void {
  for (let ii = 0; ii < NUM_INSTANCES; ii++) {
    const squares = PATTERN_INSTANCES[ii]!.squares;
    let idx = 0;
    for (let i = squares.length - 1; i >= 0; i--) {
      idx = idx * 3 + board[squares[i]!]!;
    }
    out[ii] = idx;
  }
}
