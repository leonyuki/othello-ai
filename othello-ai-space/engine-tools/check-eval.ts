// Verify that client/src/othello.ts evaluates like the C++ trainer, and that
// the incrementally updated indices in the search match a fresh evaluation.
// Usage: bun engine-tools/check-eval.ts <prefix>.check [maxPositions]
import {
  ENGINE_TUNING, analyzeFixedDepth, applyMove, evaluate, legalMoves, type Color,
} from "../client/src/othello";

const buf = await Bun.file(process.argv[2]!).arrayBuffer();
const limit = Number(process.argv[3] ?? 5000);
const view = new DataView(buf);
Object.assign(ENGINE_TUNING, { patternEval: true, patternBlend: 1, evalScale: 1, mpcSelectivity: 0 });

const total = buf.byteLength / 24;
const step = Math.max(1, Math.floor(total / limit));
let n = 0, maxDiff = 0, searched = 0, searchDiff = 0;
for (let k = 0; k < total; k += step) {
  const bits = (off: number, sq: number) =>
    (view.getUint32(k * 24 + off + (sq >> 3 >> 2) * 4, true) >>> (sq & 31)) & 1;
  const predicted = view.getFloat32(k * 24 + 20, true) * 100;
  for (const color of [1, 2] as Color[]) { // same position with the mover as Black, then White
    const board = new Int8Array(64);
    for (let sq = 0; sq < 64; sq++) {
      if (bits(0, sq)) board[sq] = color; else if (bits(8, sq)) board[sq] = 3 - color;
    }
    maxDiff = Math.max(maxDiff, Math.abs(evaluate(board, color) - predicted));
    n++;
    if (n % 5 !== 0) continue;
    // Depth 1 score = best negated static evaluation of the children (when
    // every child has a reply, so no pass or game end is involved).
    const opp = (3 - color) as Color;
    const children = legalMoves(board, color).map((m) => applyMove(board, m, color).board);
    if (children.length === 0 || children.some((b) => legalMoves(b, opp).length === 0)) continue;
    const want = Math.max(...children.map((b) => -evaluate(b, opp)));
    searchDiff = Math.max(searchDiff, Math.abs(analyzeFixedDepth(board, color, 1).score - want));
    searched++;
  }
}
console.log(`static: ${n} evaluations, max |TS - C++| = ${maxDiff.toFixed(2)} units (1 disc = 100)`);
console.log(`incremental: ${searched} depth-1 searches, max difference = ${searchDiff} units`);
if (maxDiff > 6 || searchDiff > 0) process.exit(1);
