// How much wider are candidate-move losses under this engine than under a
// reference engine? Gives HEURISTIC_SPREAD in client/src/othello.ts.
// Usage: bun engine-tools/score-spread.ts <reference othello.ts> [seconds=40] [seed=1]
// The ratio is of mean losses (best score - candidate score) over the same
// positions; losses are capped so hopeless moves do not dominate.
import { resolve } from "node:path";
import * as engine from "../client/src/othello";
import { mulberry32, playoutPositionAtEmpties } from "./common";

const reference = await import(resolve(process.argv[2]!));
const seconds = Number(process.argv[3] ?? 40);
const rng = mulberry32(Number(process.argv[4] ?? 1));
const DEPTHS = [2, 6]; // Lv1 depth, and roughly Lv2 / level 5
const BANDS = [50, 40, 30, 17];
/** Mean number of legal moves inside a window: what a level actually samples. */
const WINDOWS = [600, 80, 45];
const FACTORS = [1, 2, 3, 4, 5, 6, 7];
const stats = new Map<string, { ref: number; now: number; n: number }>();
const inside = WINDOWS.map(() => ({ ref: 0, now: FACTORS.map(() => 0), n: 0 }));
const until = performance.now() + seconds * 1000;
for (let i = 0; performance.now() < until; i++) {
  const empties = 17 + ((i * 7) % 40);
  const { board, color } = playoutPositionAtEmpties(empties, rng, 0.25);
  if (engine.legalMoves(board, color).length < 2) continue;
  for (const depth of DEPTHS) {
    const a = reference.analyzeFixedDepth(board, color, depth);
    const b = engine.analyzeFixedDepth(board, color, depth);
    const key = `depth ${depth} empties>=${BANDS.find((x) => empties >= x)}`;
    const s = stats.get(key) ?? { ref: 0, now: 0, n: 0 };
    const now = new Map(b.candidates.map((c) => [c.move, b.score - c.score]));
    for (const c of a.candidates) {
      s.ref += Math.min(1000, a.score - c.score);
      s.now += Math.min(5000, now.get(c.move)!);
      s.n++;
    }
    stats.set(key, s);
    WINDOWS.forEach((w, k) => {
      if ((k === 0) !== (depth === 2)) return;
      inside[k]!.n++;
      inside[k]!.ref += a.candidates.filter((c: { score: number }) => a.score - c.score <= w).length;
      FACTORS.forEach((f, j) => { inside[k]!.now[j]! += b.candidates.filter((c) => b.score - c.score <= w * f).length; });
    });
  }
}
for (const [key, s] of [...stats].sort()) {
  console.log(`${key.padEnd(24)} mean loss ${(s.ref / s.n).toFixed(0)} -> ${(s.now / s.n).toFixed(0)}  ratio ${(s.now / s.ref).toFixed(2)}`);
}
WINDOWS.forEach((w, k) => {
  const x = inside[k]!;
  console.log(`window ${w}: ${(x.ref / x.n).toFixed(2)} moves; with factor ${FACTORS.map((f, j) => `${f}: ${(x.now[j]! / x.n).toFixed(2)}`).join("  ")}`);
});
