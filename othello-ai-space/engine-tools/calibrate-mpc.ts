// Calibrate Multi-ProbCut sigma: residual std of (deep value - shallow
// value) for shallow = depth-4, on midgame positions from training data.
// Usage: bun engine-tools/calibrate-mpc.ts <depth> <n> <trainFile>
import * as engine from "../client/src/othello";
import { mulberry32 } from "./common";
import type { Color } from "./old/othello";

if (process.env.TUNING_JSON) {
  Object.assign(engine.ENGINE_TUNING, JSON.parse(process.env.TUNING_JSON));
}
const depth = Number(process.argv[2] ?? 10);
const n = Number(process.argv[3] ?? 150);
const file = process.argv[4] ?? "engine-tools/data/train-old-0.jsonl";

const lines = (await Bun.file(file).text()).split("\n").filter(Boolean);
const rng = mulberry32(31337 + depth);
const positions: Array<{ board: Int8Array; color: Color }> = [];
while (positions.length < n) {
  const line = lines[(rng() * lines.length) | 0]!;
  const { b, c } = JSON.parse(line) as { b: string; c: number };
  const discs = [...b].filter((ch) => ch !== "0").length;
  if (discs < 18 || discs > 44) continue;
  const board = new Int8Array(64);
  for (let i = 0; i < 64; i++) board[i] = b.charCodeAt(i) - 48;
  positions.push({ board, color: c as Color });
}

const residuals: number[] = [];
let shallowNodes = 0, deepNodes = 0;
const t0 = performance.now();
for (const pos of positions) {
  engine.clearTranspositionTable();
  const shallow = engine.chooseFixedDepth(pos.board, pos.color, depth - 4, 0);
  const deep = engine.chooseFixedDepth(pos.board, pos.color, depth, 0);
  residuals.push(deep.score - shallow.score);
  shallowNodes += shallow.nodes;
  deepNodes += deep.nodes;
}
const mean = residuals.reduce((a, b) => a + b, 0) / residuals.length;
const sd = Math.sqrt(residuals.reduce((a, b) => a + (b - mean) ** 2, 0) / residuals.length);
const absSorted = residuals.map((r) => Math.abs(r - mean)).sort((a, b) => a - b);
console.log(
  `depth=${depth} shallow=${depth - 4} n=${n} bias=${mean.toFixed(1)} sigma=${sd.toFixed(1)} ` +
  `p90|r|=${absSorted[Math.floor(n * 0.9)]!.toFixed(0)} p99|r|=${absSorted[Math.floor(n * 0.99)]!.toFixed(0)} ` +
  `nodes shallow=${(shallowNodes / n / 1000).toFixed(0)}k deep=${(deepNodes / n / 1000).toFixed(0)}k ` +
  `time=${((performance.now() - t0) / 1000).toFixed(0)}s`,
);
