// Calibrate Multi-ProbCut in one command: generates its own varied midgame
// positions, searches each one at every depth 0..maxDepth with all selective
// pruning off, and prints tables ready to paste into client/src/othello.ts
// (MPC_SHALLOW / MPC_SIGMA / MPC_EVAL_BIAS / MPC_EVAL_SIGMA).
//
// Usage: bun engine-tools/calibrate-mpc.ts [seconds=60] [procs=2] [maxDepth=9]
// Re-run whenever the evaluation function or its scale changes.
import * as engine from "../client/src/othello";
import { mulberry32, randomOpening } from "./common";
import { applyMove, countStones, initialBoard, legalMoves, opponent, BLACK, type Color } from "./old/othello";

const seconds = Number(process.argv[2] ?? 60);
const procs = Number(process.argv[3] ?? 2);
const maxDepth = Number(process.argv[4] ?? 9);
const shard = process.env.CALIBRATE_SHARD;
/** Lower empties bound of each game-phase band (must match mpcBand()). */
const BANDS = [40, 30, 18];

interface Sample { e: number; v: number[] }

/** One position with exactly `empties` empties: random opening, then shallow
 *  engine moves mixed with random ones, so shapes range from sane to messy. */
function makePosition(empties: number, rng: () => number): { board: Int8Array; color: Color } | null {
  let board = initialBoard();
  let color: Color = BLACK;
  const randomRate = 0.05 + rng() * 0.25;
  const play = (mv: number) => { board = applyMove(board, mv, color).board; color = opponent(color); };
  for (const mv of randomOpening(4 + Math.floor(rng() * 5), rng)) {
    if (legalMoves(board, color).length === 0) color = opponent(color);
    play(mv);
  }
  for (;;) {
    const moves = legalMoves(board, color);
    if (moves.length === 0) {
      color = opponent(color);
      if (legalMoves(board, color).length === 0) return null;
      continue;
    }
    if (countStones(board).empty <= empties) return { board, color };
    play(rng() < randomRate
      ? moves[Math.floor(rng() * moves.length)]!
      : engine.chooseFixedDepth(board, color, 2).move);
  }
}

if (shard !== undefined) {
  Object.assign(engine.ENGINE_TUNING, { mpcSelectivity: 0, lmr: false });
  const rng = mulberry32(0x5eed + Number(shard) * 7919);
  const until = performance.now() + seconds * 1000;
  for (let i = Number(shard); performance.now() < until; i++) {
    const pos = makePosition(18 + ((i * 11) % 35), rng);
    if (!pos) continue;
    engine.clearTranspositionTable();
    const v = [engine.evaluate(pos.board, pos.color)];
    for (let d = 1; d <= maxDepth; d++) v.push(engine.chooseFixedDepth(pos.board, pos.color, d).score);
    console.log(JSON.stringify({ e: countStones(pos.board).empty, v }));
  }
  process.exit(0);
}

const outputs = await Promise.all(Array.from({ length: procs }, async (_, i) => {
  const p = Bun.spawn([process.execPath, import.meta.path, String(seconds), "1", String(maxDepth)], {
    env: { ...process.env, CALIBRATE_SHARD: String(i) }, stdout: "pipe", stderr: "inherit",
  });
  return new Response(p.stdout).text();
}));
const all = outputs.join("\n").split("\n").filter(Boolean).map((l) => JSON.parse(l) as Sample);
// Already-decided positions have huge residuals and are cut by any margin.
const samples = all.filter((s) => Math.abs(s.v[maxDepth]!) <= 1500);
if (process.env.CALIBRATE_DUMP) await Bun.write(process.env.CALIBRATE_DUMP, JSON.stringify(all));

/** Bias = median, sigma = p90 of |residual - bias| / 1.645: the pruning margin
 *  cares about the shoulder of the distribution, not a few extreme outliers. */
function residual(set: Sample[], deep: number, shallow: number): { bias: number; sigma: number } {
  const r = set.map((s) => s.v[deep]! - s.v[shallow]!).sort((a, b) => a - b);
  const bias = r[r.length >> 1]!;
  const abs = r.map((x) => Math.abs(x - bias)).sort((a, b) => a - b);
  return { bias, sigma: abs[Math.floor(abs.length * 0.9)]! / 1.645 };
}

const TABLE_DEPTH = 30; // matches the deepest spec used (match.ts)
/** Same-parity shallow depth, roughly 0.45x deep: see MPC_SHALLOW. */
const shallowFor = (d: number): number => {
  if (d < 3) return 0;
  const s = Math.round(d * 0.45);
  return Math.max(1, (d - s) % 2 === 0 ? s : s - 1);
};
const bandOf = (e: number) => (e >= BANDS[0]! ? 0 : e >= BANDS[1]! ? 1 : 2);

// Smooth model for sigma(deep, shallow, band), fit on every same-parity pair:
// ln sigma = c0 + c1 ln(deep - shallow) + c2 ln(shallow + 1) + band offset.
// Used for depths beyond maxDepth and to damp sampling noise below it.
const rows: Array<{ x: number[]; y: number }> = [];
for (let b = 0; b < 3; b++) {
  const set = samples.filter((s) => bandOf(s.e) === b);
  if (set.length < 20) throw new Error(`band ${b}: only ${set.length} positions, give it more seconds`);
  for (let d = 3; d <= maxDepth; d++) for (let s = d - 2; s >= 1; s -= 2) {
    rows.push({
      x: [1, Math.log(d - s), Math.log(s + 1), b === 1 ? 1 : 0, b === 2 ? 1 : 0],
      y: Math.log(residual(set, d, s).sigma),
    });
  }
}
function leastSquares(data: Array<{ x: number[]; y: number }>): number[] {
  const k = data[0]!.x.length;
  const m = Array.from({ length: k }, (_, i) => Array.from({ length: k + 1 }, (_, j) =>
    data.reduce((a, r) => a + r.x[i]! * (j < k ? r.x[j]! : r.y), 0)));
  for (let i = 0; i < k; i++) {
    let p = i;
    for (let r = i + 1; r < k; r++) if (Math.abs(m[r]![i]!) > Math.abs(m[p]![i]!)) p = r;
    [m[i], m[p]] = [m[p]!, m[i]!];
    for (let r = 0; r < k; r++) if (r !== i) {
      const f = m[r]![i]! / m[i]![i]!;
      for (let j = i; j <= k; j++) m[r]![j]! -= f * m[i]![j]!;
    }
  }
  return m.map((r, i) => r[k]! / r[i]!);
}
const coef = leastSquares(rows);
const model = (d: number, s: number, b: number) =>
  Math.exp(coef[0]! + coef[1]! * Math.log(d - s) + coef[2]! * Math.log(s + 1) + (b === 1 ? coef[3]! : b === 2 ? coef[4]! : 0));

const count = [0, 1, 2].map((b) => samples.filter((s) => bandOf(s.e) === b).length);
console.log(`// ${samples.length} positions (per band ${count}), depths 0..${maxDepth}, ${seconds}s x ${procs} procs`);
console.log("// pooled measured residuals: deep<-shallow bias/sigma");
for (let d = 1; d <= maxDepth; d++) {
  const cells: string[] = [];
  for (let s = d - 1; s >= 0; s--) {
    const r = residual(samples, d, s);
    cells.push(`${s}:${r.bias.toFixed(0)}/${r.sigma.toFixed(0)}`);
  }
  console.log(`//  ${d} <- ${cells.join("  ")}`);
}
console.log(`// model ln s = ${coef.map((c) => c.toFixed(3)).join(", ")}`);

const depths = Array.from({ length: TABLE_DEPTH + 1 }, (_, d) => d);
const sigma = [0, 1, 2].map((b) => depths.map((d) => (d < 3 ? 0 : Math.round(model(d, shallowFor(d), b)))));
const evalSigma: number[] = [], evalBias: number[] = [];
for (const d of depths) {
  if (d === 0) { evalSigma.push(0); evalBias.push(0); continue; }
  if (d <= maxDepth) {
    const r = residual(samples, d, 0);
    evalSigma.push(Math.round(r.sigma)); evalBias.push(Math.round(r.bias));
  } else { // static eval error grows slowly with depth; keep parity-matched bias
    evalSigma.push(Math.round(evalSigma[maxDepth]! * Math.pow(d / maxDepth, coef[1]!)));
    evalBias.push(evalBias[(d - maxDepth) % 2 === 0 ? maxDepth : maxDepth - 1]!);
  }
}
const row = (a: number[]) => `[${a.join(", ")}]`;
console.log(`const MPC_SHALLOW = ${row(depths.map(shallowFor))};`);
console.log(`const MPC_SIGMA = [\n${sigma.map((s) => `  ${row(s)},`).join("\n")}\n];`);
console.log(`const MPC_EVAL_BIAS = ${row(evalBias)};`);
console.log(`const MPC_EVAL_SIGMA = ${row(evalSigma)};`);
