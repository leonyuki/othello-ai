// Benchmark harness: endgame exact-solve (FFO-style, self-made positions with
// brute-force-verified answers at <=14 empties) + midgame NPS/depth.
// Usage: bun engine-tools/bench.ts [old|new] [quick]
import {
  mulberry32, playoutPositionAtEmpties, randomPositionAtEmpties, bruteExact,
  type EngineModule,
} from "./common";
import { BLACK } from "./old/othello";

const which = process.argv[2] ?? "new";
const quick = process.argv[3] === "quick";
const engine: EngineModule = which === "old"
  ? await import("./old/othello")
  : await import("../client/src/othello");

console.log(`engine=${which}`);

// --- Correctness vs brute force at 12 empties ---
{
  const rng = mulberry32(12345);
  let bad = 0;
  const N = quick ? 6 : 12;
  for (let i = 0; i < N; i++) {
    const pos = randomPositionAtEmpties(12, rng);
    const truth = bruteExact(pos.board, pos.color);
    const res = engine.chooseMove(Int8Array.from(pos.board), pos.color, 4, {
      depth: 30, timeMs: 100, exactEmpties: 12, exactTimeMs: 60000,
      exactAttemptEmpties: 0, exactAttemptMs: 0, preExactMs: 0,
      blunderWindow: 0, randomRate: 0, openingWindow: 0, openingDiscs: 0,
    });
    const got = Math.round((res.score - Math.sign(res.score) * 50) / 100);
    if (!res.exact || got !== truth) {
      bad++;
      console.log(`  MISMATCH truth=${truth} got=${got} exact=${res.exact}`);
    }
  }
  console.log(`correctness@12empties: ${N - bad}/${N}`);
}

// --- Exact solve times by empties (semi-realistic playout positions) ---
for (const empties of [16, 18, 20, 22]) {
  const rng = mulberry32(777 + empties);
  const N = quick ? 4 : empties >= 22 ? 6 : 10;
  let totalMs = 0, totalNodes = 0, maxMs = 0, solved = 0;
  const times: number[] = [];
  for (let i = 0; i < N; i++) {
    const pos = playoutPositionAtEmpties(empties, rng);
    const t0 = performance.now();
    const res = engine.chooseMove(Int8Array.from(pos.board), pos.color, 4, {
      depth: 30, timeMs: 100, exactEmpties: empties, exactTimeMs: 120000,
      exactAttemptEmpties: 0, exactAttemptMs: 0, preExactMs: 0,
      blunderWindow: 0, randomRate: 0, openingWindow: 0, openingDiscs: 0,
    });
    const ms = performance.now() - t0;
    times.push(ms);
    totalMs += ms; totalNodes += res.nodes; maxMs = Math.max(maxMs, ms);
    if (res.exact) solved++;
  }
  times.sort((a, b) => a - b);
  console.log(
    `exact@${empties}: solved ${solved}/${N} median ${times[Math.floor(N / 2)]!.toFixed(0)}ms ` +
    `mean ${(totalMs / N).toFixed(0)}ms max ${maxMs.toFixed(0)}ms nodes ${(totalNodes / N / 1000).toFixed(0)}k ` +
    `nps ${(totalNodes / (totalMs / 1000) / 1e6).toFixed(2)}M`,
  );
}

// --- Midgame fixed-depth NPS + time-budget depth ---
for (const empties of [44, 36, 28]) {
  const rng = mulberry32(4242 + empties);
  const N = quick ? 3 : 6;
  let totalMs = 0, totalNodes = 0, totalDepth = 0;
  for (let i = 0; i < N; i++) {
    const pos = playoutPositionAtEmpties(empties, rng);
    const t0 = performance.now();
    const res = engine.chooseMove(Int8Array.from(pos.board), pos.color, 4, {
      depth: 30, timeMs: 1000, exactEmpties: 0, exactTimeMs: 0,
      exactAttemptEmpties: 0, exactAttemptMs: 0, preExactMs: 0,
      blunderWindow: 0, randomRate: 0, openingWindow: 0, openingDiscs: 0,
    });
    totalMs += performance.now() - t0;
    totalNodes += res.nodes;
    totalDepth += res.depthReached;
  }
  console.log(
    `midgame@${empties}empties 1s budget: depth ${(totalDepth / N).toFixed(1)} ` +
    `nodes ${(totalNodes / N / 1000).toFixed(0)}k nps ${(totalNodes / (totalMs / 1000) / 1e6).toFixed(2)}M`,
  );
}
void BLACK;
