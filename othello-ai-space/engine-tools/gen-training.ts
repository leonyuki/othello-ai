// Generate pattern-eval training data by self-play.
// Teacher: the engine under test at fixed depth + exact endgame solve; the
// label is the final disc difference of the game (Logistello-style outcome
// regression). Positions are recorded every ply.
// Usage: bun engine-tools/gen-training.ts <old|new> <shard> <games> <seed> <depth> <out>
import { mulberry32, randomOpening, playGame } from "./common";
import { countStones, legalMoves, type Color } from "./old/othello";

const which = process.argv[2] ?? "old";
const shard = process.argv[3] ?? "0";
const games = Number(process.argv[4] ?? 100);
const seed = Number(process.argv[5] ?? 1);
const depth = Number(process.argv[6] ?? 7);
const out = process.argv[7] ?? `engine-tools/data/train-${which}-${shard}.jsonl`;

const engine = which === "old"
  ? await import("./old/othello")
  : await import("../client/src/othello");
if (process.env.TUNING_JSON && "ENGINE_TUNING" in engine) {
  Object.assign(
    (engine as typeof import("../client/src/othello")).ENGINE_TUNING,
    JSON.parse(process.env.TUNING_JSON),
  );
}
const randomRate = Number(process.env.RANDOM_RATE ?? 0.07);
// old engine has no chooseFixedDepth; emulate with chooseMove depth cap.
const chooseFixed = (board: Int8Array, color: Color): number => {
  if ("chooseFixedDepth" in engine) {
    return (engine as typeof import("../client/src/othello"))
      .chooseFixedDepth(board, color, depth, 16).move;
  }
  return engine.chooseMove(board, color, 4, {
    depth, timeMs: 100000, exactEmpties: 16, exactTimeMs: 60000,
    exactAttemptEmpties: 0, exactAttemptMs: 0, preExactMs: 0,
    blunderWindow: 0, randomRate: 0, openingWindow: 0, openingDiscs: 0,
  }).move;
};

const rng = mulberry32(seed);
let lines: string[] = [];
let totalLines = 0;
await Bun.write(out, "");
const t0 = performance.now();
for (let g = 0; g < games; g++) {
  const opening = randomOpening(6, rng);
  const positions: Array<{ b: string; c: number }> = [];
  const result = playGame(opening, (board, color) => {
    const { empty } = countStones(board);
    if (empty <= 54 && empty >= 6) {
      positions.push({ b: [...board].join(""), c: color });
    }
    const moves = legalMoves(board, color);
    if (rng() < randomRate) return moves[Math.floor(rng() * moves.length)]!;
    return chooseFixed(board, color);
  });
  const diffBlack = result.black - result.white;
  for (const p of positions) {
    lines.push(JSON.stringify({ b: p.b, c: p.c, d: diffBlack }));
  }
  if ((g + 1) % 50 === 0) {
    // Append incrementally so partial data survives interruption.
    const { appendFileSync } = await import("node:fs");
    appendFileSync(out, lines.join("\n") + "\n");
    totalLines += lines.length;
    lines = [];
    console.log(`shard ${shard}: ${g + 1}/${games} games, ${totalLines} pos, ${((performance.now() - t0) / 1000).toFixed(0)}s`);
  }
}
if (lines.length) {
  const { appendFileSync } = await import("node:fs");
  appendFileSync(out, lines.join("\n") + "\n");
  totalLines += lines.length;
}
console.log(`shard ${shard}: wrote ${totalLines} positions to ${out} in ${((performance.now() - t0) / 1000).toFixed(0)}s`);
