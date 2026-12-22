// Exact-solver benchmark on cached positions.
// Usage: bun engine-tools/bench-exact.ts <old|new> <empties> [source] [tuningJSON] [capSec]
import type { EngineModule } from "./common";
import type { Color } from "./old/othello";

const which = process.argv[2] ?? "new";
const empties = Number(process.argv[3] ?? 18);
const source = process.argv[4] ?? "all";
const tuning = process.argv[5] ? JSON.parse(process.argv[5]) : null;
const capSec = Number(process.argv[6] ?? 60);

const engine: EngineModule & { ENGINE_TUNING?: Record<string, unknown> } =
  which === "old" ? await import("./old/othello") : await import("../client/src/othello");
if (tuning && engine.ENGINE_TUNING) Object.assign(engine.ENGINE_TUNING, tuning);

const positions: Array<{ board: number[]; color: number; source: string }> =
  await Bun.file(`engine-tools/data/positions-${empties}.json`).json();
const sel = positions.filter((p) => source === "all" || p.source === source);

let totalMs = 0, totalNodes = 0, solved = 0;
const times: number[] = [];
for (const p of sel) {
  const t0 = performance.now();
  const res = engine.chooseMove(Int8Array.from(p.board), p.color as Color, 4, {
    depth: 30, timeMs: 100, exactEmpties: empties, exactTimeMs: capSec * 1000,
    exactAttemptEmpties: 0, exactAttemptMs: 0, preExactMs: 0,
    blunderWindow: 0, randomRate: 0, openingWindow: 0, openingDiscs: 0,
  });
  const ms = performance.now() - t0;
  times.push(ms);
  totalMs += ms; totalNodes += res.nodes;
  if (res.exact) solved++;
  console.log(`  ${p.source} ${ms.toFixed(0)}ms nodes=${(res.nodes / 1000).toFixed(0)}k exact=${res.exact} score=${res.score}`);
}
times.sort((a, b) => a - b);
console.log(
  `${which} exact@${empties} src=${source} tuning=${JSON.stringify(tuning)}: solved ${solved}/${sel.length} ` +
  `median ${times[Math.floor(times.length / 2)]!.toFixed(0)}ms mean ${(totalMs / sel.length).toFixed(0)}ms ` +
  `max ${times[times.length - 1]!.toFixed(0)}ms nodes ${(totalNodes / sel.length / 1000).toFixed(0)}k ` +
  `nps ${(totalNodes / (totalMs / 1000) / 1e6).toFixed(2)}M`,
);
