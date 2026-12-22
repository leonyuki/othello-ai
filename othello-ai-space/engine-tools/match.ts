// A/B self-play match: paired openings (same opening, colours swapped),
// equal time budgets. Each side gets its own transposition table.
// Usage: bun engine-tools/match.ts <configA> <configB> <pairs> <timeMs> <seed> [pairOffset]
// config: old | new | new:{tuningJSON}   e.g. new:{"patternEval":false}
import { mulberry32, randomOpening, playGame, eloFromScore, scoreCI, type EngineModule } from "./common";
import type { Color } from "./old/othello";

interface Side {
  name: string;
  engine: EngineModule & {
    ENGINE_TUNING?: Record<string, unknown>;
    selectTranspositionTable?: (id: string) => void;
  };
  tuning: Record<string, unknown> | null;
  ttId: string;
}

async function loadSide(spec: string, ttId: string): Promise<Side> {
  const [kind, json] = spec.split(/:(.+)/).filter(Boolean) as [string, string?];
  const engine = kind === "old"
    ? await import("./old/othello")
    : await import("../client/src/othello");
  return {
    name: spec,
    engine: engine as Side["engine"],
    tuning: json ? JSON.parse(json) : null,
    ttId,
  };
}

const specA = process.argv[2] ?? "new";
const specB = process.argv[3] ?? "old";
const pairs = Number(process.argv[4] ?? 10);
const timeMs = Number(process.argv[5] ?? 200);
const seed = Number(process.argv[6] ?? 1);
const pairOffset = Number(process.argv[7] ?? 0);
const openingPlies = Number(process.env.OPENING_PLIES ?? 8);
const useBook = process.env.USE_BOOK === "1";
const fixedDepth = Number(process.env.FIXED_DEPTH ?? 0);

const A = await loadSide(specA, "matchA");
const B = await loadSide(specB, "matchB");
// Snapshot default tuning so per-side overrides restore cleanly.
const newEngine = await import("../client/src/othello");
const defaultTuning = { ...newEngine.ENGINE_TUNING };

function choose(side: Side, board: Int8Array, color: Color, history: number[]): number {
  if (side.engine.ENGINE_TUNING) {
    Object.assign(side.engine.ENGINE_TUNING, defaultTuning, side.tuning ?? {});
  }
  side.engine.selectTranspositionTable?.(side.ttId);
  if (fixedDepth > 0) {
    const eng = side.engine as Side["engine"] & {
      chooseFixedDepth?: (b: Int8Array, c: Color, d: number, e: number) => { move: number };
    };
    if (eng.chooseFixedDepth) return eng.chooseFixedDepth(board, color, fixedDepth, 16).move;
    return side.engine.chooseMove(board, color, 4, {
      depth: fixedDepth, timeMs: 100000, exactEmpties: 16, exactTimeMs: 60000,
      exactAttemptEmpties: 0, exactAttemptMs: 0, preExactMs: 0,
      blunderWindow: 0, randomRate: 0, openingWindow: 0, openingDiscs: 0,
    }).move;
  }
  const res = side.engine.chooseMove(board, color, 4, {
    depth: 30, timeMs,
    exactEmpties: 16, exactTimeMs: 4000,
    exactAttemptEmpties: 0, exactAttemptMs: 0, preExactMs: 0,
    blunderWindow: 0, randomRate: 0,
    openingWindow: useBook ? 28 : 0, openingDiscs: useBook ? 12 : 0,
  }, useBook ? history : undefined);
  return res.move;
}

const scores: number[] = []; // A's score per game (1 / 0.5 / 0)
let aWins = 0, draws = 0, bWins = 0, discDiffSum = 0;
const t0 = performance.now();
for (let p = 0; p < pairs; p++) {
  const rng = mulberry32(seed + (pairOffset + p) * 100003);
  const opening = randomOpening(openingPlies, rng);
  for (const aIsBlack of [true, false]) {
    const result = playGame(opening, (board, color, history) => {
      const side = (color === 1) === aIsBlack ? A : B;
      return choose(side, board, color, history);
    });
    const aDiff = aIsBlack ? result.black - result.white : result.white - result.black;
    discDiffSum += aDiff;
    const s = aDiff > 0 ? 1 : aDiff < 0 ? 0 : 0.5;
    scores.push(s);
    if (s === 1) aWins++; else if (s === 0) bWins++; else draws++;
  }
  const { mean } = scoreCI(scores);
  console.log(
    `pair ${p + 1}/${pairs} A=${aWins} D=${draws} B=${bWins} scoreRate=${mean.toFixed(3)} ` +
    `elo=${eloFromScore(mean).toFixed(0)} elapsed=${((performance.now() - t0) / 1000).toFixed(0)}s`,
  );
}
const { mean, half } = scoreCI(scores);
console.log(JSON.stringify({
  a: specA, b: specB, pairs, games: scores.length, timeMs, seed, pairOffset,
  aWins, draws, bWins, scoreRate: mean, ci95Half: half,
  elo: eloFromScore(mean),
  eloLo: eloFromScore(Math.max(0.001, mean - half)),
  eloHi: eloFromScore(Math.min(0.999, mean + half)),
  avgDiscDiffA: discDiffSum / scores.length,
  scores,
}));
