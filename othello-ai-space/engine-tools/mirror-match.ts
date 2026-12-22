// Validation matches for the same-level AI (level 5): paired games from the
// initial position with colours swapped, shipped level specs, joseki-book
// opening play via history. Reports win/loss, disc difference, and per-move
// thinking time. Usage:
//   bun engine-tools/mirror-match.ts <opponentLevel 2|3|4|5> <pairs> <seed>
import {
  BLACK, WHITE, applyMove, chooseMove, countStones, initialBoard,
  legalMoves, opponent, squareName, type AiLevel, type Color,
} from "../client/src/othello";
import { mulberry32 } from "./common";

const opponentLevel = Number(process.argv[2] ?? 2) as AiLevel;
const pairs = Number(process.argv[3] ?? 5);
const seed = Number(process.argv[4] ?? 1);
const selfLevel = Number(process.argv[5] ?? 5) as AiLevel;
// Seed Math.random so picker/opening variety is reproducible per run.
Math.random = mulberry32(seed);

interface GameResult {
  mirrorBlack: boolean;
  black: number;
  white: number;
  kifu: string;
  mirrorMs: number[];
  opponentMs: number[];
}

function playGame(mirrorColor: Color): GameResult {
  let board = initialBoard();
  let turn: Color = BLACK;
  const history: number[] = [];
  const kifu: string[] = [];
  const mirrorMs: number[] = [];
  const opponentMs: number[] = [];
  for (;;) {
    const moves = legalMoves(board, turn);
    if (moves.length === 0) {
      if (legalMoves(board, opponent(turn)).length === 0) break;
      kifu.push("pass");
      turn = opponent(turn);
      continue;
    }
    const level: AiLevel = turn === mirrorColor ? selfLevel : opponentLevel;
    const t0 = performance.now();
    const choice = chooseMove(board, turn, level, undefined, history);
    const ms = performance.now() - t0;
    (turn === mirrorColor ? mirrorMs : opponentMs).push(ms);
    board = applyMove(board, choice.move, turn).board;
    history.push(choice.move);
    kifu.push(squareName(choice.move));
    turn = opponent(turn);
  }
  const counts = countStones(board);
  return {
    mirrorBlack: mirrorColor === BLACK,
    black: counts.black,
    white: counts.white,
    kifu: kifu.join(" "),
    mirrorMs,
    opponentMs,
  };
}

const results: GameResult[] = [];
for (let p = 0; p < pairs; p++) {
  for (const mirrorColor of [BLACK, WHITE] as Color[]) {
    const r = playGame(mirrorColor);
    results.push(r);
    const mirrorDiff = r.mirrorBlack ? r.black - r.white : r.white - r.black;
    console.log(
      `pair ${p + 1}/${pairs} mirror=${r.mirrorBlack ? "black" : "white"} ` +
      `${r.black}-${r.white} mirrorDiff=${mirrorDiff}`,
    );
  }
}
let wins = 0, draws = 0, losses = 0, diffSum = 0;
const allMirrorMs: number[] = [];
const allOpponentMs: number[] = [];
for (const r of results) {
  const diff = r.mirrorBlack ? r.black - r.white : r.white - r.black;
  diffSum += diff;
  if (diff > 0) wins++; else if (diff < 0) losses++; else draws++;
  allMirrorMs.push(...r.mirrorMs);
  allOpponentMs.push(...r.opponentMs);
}
const timing = (a: number[]) => {
  const sorted = [...a].sort((x, y) => x - y);
  return {
    meanMs: Math.round(a.reduce((x, y) => x + y, 0) / a.length),
    p95Ms: Math.round(sorted[Math.floor(sorted.length * 0.95)] ?? 0),
    maxMs: Math.round(sorted[sorted.length - 1] ?? 0),
  };
};
console.log(JSON.stringify({
  opponentLevel, selfLevel, pairs, games: results.length, seed,
  mirrorWins: wins, draws, mirrorLosses: losses,
  scoreRate: (wins + draws / 2) / results.length,
  avgDiscDiffMirror: diffSum / results.length,
  mirrorTiming: timing(allMirrorMs),
  opponentTiming: timing(allOpponentMs),
  kifu: results.map((r) => ({ mirrorBlack: r.mirrorBlack, kifu: r.kifu })),
}));
