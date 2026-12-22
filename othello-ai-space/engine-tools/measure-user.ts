// Measure the user's move-loss distribution from saved Othello Quest games,
// to calibrate the "same level as you" AI (level 5). Each position is
// analyzed with the same budgets as the post-game review (analysis.ts
// budgetFor), so the losses here are on the same scale the review shows.
// Usage: bun engine-tools/measure-user.ts <shard> <shards> [gamesJson] [outPrefix]
// gamesJson: array of {id, source, player_color, kifu, memo} (exported from
// the artifact DB by the builder; not committed, it is the user's data).
import {
  BLACK, WHITE, analyzePosition, applyMove, countStones, initialBoard,
  legalMoves, opponent, type Color,
} from "../client/src/othello";
import { nextBookMoves, parseSquare } from "../client/src/joseki";

interface GameRow {
  id: number;
  source: string;
  player_color: "black" | "white";
  kifu: string;
  memo: string | null;
}

const shard = Number(process.argv[2] ?? 0);
const shards = Number(process.argv[3] ?? 1);
const gamesPath = process.argv[4] ?? "/tmp/user-games.json";
const outPrefix = process.argv[5] ?? "/tmp/measure";

const rows = (await Bun.file(gamesPath).json()) as GameRow[];
const quest = rows.filter((r) => r.memo?.includes("オセロクエスト"));
const mine = quest.filter((_, i) => i % shards === shard);
console.log(`shard ${shard}/${shards}: ${mine.length} games`);

const DEEP = process.env.DEEP === "1";
function budgetFor(empties: number): { budgetMs: number; maxDepth: number } {
  if (empties <= 16) return { budgetMs: 5000, maxDepth: 16 };
  // DEEP: re-measure heuristic-phase losses against a deeper search, matching
  // the mirror AI's own search strength so its sampled losses transfer.
  if (DEEP) return { budgetMs: 1500, maxDepth: 14 };
  if (empties <= 24) return { budgetMs: 350, maxDepth: 11 };
  return { budgetMs: 250, maxDepth: 10 };
}

const out: string[] = [];
for (const game of mine) {
  const mode = game.memo!.includes("5分") ? "5min" : "1min";
  const userColor: Color = game.player_color === "black" ? BLACK : WHITE;
  const entries = game.kifu.split(" ").filter(Boolean);
  let board = initialBoard();
  let turn: Color = BLACK;
  const history: number[] = [];
  let moveNo = 0;
  const t0 = performance.now();
  for (const entry of entries) {
    if (entry === "pass") {
      turn = opponent(turn);
      continue;
    }
    const sq = parseSquare(entry);
    if (sq < 0 || !legalMoves(board, turn).includes(sq)) break;
    moveNo++;
    const { empty } = countStones(board);
    if (DEEP && empty <= 16) {
      board = applyMove(board, sq, turn).board;
      history.push(sq);
      turn = opponent(turn);
      continue;
    }
    const { budgetMs, maxDepth } = budgetFor(empty);
    const a0 = performance.now();
    const analysis = analyzePosition(board, turn, { budgetMs, maxDepth, pvExtend: false });
    const played = analysis.candidates.find((c) => c.move === sq);
    const playedDiscs = played ? played.scoreDiscs : analysis.candidates[analysis.candidates.length - 1]!.scoreDiscs;
    const book = nextBookMoves(history);
    out.push(JSON.stringify({
      gameId: game.id,
      mode,
      moveNo,
      empties: empty,
      isUser: turn === userColor,
      move: entry,
      loss: Math.max(0, analysis.scoreDiscs - playedDiscs),
      exact: analysis.exact,
      depth: analysis.depth,
      bestDiscs: analysis.scoreDiscs,
      playedDiscs,
      legal: analysis.candidates.length,
      candidateLosses: analysis.candidates.map((c) => Math.max(0, analysis.scoreDiscs - c.scoreDiscs)),
      inBook: book.length > 0,
      playedBook: book.includes(sq),
      ms: Math.round(performance.now() - a0),
    }));
    board = applyMove(board, sq, turn).board;
    history.push(sq);
    turn = opponent(turn);
  }
  console.log(`game ${game.id} ${mode} ${moveNo} moves ${((performance.now() - t0) / 1000).toFixed(1)}s`);
}
await Bun.write(`${outPrefix}-${shard}.jsonl`, out.join("\n") + "\n");
console.log(`wrote ${out.length} moves`);
