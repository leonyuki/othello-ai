// Measure the level-5 AI's actual move-loss distribution in validation
// games produced by mirror-match.ts, on the same analysis scale used to
// measure the user (deep heuristic search above 16 empties, exact at <=16).
// Usage: bun engine-tools/analyze-mirror-games.ts <matchLog...>
// Each log's final JSON line carries {kifu: [{mirrorBlack, kifu}]}.
import {
  BLACK, WHITE, analyzePosition, applyMove, countStones, initialBoard,
  legalMoves, opponent, type Color,
} from "../client/src/othello";
import { parseSquare } from "../client/src/joseki";

interface Row { empties: number; loss: number; exact: boolean }
const rows: Row[] = [];

for (const path of process.argv.slice(2)) {
  const text = await Bun.file(path).text();
  const jsonLine = text.split("\n").filter((l) => l.startsWith("{")).pop();
  if (!jsonLine) continue;
  const data = JSON.parse(jsonLine) as { kifu: Array<{ mirrorBlack: boolean; kifu: string }> };
  for (const game of data.kifu) {
    const mirrorColor: Color = game.mirrorBlack ? BLACK : WHITE;
    let board = initialBoard();
    let turn: Color = BLACK;
    for (const entry of game.kifu.split(" ").filter(Boolean)) {
      if (entry === "pass") { turn = opponent(turn); continue; }
      const sq = parseSquare(entry);
      if (sq < 0 || !legalMoves(board, turn).includes(sq)) break;
      if (turn === mirrorColor) {
        const { empty } = countStones(board);
        const analysis = analyzePosition(board, turn, {
          budgetMs: empty <= 16 ? 5000 : 1500,
          maxDepth: empty <= 16 ? 16 : 14,
          pvExtend: false,
        });
        const played = analysis.candidates.find((c) => c.move === sq);
        const playedDiscs = played
          ? played.scoreDiscs
          : analysis.candidates[analysis.candidates.length - 1]!.scoreDiscs;
        rows.push({ empties: empty, loss: Math.max(0, analysis.scoreDiscs - playedDiscs), exact: analysis.exact });
      }
      board = applyMove(board, sq, turn).board;
      turn = opponent(turn);
    }
  }
  console.log(`${path}: cumulative ${rows.length} mirror moves`);
}

function stats(label: string, rs: Row[]) {
  if (!rs.length) return;
  const L = rs.map((r) => r.loss);
  const pct = (f: (x: number) => boolean) => `${(100 * L.filter(f).length / L.length).toFixed(1)}%`;
  console.log(
    `${label.padEnd(14)} n=${rs.length} mean=${(L.reduce((a, b) => a + b, 0) / L.length).toFixed(2)} ` +
    `<0.5:${pct((x) => x < 0.5)} >=1.5:${pct((x) => x >= 1.5)} >=3:${pct((x) => x >= 3)} >=6:${pct((x) => x >= 6)}`,
  );
}
stats("empties>24", rows.filter((r) => r.empties > 24));
stats("17-24", rows.filter((r) => r.empties > 16 && r.empties <= 24));
stats("exact 11-16", rows.filter((r) => r.empties > 10 && r.empties <= 16));
stats("exact <=10", rows.filter((r) => r.empties <= 10));
stats("ALL", rows);
