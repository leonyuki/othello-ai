// Generate representative endgame test positions from old-engine self-play
// (depth 6, random 8-ply openings) and cache them as JSON so old/new solver
// benchmarks run on identical positions. Also emits playout positions.
import { mulberry32, playoutPositionAtEmpties, randomOpening, playGame } from "./common";
import * as old from "./old/othello";
import { countStones, legalMoves, type Color } from "./old/othello";

interface SavedPos { board: number[]; color: number; source: string }

function selfplayPositions(empties: number, n: number, seed: number): SavedPos[] {
  const rng = mulberry32(seed);
  const out: SavedPos[] = [];
  while (out.length < n) {
    const opening = randomOpening(8, rng);
    let captured: SavedPos | null = null;
    playGame(opening, (board, color, history) => {
      if (!captured && countStones(board).empty === empties && legalMoves(board, color).length > 1) {
        captured = { board: [...board], color, source: "selfplay" };
      }
      const res = old.chooseMove(board, color, 4, {
        depth: 6, timeMs: 100000, exactEmpties: 0, exactTimeMs: 0,
        exactAttemptEmpties: 0, exactAttemptMs: 0, preExactMs: 0,
        blunderWindow: 0, randomRate: 0.05, openingWindow: 0, openingDiscs: 0,
      }, history);
      return res.move;
    });
    if (captured) out.push(captured);
  }
  return out;
}

for (const empties of [16, 18, 20]) {
  const sp = selfplayPositions(empties, 12, 9000 + empties);
  const rng = mulberry32(777 + empties);
  const pp: SavedPos[] = Array.from({ length: 8 }, () => {
    const p = playoutPositionAtEmpties(empties, rng);
    return { board: [...p.board], color: p.color, source: "playout" };
  });
  await Bun.write(
    `engine-tools/data/positions-${empties}.json`,
    JSON.stringify([...sp, ...pp]),
  );
  console.log(`empties=${empties}: ${sp.length} selfplay + ${pp.length} playout`);
}
void (null as unknown as Color);
