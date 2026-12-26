// Shared helpers for engine benchmarks / self-play / training-data generation.
// Not shipped in the client bundle.
import {
  BLACK, WHITE, applyMove, countStones, initialBoard, legalMoves, opponent,
  type Color,
} from "./old/othello";

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface Position {
  board: Int8Array;
  color: Color; // side to move (has a legal move)
  history: number[];
}

/** Random playout (uniform) until `empties` remain; retry if game ends early. */
export function randomPositionAtEmpties(empties: number, rng: () => number): Position {
  for (;;) {
    let board = initialBoard();
    let color: Color = BLACK;
    const history: number[] = [];
    let ok = true;
    while (countStones(board).empty > empties) {
      const moves = legalMoves(board, color);
      if (moves.length === 0) {
        color = opponent(color);
        if (legalMoves(board, color).length === 0) { ok = false; break; }
        continue;
      }
      const mv = moves[Math.floor(rng() * moves.length)]!;
      board = applyMove(board, mv, color).board;
      history.push(mv);
      color = opponent(color);
    }
    if (!ok) continue;
    if (legalMoves(board, color).length === 0) {
      color = opponent(color);
      if (legalMoves(board, color).length === 0) continue;
    }
    return { board, color, history };
  }
}

/** Semi-random playout: epsilon-greedy by disc count, for more realistic shapes. */
export function playoutPositionAtEmpties(empties: number, rng: () => number, eps = 0.35): Position {
  for (;;) {
    let board = initialBoard();
    let color: Color = BLACK;
    const history: number[] = [];
    let ok = true;
    while (countStones(board).empty > empties) {
      const moves = legalMoves(board, color);
      if (moves.length === 0) {
        color = opponent(color);
        if (legalMoves(board, color).length === 0) { ok = false; break; }
        continue;
      }
      let mv: number;
      if (rng() < eps) {
        mv = moves[Math.floor(rng() * moves.length)]!;
      } else {
        // Prefer moves that flip few discs and avoid corner-adjacent squares:
        // a crude human-like prior producing realistic midgame shapes.
        let bestScore = -Infinity;
        mv = moves[0]!;
        for (const m of moves) {
          const { board: nb, flipped } = applyMove(board, m, color);
          let s = -flipped.length * 2 + rng() * 6;
          if ([0, 7, 56, 63].includes(m)) s += 100;
          if ([9, 14, 49, 54].includes(m)) s -= 30;
          if ([1, 6, 8, 15, 48, 55, 57, 62].includes(m)) s -= 12;
          s -= legalMoves(nb, opponent(color)).length * 1.5;
          if (s > bestScore) { bestScore = s; mv = m; }
        }
      }
      board = applyMove(board, mv, color).board;
      history.push(mv);
      color = opponent(color);
    }
    if (!ok) continue;
    if (legalMoves(board, color).length === 0) {
      color = opponent(color);
      if (legalMoves(board, color).length === 0) continue;
    }
    return { board, color, history };
  }
}

export function boardKey(board: Int8Array, color: Color): string {
  let s = color === BLACK ? "B" : "W";
  for (let i = 0; i < 64; i++) s += board[i];
  return s;
}

/** Brute-force exact disc diff (side-to-move perspective), no pruning tricks
 *  beyond plain alpha-beta on the array board. Ground truth for small empties. */
export function bruteExact(board: Int8Array, color: Color, alpha = -64, beta = 64): number {
  const moves = legalMoves(board, color);
  if (moves.length === 0) {
    if (legalMoves(board, opponent(color)).length === 0) {
      const { black, white } = countStones(board);
      return color === BLACK ? black - white : white - black;
    }
    return -bruteExact(board, opponent(color), -beta, -alpha);
  }
  let best = -65;
  for (const m of moves) {
    const v = -bruteExact(applyMove(board, m, color).board, opponent(color), -beta, -alpha);
    if (v > best) best = v;
    if (best > alpha) alpha = best;
    if (alpha >= beta) break;
  }
  return best;
}

export const COMMON_SPEC = {
  depth: 30,
  blunderWindow: 0,
  randomRate: 0,
  openingWindow: 0,
  openingDiscs: 0,
};

export interface EngineModule {
  chooseMove: (
    board: Int8Array,
    color: Color,
    level: 1 | 2 | 3 | 4,
    specOverride?: Record<string, number>,
    history?: number[],
  ) => { move: number; score: number; exact: boolean; nodes: number; depthReached: number };
}

export interface GameResult {
  black: number;
  white: number;
  /** +1 black wins, 0 draw, -1 white wins */
  outcome: number;
  moves: number[];
}

/** Play one game. `black`/`white` are move-choosing callbacks. */
export function playGame(
  opening: number[],
  choose: (board: Int8Array, color: Color, history: number[]) => number,
  onMove?: (board: Int8Array, color: Color, move: number, history: number[]) => void,
): GameResult {
  let board = initialBoard();
  let color: Color = BLACK;
  const history: number[] = [];
  const apply = (mv: number) => {
    onMove?.(Int8Array.from(board), color, mv, [...history]);
    board = applyMove(board, mv, color).board;
    history.push(mv);
    color = opponent(color);
  };
  for (const mv of opening) {
    if (legalMoves(board, color).length === 0) color = opponent(color);
    apply(mv);
  }
  for (;;) {
    const moves = legalMoves(board, color);
    if (moves.length === 0) {
      color = opponent(color);
      if (legalMoves(board, color).length === 0) break;
      continue;
    }
    const mv = choose(Int8Array.from(board), color, [...history]);
    if (!moves.includes(mv)) throw new Error(`illegal move ${mv}`);
    apply(mv);
  }
  const { black, white } = countStones(board);
  return { black, white, outcome: Math.sign(black - white), moves: history };
}

/** Random opening of `plies` moves (uniform), as a move list. */
export function randomOpening(plies: number, rng: () => number): number[] {
  let board = initialBoard();
  let color: Color = BLACK;
  const opening: number[] = [];
  while (opening.length < plies) {
    const moves = legalMoves(board, color);
    if (moves.length === 0) {
      color = opponent(color);
      if (legalMoves(board, color).length > 0) continue;
      // A random line can wipe one side out: start over instead of looping.
      board = initialBoard(); color = BLACK; opening.length = 0;
      continue;
    }
    const mv = moves[Math.floor(rng() * moves.length)]!;
    board = applyMove(board, mv, color).board;
    opening.push(mv);
    color = opponent(color);
  }
  return opening;
}

export function eloFromScore(scoreRate: number): number {
  const p = Math.min(0.999, Math.max(0.001, scoreRate));
  return -400 * Math.log10(1 / p - 1);
}

/** 95% CI half-width for a score rate (normal approx on game scores). */
export function scoreCI(scores: number[]): { mean: number; half: number } {
  const n = scores.length;
  const mean = scores.reduce((a, b) => a + b, 0) / n;
  const varr = scores.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, n - 1);
  return { mean, half: 1.96 * Math.sqrt(varr / n) };
}
