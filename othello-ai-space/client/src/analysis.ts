// Shared move-analysis types and whole-game analysis for the thinking
// display and the post-game review (感想戦). Disc values are estimates in
// the opening/middlegame and exact once the endgame is solved (<=16 empties).

import {
BLACK,
WHITE,
analyzePositionAsync,
applyMove,
countStones,
initialBoard,
legalMoves,
opponent,
squareName,
type PositionAnalysis,
type Color,
} from "./othello";
import { parseSquare } from "./joseki";

// v3: candidates now store EVERY legal move (for the review board's
// per-square gain/loss display), not just the top 5.
// v4: pattern-blend evaluation + Multi-ProbCut search. Saved v3 analyses are
// not reused; they are recomputed once with the new engine and saved as v4.
// v5: evaluation retrained on tournament games, whose midgame values are in
// real discs (v4 understated them several times over), so v4 is recomputed.
// v6: the best and the played move are searched deeper than the rest, to the
// end of the game from about 24 empties; losses of v5 were less accurate.
// v7: the game is analyzed from its last move to its first, so the played move
// gets the value of the position it led to; more accurate at the same cost.
export const ANALYSIS_VERSION = 7;

export type MoveClass = "最善" | "好手" | "疑問手" | "悪手" | "大悪手";

/**
 * Classification by estimated discs lost vs the best move:
 * <0.5 最善 / <1.5 好手 / <3 疑問手 / <6 悪手 / 6+ 大悪手.
 */
export function classifyLoss(lossDiscs: number): MoveClass {
  if (lossDiscs < 0.5) return "最善";
  if (lossDiscs < 1.5) return "好手";
  if (lossDiscs < 3) return "疑問手";
  if (lossDiscs < 6) return "悪手";
  return "大悪手";
}

export const CLASS_THRESHOLDS_TEXT =
  "分類の目安（最善手との差・石損）: 0.5石未満=最善 / 1.5未満=好手 / 3未満=疑問手 / 6未満=悪手 / 6以上=大悪手";

export interface MoveAnalysis {
  /** 1-based kifu entry number (passes included). */
  ply: number;
  move: string; // coordinate or "pass"
  color: "black" | "white";
  bestMove: string | null;
  /** Estimated discs lost vs best (0 for pass / best move). */
  lossDiscs: number;
  /** Value of the played move, mover's perspective, in discs. */
  playedDiscs: number;
  bestDiscs: number;
  exact: boolean;
  depth: number;
  candidates: Array<{ move: string; scoreDiscs: number }>;
  pv: string[];
  /** Position value before this move, user's perspective, in discs. */
  evalBeforeUserDiscs: number;
  /** Position value after this move, user's perspective, in discs. */
  evalAfterUserDiscs: number;
  classification: MoveClass;
}

export interface ReplayState {
  boards: number[][];
  /** Side to move at each ply (before entry ply+1 is played). */
  turns: Color[];
  lastMoves: Array<number | null>;
  /** Squares played (passes excluded), in order. */
  playedSquares: number[];
}

/** Replay kifu entries ("f5", "pass", ...) into per-ply positions. Ply 0 = start. */
export function replayKifu(kifu: string[]): ReplayState {
  let board = initialBoard();
  let turn: Color = BLACK;
  const boards: number[][] = [Array.from(board)];
  const turns: Color[] = [turn];
  const lastMoves: Array<number | null> = [null];
  const playedSquares: number[] = [];
  for (const entry of kifu) {
    if (entry === "pass") {
      turn = opponent(turn);
    } else {
      const sq = parseSquare(entry);
      if (sq < 0 || !legalMoves(board, turn).includes(sq)) break;
      board = applyMove(board, sq, turn).board;
      playedSquares.push(sq);
      lastMoves.push(sq);
      turn = opponent(turn);
      boards.push(Array.from(board));
      turns.push(turn);
      continue;
    }
    lastMoves.push(lastMoves[lastMoves.length - 1] ?? null);
    boards.push(Array.from(board));
    turns.push(turn);
  }
  return { boards, turns, lastMoves, playedSquares };
}

/** Budget per move. `last`: no later position has been analyzed yet, so the
 *  played move needs a search of its own. */
function budgetFor(empties: number, last: boolean): { budgetMs: number; maxDepth: number } {
  if (empties <= 16) return { budgetMs: 5000, maxDepth: 16 };
  if (empties <= 24) return { budgetMs: last ? 900 : 480, maxDepth: 11 };
  if (empties <= 34) return { budgetMs: last ? 400 : 460, maxDepth: 10 };
  if (empties <= 50) return { budgetMs: last ? 240 : 300, maxDepth: 10 };
  return { budgetMs: last ? 240 : 120, maxDepth: 10 };
}

/**
 * Analyze every move of a game, from the last to the first, reporting progress
 * after each move. The value of the played move is the value of the position
 * after it, which has just been analyzed, and the transposition table still
 * holds that search; so the time goes into the alternatives. `partial` is
 * indexed by ply - 1 and has holes at the moves not analyzed yet.
 */
export async function analyzeGame(
  kifu: string[],
  playerColor: Color,
  onProgress?: (done: number, total: number, partial: MoveAnalysis[]) => void,
  isCancelled?: () => boolean,
): Promise<MoveAnalysis[]> {
  const replay = replayKifu(kifu);
  const total = Math.min(kifu.length, replay.boards.length - 1);
  const results: MoveAnalysis[] = new Array<MoveAnalysis>(total);
  let next: { analysis: PositionAnalysis; color: Color; evalUser: number } | undefined;
  for (let i = total - 1; i >= 0; i--) {
    if (isCancelled?.()) return [];
    const entry = kifu[i]!;
    const turn = replay.turns[i]!;
    const board = Int8Array.from(replay.boards[i]!);
    const userSign = turn === playerColor ? 1 : -1;
    const { empty } = countStones(board);
    if (entry === "pass") {
      const evalUser = next ? next.evalUser : 0; // corrected below if no move follows
      results[i] = {
        ply: i + 1, move: "pass", color: turn === BLACK ? "black" : "white",
        bestMove: null, lossDiscs: 0, playedDiscs: 0, bestDiscs: 0,
        exact: empty <= 16, depth: 0, candidates: [], pv: [],
        evalBeforeUserDiscs: evalUser, evalAfterUserDiscs: evalUser,
        classification: "最善",
      };
    } else {
      const { budgetMs, maxDepth } = budgetFor(empty, next === undefined);
      const playedSq = parseSquare(entry);
      const analysis = await analyzePositionAsync(board, turn, {
        budgetMs, maxDepth, isCancelled, pvExtend: false, focusMove: playedSq,
        next: next && { analysis: next.analysis, sameSide: next.color === turn },
      });
      if (isCancelled?.()) return [];
      const played = analysis.candidates.find((c) => c.move === playedSq);
      // Candidates always cover every legal move; if the played move were
      // somehow unscored, assume the worst candidate rather than 0 loss.
      const playedDiscs = played
        ? played.scoreDiscs
        : analysis.candidates[analysis.candidates.length - 1]!.scoreDiscs;
      const loss = Math.max(0, analysis.scoreDiscs - playedDiscs);
      results[i] = {
        ply: i + 1,
        move: entry,
        color: turn === BLACK ? "black" : "white",
        bestMove: squareName(analysis.bestMove),
        lossDiscs: loss,
        playedDiscs,
        bestDiscs: analysis.scoreDiscs,
        exact: analysis.exact,
        depth: analysis.depth,
        candidates: analysis.candidates.map((c) => ({
          move: squareName(c.move),
          scoreDiscs: c.scoreDiscs,
        })),
        pv: analysis.pv.map((sq) => (sq < 0 ? "pass" : squareName(sq))),
        evalBeforeUserDiscs: userSign * analysis.scoreDiscs,
        evalAfterUserDiscs: next ? next.evalUser : userSign * playedDiscs,
        classification: classifyLoss(loss),
      };
      next = { analysis, color: turn, evalUser: userSign * analysis.scoreDiscs };
    }
    onProgress?.(total - i, total, results.slice());
  }
  // evalAfter from the next analyzed position when available (more accurate
  // than the played-move value from the previous search), else final count.
  const finalBoard = Int8Array.from(replay.boards[replay.boards.length - 1]!);
  const counts = countStones(finalBoard);
  const finalUser = playerColor === BLACK ? counts.black - counts.white : counts.white - counts.black;
  // Only a genuinely finished game ends at the disc count; a resigned game
  // keeps the position evaluation after the last move.
  const gameOver =
    legalMoves(finalBoard, BLACK).length === 0 && legalMoves(finalBoard, WHITE).length === 0;
  for (let i = 0; i < results.length; i++) {
    const next = results.slice(i + 1).find((r) => r.move !== "pass");
    if (results[i]!.move === "pass") {
      // A forced pass does not change the position value.
      const v = next ? next.evalBeforeUserDiscs : gameOver ? finalUser : i > 0 ? results[i - 1]!.evalAfterUserDiscs : 0;
      results[i]!.evalBeforeUserDiscs = v;
      results[i]!.evalAfterUserDiscs = v;
    } else if (next) {
      results[i]!.evalAfterUserDiscs = next.evalBeforeUserDiscs;
    } else if (gameOver) {
      results[i]!.evalAfterUserDiscs = finalUser;
    }
  }
  return results;
}

export interface ReviewSummary {
  userMoves: number;
  totalLoss: number;
  avgLoss: number;
  bestRate: number; // 0..1, loss < 0.5
  classCounts: Record<MoveClass, number>;
  phaseLoss: { opening: number; middlegame: number; endgame: number };
  worst: MoveAnalysis[];
  /** Move where the user's advantage flipped to disadvantage with the biggest drop. */
  turningPoint: MoveAnalysis | null;
}

/** Summary over the user's moves only. Phases: 序盤 1-20手 / 中盤 21-40手 / 終盤 41手以降. */
export function summarizeReview(analyses: MoveAnalysis[], playerColor: Color): ReviewSummary {
  const userColor = playerColor === BLACK ? "black" : "white";
  const playedIndex = new Map<number, number>();
  let playedCount = 0;
  for (const a of analyses) {
    if (a.move !== "pass") playedIndex.set(a.ply, ++playedCount);
  }
  const mine = analyses.filter((a) => a.color === userColor && a.move !== "pass");
  const classCounts: Record<MoveClass, number> = { 最善: 0, 好手: 0, 疑問手: 0, 悪手: 0, 大悪手: 0 };
  const phaseLoss = { opening: 0, middlegame: 0, endgame: 0 };
  let totalLoss = 0;
  for (const a of mine) {
    classCounts[a.classification]++;
    totalLoss += a.lossDiscs;
    const moveNo = playedIndex.get(a.ply) ?? a.ply;
    if (moveNo <= 20) phaseLoss.opening += a.lossDiscs;
    else if (moveNo <= 40) phaseLoss.middlegame += a.lossDiscs;
    else phaseLoss.endgame += a.lossDiscs;
  }
  const worst = mine
    .filter((a) => a.lossDiscs >= 0.5)
    .sort((a, b) => b.lossDiscs - a.lossDiscs)
    .slice(0, 3);
  let turningPoint: MoveAnalysis | null = null;
  let biggestDrop = 0;
  for (const a of mine) {
    const drop = a.evalBeforeUserDiscs - a.evalAfterUserDiscs;
    if (a.lossDiscs >= 0.5 && a.evalBeforeUserDiscs >= 0 && a.evalAfterUserDiscs < 0 && drop > biggestDrop) {
      biggestDrop = drop;
      turningPoint = a;
    }
  }
  return {
    userMoves: mine.length,
    totalLoss,
    avgLoss: mine.length ? totalLoss / mine.length : 0,
    bestRate: mine.length ? mine.filter((a) => a.lossDiscs < 0.5).length / mine.length : 0,
    classCounts,
    phaseLoss,
    worst,
    turningPoint,
  };
}

