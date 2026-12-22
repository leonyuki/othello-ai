// Training mode (訓練モード): weakness diagnosis + drill generation.
//
// Diagnosis is derived only from the user's own saved game analyses
// (MoveAnalysis[] from the review): every questionable-or-worse move is
// classified into one primary weakness category using the same computed
// pattern detection as the improvement report. Drills come from three
// sources, in priority order:
//   1. own   — positions from the user's real games where they lost discs
//   2. joseki — recall the book continuation of a named opening line
//   3. generated — positions from engine self-play, validated to contain
//      the theme's trap (a tempting move that loses discs) before use
// Nothing here invents a weakness: with no saved analyses the diagnosis is
// empty and the UI falls back to a labelled basic menu.

import { replayKifu, type MoveAnalysis } from "./analysis";
import { JOSEKI_LINES, josekiStatus, nextBookMoves, parseSquare } from "./joseki";
import {
  BLACK,
  analyzePositionAsync,
  applyMove,
  chooseMove,
  countStones,
  initialBoard,
  legalMoves,
  opponent,
  squareName,
  type Color,
} from "./othello";
import { detectPatterns, type PatternKey } from "./report";

export type CategoryKey =
  | "joseki"
  | "corner"
  | "xc"
  | "mobility"
  | "wing"
  | "frontier"
  | "overtake"
  | "parity"
  | "endgame"
  | "reading";

export const CATEGORY_KEYS: CategoryKey[] = [
  "joseki", "corner", "xc", "mobility", "wing",
  "frontier", "overtake", "parity", "endgame", "reading",
];

export const CATEGORIES: Record<CategoryKey, { label: string; desc: string; advice: string }> = {
  joseki: {
    label: "定石・序盤",
    desc: "定石の続きを覚え、序盤で損をしない",
    advice: "定石手の暗記と、外れた後の対応を練習します",
  },
  corner: {
    label: "角の献上",
    desc: "相手に角を取られる手を避ける",
    advice: "着手前に「相手の次手に角はないか」を確認する練習です",
  },
  xc: {
    label: "C/X打ち",
    desc: "角の隣に打つ危険を見極める",
    advice: "角が空いている間のC/Xマスの危険度を判断する練習です",
  },
  mobility: {
    label: "着手数管理",
    desc: "相手の合法手を狭める手を選ぶ",
    advice: "石を取る手より相手の選択肢を狭める手を探す練習です",
  },
  wing: {
    label: "辺の形",
    desc: "辺の両端Cマスを占める形を避ける",
    advice: "辺の形が角の取り合いにつながる局面の練習です",
  },
  frontier: {
    label: "フロンティア石",
    desc: "空きに接する石を増やさない",
    advice: "相手に打たれにくい、締まった形を作る練習です",
  },
  overtake: {
    label: "取りすぎ",
    desc: "序盤・中盤に石を取りすぎない",
    advice: "返す枚数が多い手の誘惑に負けない練習です",
  },
  parity: {
    label: "偶数理論",
    desc: "空き領域の偶奇を数えて打つ",
    advice: "奇数マスの空き領域を残さない終盤手前の練習です",
  },
  endgame: {
    label: "終盤の詰め",
    desc: "完全読み範囲を読み切る",
    advice: "空き10〜14マスを最後まで読んで石差を最大化する練習です",
  },
  reading: {
    label: "中盤の読み",
    desc: "中盤の最善手を見つける",
    advice: "候補手の損得を見比べて最善手を選ぶ総合練習です",
  },
};

export interface SavedGame {
  kifu: string[];
  playerColor: Color;
  analyses: MoveAnalysis[];
}

export interface Drill {
  /** Stable position key, also used for review scheduling. */
  id: string;
  category: CategoryKey;
  source: "own" | "joseki" | "generated";
  board: number[];
  /** Side to move — always the user in a drill. */
  color: Color;
  /** e.g. 自分の対局から・23手目 */
  context: string;
  prompt: string;
  /** Every legal move with its value (mover's perspective, discs). Null for joseki recall. */
  candidates: Array<{ move: number; scoreDiscs: number }> | null;
  bestMove: number | null;
  exact: boolean;
  /** Own-game drills: the move actually played, revealed after answering. */
  playedMove?: number;
  playedLoss?: number;
  /** Joseki drills: the named line's next move (the one correct answer). */
  bookMoves?: number[];
  /** Other book moves that belong to different named lines. */
  otherBookMoves?: number[];
  josekiName?: string;
  continuation?: string[];
  /** Leitner review drill (recorded; promotes/demotes its box). */
  isReview?: boolean;
  /** Re-queue of a drill missed earlier in this session (practice only). */
  isRequeue?: boolean;
  phase: "opening" | "middlegame" | "endgame";
  /** Principal variation from the best move (square names, "pass" included). */
  pv?: string[];
  /** Kifu entries leading to this position, when known (own game / joseki).
   *  Lets a retry game be recorded as a normal replayable game. */
  kifuPrefix?: string[];
}

export type PhaseKey = Drill["phase"];

export const PHASE_LABEL: Record<PhaseKey, string> = {
  opening: "序盤",
  middlegame: "中盤",
  endgame: "終盤",
};

export function phaseOfMoveNo(moveNo: number): PhaseKey {
  return moveNo <= 20 ? "opening" : moveNo <= 40 ? "middlegame" : "endgame";
}

/** Request to restart a real game from a drill position against the AI. */
export interface RetryGameRequest {
  board: number[];
  color: Color;
  kifuPrefix?: string[];
}

/** A Leitner review item whose interval has elapsed (from the server). */
export interface ReviewItem {
  key: string;
  category: CategoryKey;
  source: "own" | "joseki" | "generated";
  box: number;
}

export interface CategoryDiagnosis {
  key: CategoryKey;
  /** Mistakes (loss >= 1.5) whose primary category this is. */
  count: number;
  totalLoss: number;
  /** Games in which this weakness appeared. */
  games: number;
  severity: number;
}

export interface Diagnosis {
  games: number;
  userMoves: number;
  avgLoss: number;
  bestRate: number;
  categories: CategoryDiagnosis[];
  phaseAvgLoss: { opening: number | null; middlegame: number | null; endgame: number | null };
  exactLoss: number;
  exactMoves: number;
  josekiDeviationLoss: number;
  josekiDeviations: number;
  ownDrills: Drill[];
  /** Own exact-solve-range positions (any loss), for endgame drills. */
  ownEndgameDrills: Drill[];
}

const PATTERN_PRIORITY: PatternKey[] = [
  "corner", "xc", "wing", "parity", "mobility", "frontier", "overtake",
];

/** One primary weakness category for a mistake, most specific pattern first. */
/** Primary weakness category of one analyzed mistake (also used by review). */
export function categoryForMistake(
  a: MoveAnalysis,
  moveNo: number,
  boardBefore: number[],
  playerColor: Color,
): CategoryKey {
  return primaryCategory(a, moveNo, boardBefore, playerColor);
}

function primaryCategory(
  a: MoveAnalysis,
  moveNo: number,
  boardBefore: number[],
  playerColor: Color,
): CategoryKey {
  const hits = detectPatterns(a, moveNo, boardBefore, playerColor, 0.5);
  for (const key of PATTERN_PRIORITY) {
    if (hits.some((h) => h.key === key)) return key;
  }
  if (a.exact) return "endgame";
  if (moveNo <= 20) return "joseki";
  return "reading";
}

export function diagnose(games: SavedGame[]): Diagnosis {
  const agg = new Map<CategoryKey, { count: number; totalLoss: number; gameSet: Set<number> }>();
  const ownDrills: Drill[] = [];
  const ownEndgameDrills: Drill[] = [];
  let userMoves = 0;
  let totalLoss = 0;
  let bestCount = 0;
  let exactLoss = 0;
  let exactMoves = 0;
  let josekiDeviationLoss = 0;
  let josekiDeviations = 0;
  const phase = {
    opening: { moves: 0, loss: 0 },
    middlegame: { moves: 0, loss: 0 },
    endgame: { moves: 0, loss: 0 },
  };

  games.forEach((game, gameIndex) => {
    const replay = replayKifu(game.kifu);
    const userColor = game.playerColor === BLACK ? "black" : "white";
    let moveNo = 0;
    const moveNoOf = new Map<number, number>();
    for (const a of game.analyses) {
      if (a.move !== "pass") moveNoOf.set(a.ply, ++moveNo);
    }

    // Joseki deviation by the user (only when a book move existed).
    const playedSquares = game.kifu.filter((k) => k !== "pass").map(parseSquare);
    const joseki = josekiStatus(playedSquares);
    if (joseki.deviatedAt && nextBookMoves(playedSquares.slice(0, joseki.deviatedAt - 1)).length > 0) {
      let played = 0;
      for (let i = 0; i < game.kifu.length; i++) {
        if (game.kifu[i] !== "pass") played++;
        if (played === joseki.deviatedAt) {
          const dev = game.analyses.find((a) => a.ply === i + 1);
          if (dev && dev.color === userColor) {
            josekiDeviations++;
            josekiDeviationLoss += dev.lossDiscs;
          }
          break;
        }
      }
    }

    for (const a of game.analyses) {
      if (a.color !== userColor || a.move === "pass") continue;
      const n = moveNoOf.get(a.ply) ?? a.ply;
      userMoves++;
      totalLoss += a.lossDiscs;
      if (a.lossDiscs < 0.5) bestCount++;
      const phaseKey = n <= 20 ? "opening" : n <= 40 ? "middlegame" : "endgame";
      phase[phaseKey].moves++;
      phase[phaseKey].loss += a.lossDiscs;
      if (a.exact) {
        exactMoves++;
        exactLoss += a.lossDiscs;
      }
      const boardBefore = replay.boards[a.ply - 1];
      if (!boardBefore) continue;
      // Endgame drill pool: every exact-range position with a real choice,
      // not only mistakes, so endgame training uses the user's own games first.
      if (a.exact && a.candidates.length >= 3) {
        ownEndgameDrills.push({
          id: `own:${game.kifu.join(" ")}|${game.playerColor}|${a.ply}`,
          category: "endgame",
          source: "own",
          board: [...boardBefore],
          color: game.playerColor,
          context: `自分の対局の終盤・${n}手目（完全読み）`,
          prompt: "最後まで読み切って、最善手を選んでください",
          candidates: a.candidates
            .map((c) => ({ move: parseSquare(c.move), scoreDiscs: c.scoreDiscs }))
            .filter((c) => c.move >= 0),
          bestMove: a.bestMove ? parseSquare(a.bestMove) : null,
          exact: true,
          playedMove: parseSquare(a.move),
          playedLoss: a.lossDiscs,
          phase: "endgame",
          pv: a.pv,
          kifuPrefix: game.kifu.slice(0, a.ply - 1),
        });
      }
      if (a.lossDiscs < 1.0) continue;
      const category = primaryCategory(a, n, boardBefore, game.playerColor);
      if (a.lossDiscs >= 1.5) {
        const entry = agg.get(category) ?? { count: 0, totalLoss: 0, gameSet: new Set<number>() };
        entry.count++;
        entry.totalLoss += a.lossDiscs;
        entry.gameSet.add(gameIndex);
        agg.set(category, entry);
      }
      ownDrills.push({
        id: `own:${game.kifu.join(" ")}|${game.playerColor}|${a.ply}`,
        category,
        source: "own",
        board: [...boardBefore],
        color: game.playerColor,
        context: `自分の対局から・${n}手目`,
        prompt: "この局面で最善手を選んでください",
        candidates: a.candidates
          .map((c) => ({ move: parseSquare(c.move), scoreDiscs: c.scoreDiscs }))
          .filter((c) => c.move >= 0),
        bestMove: a.bestMove ? parseSquare(a.bestMove) : null,
        exact: a.exact,
        playedMove: parseSquare(a.move),
        playedLoss: a.lossDiscs,
        phase: phaseOfMoveNo(n),
        pv: a.pv,
        kifuPrefix: game.kifu.slice(0, a.ply - 1),
      });
    }
  });

  const categories: CategoryDiagnosis[] = CATEGORY_KEYS.map((key) => {
    const entry = agg.get(key);
    const count = entry?.count ?? 0;
    const loss = entry?.totalLoss ?? 0;
    return {
      key,
      count,
      totalLoss: loss,
      games: entry?.gameSet.size ?? 0,
      // Repeated across games weighs more than one bad game.
      severity: loss + count * 0.5 + Math.max(0, (entry?.gameSet.size ?? 0) - 1) * 1.5,
    };
  }).sort((x, y) => y.severity - x.severity);

  ownDrills.sort((x, y) => (y.playedLoss ?? 0) - (x.playedLoss ?? 0));
  ownEndgameDrills.sort((x, y) => (y.playedLoss ?? 0) - (x.playedLoss ?? 0));

  const phaseAvg = (p: { moves: number; loss: number }) =>
    p.moves > 0 ? p.loss / p.moves : null;

  return {
    games: games.length,
    userMoves,
    avgLoss: userMoves ? totalLoss / userMoves : 0,
    bestRate: userMoves ? bestCount / userMoves : 0,
    categories,
    phaseAvgLoss: {
      opening: phaseAvg(phase.opening),
      middlegame: phaseAvg(phase.middlegame),
      endgame: phaseAvg(phase.endgame),
    },
    exactLoss,
    exactMoves,
    josekiDeviationLoss,
    josekiDeviations,
    ownDrills: ownDrills.slice(0, 80),
    ownEndgameDrills: ownEndgameDrills.slice(0, 40),
  };
}

// ---------------------------------------------------------------------------
// Joseki recall drills

function replaySquares(seq: number[]): { board: number[]; turn: Color } | null {
  let board = initialBoard();
  let turn: Color = BLACK;
  for (const sq of seq) {
    if (legalMoves(board, turn).length === 0) turn = opponent(turn);
    if (!legalMoves(board, turn).includes(sq)) return null;
    board = applyMove(board, sq, turn).board;
    turn = opponent(turn);
  }
  if (legalMoves(board, turn).length === 0) turn = opponent(turn);
  return { board: Array.from(board), turn };
}

const shuffle = <T,>(arr: T[]): T[] => {
  const out = [...arr];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [out[i], out[j]] = [out[j]!, out[i]!];
  }
  return out;
};

/**
 * Recall drills: show a position from a named joseki line and ask for a
 * book move (定石手). The line name is revealed only after answering.
 * Positions where almost every legal move is a book move (shared prefixes
 * of many lines) are skipped so the question stays meaningful: at most 3
 * book moves are accepted.
 */
export function josekiDrills(count: number, excludeIds: Set<string>): Drill[] {
  const drills: Drill[] = [];
  const usedLines = new Set<string>();
  const seenKifu = new Set<string>();
  const lines = JOSEKI_LINES.filter((l) => {
    if (l.kifu.length / 2 < 5 || seenKifu.has(l.kifu)) return false;
    seenKifu.add(l.kifu);
    return true;
  })
    .map((l) => ({
      line: l,
      // Deeper lines have specific continuations; shallow named lines are
      // still included when their continuation happens to be specific.
      rank: Math.min(l.kifu.length / 2, 12) + Math.random() * 4,
    }))
    .sort((a, b) => b.rank - a.rank)
    .map((x) => x.line);
  for (const line of lines) {
    if (drills.length >= count) break;
    if (usedLines.has(line.kifu)) continue;
    const drill = buildJosekiDrill(line.kifu, line.name, excludeIds);
    if (!drill) continue;
    drills.push(drill);
    excludeIds.add(drill.id);
    usedLines.add(line.kifu);
  }
  return drills;
}

function buildJosekiDrill(
  lineKifu: string,
  lineName: string,
  excludeIds: Set<string>,
  fixedPly?: number,
): Drill | null {
  const moves: number[] = [];
  for (let i = 0; i + 1 < lineKifu.length; i += 2) {
    moves.push(parseSquare(lineKifu.slice(i, i + 2)));
  }
  if (moves.some((m) => m < 0)) return null;
  const maxPly = Math.min(moves.length - 1, 12);
  const minPly = Math.min(3, maxPly);
  const plies = fixedPly != null
    ? [fixedPly]
    : Array.from({ length: 10 }, () => minPly + Math.floor(Math.random() * (maxPly - minPly + 1)));
  for (const ply of plies) {
    if (ply < 0 || ply > maxPly) continue;
    const id = `joseki:${lineKifu}|${ply}`;
    if (fixedPly == null && excludeIds.has(id)) continue;
    const seq = moves.slice(0, ply);
    const position = replaySquares(seq);
    if (!position) continue;
    if (legalMoves(Int8Array.from(position.board), position.turn).length < 4) continue;
    const bookMoves = nextBookMoves(seq);
    if (bookMoves.length === 0 || bookMoves.length > 3) continue;
    if (!bookMoves.includes(moves[ply]!)) continue;
    return {
      id,
      category: "joseki",
      source: "joseki",
      board: position.board,
      color: position.turn,
      context: `定石ドリル・${ply + 1}手目`,
      prompt: "定石手（定石ブックの続き）はどれですか？",
      candidates: null,
      bestMove: moves[ply] ?? null,
      exact: false,
      bookMoves,
      otherBookMoves: bookMoves.filter((m) => m !== moves[ply]),
      josekiName: lineName,
      continuation: moves.slice(ply).map(squareName),
      phase: "opening",
      pv: moves.slice(ply).map(squareName),
      kifuPrefix: seq.map(squareName),
    };
  }
  return null;
}

/** Rebuild a joseki drill from its position key (Leitner review). */
export function josekiDrillFromKey(key: string): Drill | null {
  const match = /^joseki:(.+)\|(\d+)$/.exec(key);
  if (!match) return null;
  const line = JOSEKI_LINES.find((l) => l.kifu === match[1]);
  if (!line) return null;
  return buildJosekiDrill(line.kifu, line.name, new Set(), Number(match[2]));
}

// ---------------------------------------------------------------------------
// Generated drills from engine self-play

interface Snapshot {
  board: number[];
  turn: Color;
  empties: number;
}

const yieldToUi = () => new Promise<void>((r) => setTimeout(r, 0));

/** One blundery self-play game; snapshots at every ply for drill mining. */
async function selfPlaySnapshots(isCancelled: () => boolean): Promise<Snapshot[]> {
  let board = initialBoard();
  let turn: Color = BLACK;
  const history: number[] = [];
  const snapshots: Snapshot[] = [];
  let sinceYield = 0;
  for (;;) {
    if (isCancelled()) return snapshots;
    const legal = legalMoves(board, turn);
    if (legal.length === 0) {
      if (legalMoves(board, opponent(turn)).length === 0) break;
      turn = opponent(turn);
      continue;
    }
    snapshots.push({ board: Array.from(board), turn, empties: countStones(board).empty });
    const choice = chooseMove(board, turn, 2, {
      depth: 4, timeMs: 60, blunderWindow: 250, randomRate: 0.08,
      openingWindow: 0, openingDiscs: 0, exactEmpties: 0, exactAttemptEmpties: 0,
    }, history);
    board = applyMove(board, choice.move, turn).board;
    history.push(choice.move);
    turn = opponent(turn);
    if (++sinceYield >= 4) {
      sinceYield = 0;
      await yieldToUi();
    }
  }
  return snapshots;
}

function fakeAnalysis(
  move: number,
  loss: number,
  bestMove: number,
  exact: boolean,
): MoveAnalysis {
  return {
    ply: 1,
    move: squareName(move),
    color: "black",
    bestMove: squareName(bestMove),
    lossDiscs: loss,
    playedDiscs: 0,
    bestDiscs: loss,
    exact,
    depth: 0,
    candidates: [],
    pv: [],
    evalBeforeUserDiscs: 0,
    evalAfterUserDiscs: 0,
    classification: "悪手",
  };
}

/** Does this position contain the category's trap (a losing move of that type)? */
function themeTrapPresent(
  category: CategoryKey,
  board: number[],
  color: Color,
  candidates: Array<{ move: number; scoreDiscs: number }>,
  exact: boolean,
): boolean {
  if (candidates.length < 4) return false;
  const best = candidates[0]!;
  const worstLoss = best.scoreDiscs - candidates[candidates.length - 1]!.scoreDiscs;
  if (category === "endgame") {
    // A real decision: exact, not already decided, and a wrong move costs.
    return exact && Math.abs(best.scoreDiscs) <= 20 && worstLoss >= 4;
  }
  if (worstLoss < 3) return false;
  // "Take the corner" is not the lesson of a midgame theme drill, and a
  // position that is already decided teaches little either.
  if ([0, 7, 56, 63].includes(best.move)) return false;
  if (Math.abs(best.scoreDiscs) > 24) return false;
  if (category === "reading" || category === "joseki") return true;
  const moveNo = 64 - countStones(Int8Array.from(board)).empty - 3;
  return candidates.some((c) => {
    const loss = best.scoreDiscs - c.scoreDiscs;
    if (loss < 1.5) return false;
    const hits = detectPatterns(fakeAnalysis(c.move, loss, best.move, exact), moveNo, board, color);
    return hits.some((h) => h.key === category);
  });
}

const TARGET_EMPTIES: Record<CategoryKey, [number, number]> = {
  joseki: [40, 52],
  corner: [18, 38],
  xc: [24, 42],
  mobility: [20, 38],
  wing: [18, 36],
  frontier: [22, 40],
  overtake: [24, 44],
  parity: [13, 20],
  endgame: [10, 14],
  reading: [18, 36],
};

/**
 * Generate up to `count` validated drills for a category. Positions are
 * mined from self-play games and analyzed; a position is only used when it
 * actually contains the theme's trap, so the drill teaches what it claims.
 */
export async function generatedDrills(
  category: CategoryKey,
  count: number,
  excludeIds: Set<string>,
  onProgress: (text: string) => void,
  isCancelled: () => boolean,
): Promise<Drill[]> {
  const drills: Drill[] = [];
  const [minEmpty, maxEmpty] = TARGET_EMPTIES[category];
  let analyses = 0;
  for (let game = 0; game < 4 && drills.length < count && analyses < 24 && !isCancelled(); game++) {
    let analysesThisGame = 0;
    onProgress(`${CATEGORIES[category].label}の問題を生成中…（対局シミュレーション）`);
    const snapshots = await selfPlaySnapshots(isCancelled);
    const pool = shuffle(
      snapshots.filter((s) => s.empties >= minEmpty && s.empties <= maxEmpty),
    );
    for (const snap of pool) {
      if (drills.length >= count || analyses >= 24 || analysesThisGame >= 8 || isCancelled()) break;
      const id = `gen:${snap.board.join("")}:${snap.turn}`;
      if (excludeIds.has(id)) continue;
      analyses++;
      analysesThisGame++;
      onProgress(`${CATEGORIES[category].label}の問題を生成中…（局面を解析 ${analyses}）`);
      let analysis;
      try {
        analysis = await analyzePositionAsync(Int8Array.from(snap.board), snap.turn, {
          budgetMs: snap.empties <= 16 ? 4000 : 350,
          maxDepth: 10,
          isCancelled,
        });
      } catch {
        return drills;
      }
      const candidates = analysis.candidates.map((c) => ({
        move: c.move,
        scoreDiscs: c.scoreDiscs,
      }));
      if (!themeTrapPresent(category, snap.board, snap.turn, candidates, analysis.exact)) {
        continue;
      }
      excludeIds.add(id);
      drills.push({
        id,
        category,
        source: "generated",
        board: snap.board,
        color: snap.turn,
        context:
          category === "endgame"
            ? `生成局面・終盤詰め・空き${snap.empties}マス（完全読み）`
            : `生成局面・空き${snap.empties}マス`,
        prompt:
          category === "endgame"
            ? "最後まで読み切って、最善手を選んでください"
            : "この局面で最善手を選んでください",
        candidates,
        bestMove: analysis.bestMove,
        exact: analysis.exact,
        phase: snap.empties <= 16 ? "endgame" : "middlegame",
        pv: analysis.pv.map((sq) => (sq < 0 ? "pass" : squareName(sq))),
      });
    }
  }
  return drills;
}

/**
 * Rebuild a drill for a Leitner review item whose interval has elapsed.
 * Own-game and joseki positions come from their pools/keys; generated
 * positions are re-analyzed from the board encoded in the key.
 */
export async function drillFromReviewItem(
  item: ReviewItem,
  diagnosis: Diagnosis,
  isCancelled: () => boolean,
): Promise<Drill | null> {
  if (item.source === "own") {
    const drill =
      diagnosis.ownDrills.find((d) => d.id === item.key) ??
      diagnosis.ownEndgameDrills.find((d) => d.id === item.key);
    if (drill) return { ...drill, isReview: true };
    // Not in the current diagnosis pool (older game / small loss): rebuild
    // from the kifu embedded in the key so the Leitner item never ghosts.
    const match = /^own:(.+)\|(1|2)\|(\d+)$/.exec(item.key);
    if (!match) return null;
    const kifu = match[1]!.split(" ").filter(Boolean);
    const playerColor = Number(match[2]) as Color;
    const ply = Number(match[3]);
    const replay = replayKifu(kifu);
    const board = replay.boards[ply - 1];
    const playedEntry = kifu[ply - 1];
    if (!board || !playedEntry || playedEntry === "pass") return null;
    if (legalMoves(Int8Array.from(board), playerColor).length === 0) return null;
    const empties = countStones(Int8Array.from(board)).empty;
    try {
      const analysis = await analyzePositionAsync(Int8Array.from(board), playerColor, {
        budgetMs: empties <= 16 ? 4000 : 400,
        maxDepth: 10,
        isCancelled,
      });
      const moveNo = kifu.slice(0, ply).filter((e) => e !== "pass").length;
      const playedSq = parseSquare(playedEntry);
      const playedScore = analysis.candidates.find((c) => c.move === playedSq)?.scoreDiscs;
      return {
        id: item.key,
        category: item.category,
        source: "own",
        board: [...board],
        color: playerColor,
        context: `復習・自分の対局から・${moveNo}手目`,
        prompt: "この局面で最善手を選んでください",
        candidates: analysis.candidates.map((c) => ({ move: c.move, scoreDiscs: c.scoreDiscs })),
        bestMove: analysis.bestMove,
        exact: analysis.exact,
        playedMove: playedSq,
        playedLoss:
          playedScore != null ? Math.max(0, analysis.scoreDiscs - playedScore) : undefined,
        isReview: true,
        phase: phaseOfMoveNo(moveNo),
        pv: analysis.pv.map((sq) => (sq < 0 ? "pass" : squareName(sq))),
        kifuPrefix: kifu.slice(0, ply - 1),
      };
    } catch {
      return null;
    }
  }
  if (item.source === "joseki") {
    const drill = josekiDrillFromKey(item.key);
    return drill ? { ...drill, isReview: true } : null;
  }
  const match = /^gen:([0-2]{64}):([12])$/.exec(item.key);
  if (!match) return null;
  const board = match[1]!.split("").map(Number);
  const color = Number(match[2]) as Color;
  const empties = countStones(Int8Array.from(board)).empty;
  if (legalMoves(Int8Array.from(board), color).length === 0) return null;
  try {
    const analysis = await analyzePositionAsync(Int8Array.from(board), color, {
      budgetMs: empties <= 16 ? 4000 : 350,
      maxDepth: 10,
      isCancelled,
    });
    return {
      id: item.key,
      category: item.category,
      source: "generated",
      board,
      color,
      context: `復習・生成局面・空き${empties}マス${analysis.exact ? "（完全読み）" : ""}`,
      prompt: "この局面で最善手を選んでください",
      candidates: analysis.candidates.map((c) => ({ move: c.move, scoreDiscs: c.scoreDiscs })),
      bestMove: analysis.bestMove,
      exact: analysis.exact,
      isReview: true,
      phase: empties <= 16 ? "endgame" : "middlegame",
      pv: analysis.pv.map((sq) => (sq < 0 ? "pass" : squareName(sq))),
    };
  } catch {
    return null;
  }
}
