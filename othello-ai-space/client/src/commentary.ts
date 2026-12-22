// One-sentence commentary （一文講評） for a past game: what kind of game it
// was, readable from the history list alone.
//
// Two generators share the sentence builder:
// - buildAnalysisCommentary: from the full post-game review analysis
//   (per-move disc losses, turning point, exact endgame). Losses before the
//   exact range are estimates and are worded with 約; exact-range losses
//   are exact.
// - buildLightCommentary: for games with no saved analysis. Uses only
//   cheap, exact facts (joseki book status, corners taken, final margin,
//   how the game ended, rating gap) plus a static-evaluation trajectory
//   (evaluate() at every ply, ~0.3ms per game) to estimate how the game
//   flowed. The UI labels these 講評（推定）; once the review analysis is
//   saved, the commentary is regenerated from it and replaces the estimate.
//
// Every claim is derived from the kifu / context; nothing is invented.
// Sentences are a single 。-terminated sentence, roughly 40-80 characters.

import { replayKifu, summarizeReview, type MoveAnalysis } from "./analysis";
import { josekiStatus, nextBookMoves, parseSquare } from "./joseki";
import { detectPatterns } from "./report";
import {
  BLACK,
  WHITE,
  countStones,
  evaluate,
  legalMoves,
  type Color,
} from "./othello";

// v2: mover colors from replay (pass-safe), early-ending move-count wording.
// v3: XOT / short-kifu handling, comeback wording, static-eval side-to-move.
// v4: no static-eval ahead/behind claims past move 46 in early endings.
// v5: pattern-blend evaluation; commentaries regenerate with the new eval.
export const COMMENTARY_VERSION = 5;

export interface CommentaryContext {
  playerColor: Color;
  outcome: "win" | "lose" | "draw" | "unfinished";
  /** Why the game ended early: 相手投了 / 投了 / 時間切れ / 相手時間切れ … */
  endLabel?: string | null;
  blackCount: number;
  whiteCount: number;
  opponentRating?: number | null;
  /** Player rating before the game (for 格上/格下）. */
  playerRating?: number | null;
  level?: number | null;
  /** Quest mode label （5分 / 1分 / XOT), when known. */
  modeLabel?: string | null;
  /** True when the board reached a scored finish (margin is meaningful). */
  finished: boolean;
}

/**
 * Fallback context when the caller only knows the kifu (e.g. review opened
 * straight after an AI game). History rows pass their own context because
 * quest resign/timeout outcomes cannot be derived from the board.
 */
export function contextFromKifu(
  kifu: string[],
  playerColor: Color,
  finished: boolean | undefined,
  level?: number,
): CommentaryContext {
  const replay = replayKifu(kifu);
  const finalBoard = Int8Array.from(replay.boards[replay.boards.length - 1] ?? []);
  const counts = countStones(finalBoard);
  const gameOver =
    finalBoard.length === 64 &&
    legalMoves(finalBoard, BLACK).length === 0 &&
    legalMoves(finalBoard, WHITE).length === 0;
  const my = playerColor === BLACK ? counts.black : counts.white;
  const opp = playerColor === BLACK ? counts.white : counts.black;
  if (gameOver) {
    return {
      playerColor,
      outcome: my > opp ? "win" : my < opp ? "lose" : "draw",
      blackCount: counts.black,
      whiteCount: counts.white,
      level: level ?? null,
      finished: true,
    };
  }
  if (finished === false) {
    return {
      playerColor,
      outcome: "unfinished",
      blackCount: counts.black,
      whiteCount: counts.white,
      level: level ?? null,
      finished: false,
    };
  }
  // Not finished and not a partial import: the player resigned.
  return {
    playerColor,
    outcome: "lose",
    endLabel: "投了",
    blackCount: counts.black,
    whiteCount: counts.white,
    level: level ?? null,
    finished: false,
  };
}

// ---------------------------------------------------------------------------
// Shared facts

const CORNERS = [0, 7, 56, 63];

interface Facts {
  totalMoves: number;
  /** Player minus opponent disc count (meaningful when finished). */
  margin: number;
  josekiLabel: string | null;
  bookPlies: number;
  deviatedAt: number | null;
  deviationBy: "user" | "opp" | null;
  /** Book line simply ended; nobody deviated. */
  bookEnded: boolean;
  cornersMine: number;
  cornersOpp: number;
  /** XOT: the first 8 moves are a random fixed start, not chosen play. */
  isXot: boolean;
}

function collectFacts(kifu: string[], ctx: CommentaryContext): Facts {
  const played = kifu.filter((k) => k !== "pass");
  const squares = played.map(parseSquare).filter((s) => s >= 0);
  const joseki = josekiStatus(squares);
  // Mover colors come from the replay, not move-number parity: after a
  // pass the same color moves twice, so parity would misattribute corners
  // and the joseki deviation.
  const replay = replayKifu(kifu);
  let deviationBy: Facts["deviationBy"] = null;
  let bookEnded = false;
  if (joseki.deviatedAt != null) {
    let playedCount = 0;
    for (let i = 0; i < kifu.length; i++) {
      if (kifu[i] === "pass") continue;
      playedCount++;
      if (playedCount === joseki.deviatedAt) {
        deviationBy =
          replay.turns[i] === ctx.playerColor ? "user" : "opp";
        break;
      }
    }
    bookEnded =
      nextBookMoves(squares.slice(0, joseki.deviatedAt - 1)).length === 0;
  }
  let cornersMine = 0;
  let cornersOpp = 0;
  kifu.forEach((entry, i) => {
    if (entry === "pass" || !CORNERS.includes(parseSquare(entry))) return;
    if (replay.turns[i] === ctx.playerColor) cornersMine++;
    else cornersOpp++;
  });
  const my = ctx.playerColor === BLACK ? ctx.blackCount : ctx.whiteCount;
  const opp = ctx.playerColor === BLACK ? ctx.whiteCount : ctx.blackCount;
  return {
    totalMoves: played.length,
    margin: my - opp,
    josekiLabel: joseki.label,
    bookPlies: joseki.bookPlies,
    deviatedAt: joseki.deviatedAt,
    deviationBy,
    bookEnded,
    cornersMine,
    cornersOpp,
    isXot: ctx.modeLabel === "XOT",
  };
}

/** Opening clause, e.g. 「虎定石で12手目まで定石通り」. `short` drops details. */
function openingClause(f: Facts, short = false): string {
  if (f.isXot) return "XOTのランダム開始局面から";
  if (f.totalMoves === 0) return "";
  const label = f.josekiLabel;
  if (f.deviatedAt == null) {
    // Never left the book (includes short partial kifu).
    if (label) {
      return short
        ? `${label}の流れで`
        : `${label}で${f.bookPlies}手目まで定石通り`;
    }
    return `${f.bookPlies}手目まで定石の範囲内`;
  }
  if (f.bookEnded) {
    if (!label) return `${f.bookPlies}手目まで定石の範囲内`;
    if (short) return `${label}の流れで`;
    return label.endsWith("定石")
      ? `${label}は${f.bookPlies}手目まで`
      : `${label}の定石は${f.bookPlies}手目まで`;
  }
  if (label && f.bookPlies >= 5) {
    if (short) return `${label}の流れで`;
    const who =
      f.deviationBy === "user"
        ? `${f.deviatedAt}手目に自分から定石を外れ`
        : `${f.deviatedAt}手目に相手が定石を外れ`;
    return `${label}で${f.bookPlies}手目まで定石通り、${who}`;
  }
  if (label) {
    return short
      ? `${label}の流れで`
      : `${label}から${f.deviatedAt}手目で定石を外れ`;
  }
  return f.bookPlies >= 5
    ? `${f.bookPlies}手目まで定石通り、${f.deviatedAt}手目で定石を外れ`
    : "序盤早々に定石を外れ";
}

/** 格上/格下 prefix, only when the gap is clear and adds meaning. */
function ratingPrefix(ctx: CommentaryContext): string {
  if (ctx.opponentRating == null || ctx.playerRating == null) return "";
  const diff = ctx.opponentRating - ctx.playerRating;
  if (ctx.outcome === "win" && diff >= 90) return "格上相手に";
  if (ctx.outcome === "lose" && diff <= -90) return "格下相手に";
  return "";
}

/**
 * Ending clause as a verb phrase ending in 一局/好局/惜敗 etc., without 。.
 * e.g. 「12石差で敗れた一局」「2石差で逃げ切った好局」「相手の投了で勝った一局」
 */
function endingClause(
  f: Facts,
  ctx: CommentaryContext,
  opts: { goodGame?: boolean; comeback?: boolean } = {},
): string {
  const goodGame = opts.goodGame ?? false;
  const rating = ratingPrefix(ctx);
  const end = ctx.endLabel ?? null;
  if (ctx.outcome === "unfinished") {
    return f.totalMoves === 0
      ? "着手のない途中棋譜である"
      : `${f.totalMoves}手目までの途中棋譜である`;
  }
  if (end) {
    if (ctx.outcome === "win") {
      const how = end.replace(/^相手/, "");
      return f.totalMoves === 0
        ? `${rating}着手前に相手の${how}により勝った一局`
        : `${rating}${f.totalMoves}手まで進んだ局面で相手の${how}により勝った一局`;
    }
    if (ctx.outcome === "lose") {
      if (end === "投了") {
        return f.totalMoves === 0
          ? `${rating}着手前に投了して敗れた一局`
          : `${rating}${f.totalMoves}手まで進んだ局面で投了して敗れた一局`;
      }
      const mode =
        ctx.modeLabel && !f.isXot ? `${ctx.modeLabel}対局で` : "";
      return `${rating}${mode}${f.totalMoves}手まで進んだところで${end}で敗れた一局`;
    }
  }
  const m = Math.abs(f.margin);
  if (ctx.outcome === "draw") {
    const my = ctx.playerColor === BLACK ? ctx.blackCount : ctx.whiteCount;
    const opp = ctx.playerColor === BLACK ? ctx.whiteCount : ctx.blackCount;
    return `${my}-${opp}で引き分けた一局`;
  }
  if (ctx.outcome === "win") {
    if (m >= 20) return `${rating}${m}石差の大勝となった一局`;
    if (m >= 10) return `${rating}${m}石差で快勝した一局`;
    if (m >= 4) return `${rating}${m}石差で勝ち切った${goodGame ? "好局" : "一局"}`;
    // 逃げ切った only fits a wire-to-wire win, not a comeback.
    return opts.comeback
      ? `${rating}${m}石差で競り勝った${goodGame ? "好局" : "一局"}`
      : `${rating}${m}石差で逃げ切った${goodGame ? "好局" : "一局"}`;
  }
  // lose
  if (m >= 20) return `${rating}${m}石差の大敗となった一局`;
  if (m >= 10) return `${rating}${m}石差で敗れた一局`;
  if (m >= 4) return `${rating}${m}石差で敗れた一局`;
  return `${rating}${m}石差の惜敗となった一局`;
}

function lossText(loss: number, exact: boolean): string {
  if (exact) return `${Math.round(loss)}石損`;
  return loss >= 5.95 ? `約${Math.round(loss)}石損` : `約${loss.toFixed(1)}石損`;
}

/**
 * Join opening / middle / ending into one sentence, shortening the opening
 * first if it runs long. Middle may be empty.
 */
function assemble(
  f: Facts,
  middle: string,
  ending: string,
  detail?: string,
): string {
  const opening = openingClause(f);
  const join = (parts: string[]) => parts.filter(Boolean).join("、") + "。";
  let full = join([opening, middle, ending]);
  // Detail (corner counts) only after a plain continuative middle: after
  // 〜が / 〜ながらも / 〜で it reads as a contradiction or a time jump.
  if (
    full.length < 40 &&
    detail &&
    !full.includes(detail) &&
    !/(が|ながらも|で)$/.test(middle)
  ) {
    full = join([opening, middle, detail, ending]);
  }
  if (full.length <= 84) return full;
  return join([openingClause(f, true), middle, ending]);
}

/** Extra exact fact used only to pad a too-short sentence. */
function detailClause(f: Facts, ctx: CommentaryContext): string | undefined {
  if (ctx.outcome === "win" && f.cornersMine >= 2) {
    return `角を${f.cornersMine}つ確保し`;
  }
  if (ctx.outcome === "lose" && f.cornersOpp >= 2) {
    return `角を${f.cornersOpp}つ取られ`;
  }
  // Only outcome-consistent corner facts: 「角を取られ」 in a win (or the
  // reverse) reads as a contradiction even when literally true.
  return undefined;
}

// ---------------------------------------------------------------------------
// Light commentary (static evaluation trajectory)

interface PhaseEvals {
  middle: number | null;
  last: number | null;
}

function phaseEvals(kifu: string[], ctx: CommentaryContext): PhaseEvals {
  const replay = replayKifu(kifu);
  // Static eval from the player's perspective at every ply, lightly
  // smoothed (3-ply mean) because raw disc swings make it jumpy late.
  // evaluate() assumes `color` is the side to move (parity term), so
  // evaluate from the mover's side and flip the sign for the opponent.
  const raw = replay.boards.map((b, i) => {
    const turn = replay.turns[i] ?? ctx.playerColor;
    const sign = turn === ctx.playerColor ? 1 : -1;
    return (sign * evaluate(Int8Array.from(b), turn)) / 100;
  });
  const ev = raw.map((_v, i) => {
    const window = raw.slice(Math.max(0, i - 1), i + 2);
    return window.reduce((s, x) => s + x, 0) / window.length;
  });
  const mean = (from: number, to: number): number | null => {
    const slice = ev.slice(from, Math.min(to + 1, ev.length));
    if (slice.length < 3) return null;
    return slice.reduce((s, x) => s + x, 0) / slice.length;
  };
  return {
    middle: mean(24, 38),
    last: ev.length ? ev[ev.length - 1]! : null,
  };
}

// Static-eval thresholds (disc equivalents). The evaluator is muted in the
// middlegame, so ±2 already means a clear positional edge there.
const AHEAD = 2;
const BEHIND = -2;

function lightMiddle(f: Facts, ctx: CommentaryContext, ph: PhaseEvals): string {
  const mid = ph.middle;
  const last = ph.last;
  const earlyEnd = ctx.endLabel != null;
  if (f.totalMoves === 0) return "";

  if (ctx.outcome === "unfinished") {
    if (f.totalMoves >= 46) return "終盤の局面にあり";
    if (last != null && last >= AHEAD) return "現局面は優勢の形勢にあり";
    if (last != null && last <= BEHIND) return "現局面は劣勢の形勢にあり";
    return "現局面は互角に近い形勢にあり";
  }

  // Static eval is disc-count-heavy with few empties left and can point
  // the wrong way there (a winning endgame often has fewer discs), so
  // past move 46 the final position is only described by the stone
  // margin itself, never as 優勢/劣勢 from the static eval.
  const staticAhead = f.totalMoves < 46 && last != null && last >= AHEAD;
  const staticBehind = f.totalMoves < 46 && last != null && last <= BEHIND;
  if (earlyEnd && ctx.outcome === "win") {
    if (staticBehind) return "劣勢の形勢だったが";
    if (staticAhead) return "優位な形勢で";
    if (f.totalMoves >= 46 && f.margin >= 10) {
      return "石数で大きくリードし";
    }
    if (f.totalMoves >= 46 && f.margin <= -10) {
      return "石数では引き離されていたが";
    }
    return f.totalMoves >= 46 ? "" : "互角の形勢で";
  }
  if (earlyEnd && ctx.outcome === "lose") {
    if (ctx.endLabel !== "投了" && staticAhead) {
      return "優勢な形勢だったが";
    }
    if (staticBehind) return "劣勢が続き";
    if (f.totalMoves >= 46 && f.margin <= -10) {
      return "石数で大きく引き離され";
    }
    return f.totalMoves >= 46 ? "" : "互角の形勢で";
  }

  if (ctx.outcome === "draw") {
    // No late static-eval claims: with few empties the disc-count term can
    // point the wrong way (a winning endgame often has fewer discs).
    if (mid != null && mid <= BEHIND) return "中盤の劣勢から盛り返し";
    if (mid != null && mid >= AHEAD) return "中盤は優勢だったが勝ち切れず";
    return "最後まで互角に近い展開で";
  }

  if (ctx.outcome === "win") {
    if (mid != null && mid <= BEHIND) return "中盤は劣勢だったが終盤に盛り返し";
    if (mid != null && mid >= AHEAD) return "中盤から優位を保ち";
    if (f.cornersMine >= 3) return `角を${f.cornersMine}つ確保して主導権を握り`;
    if (f.margin >= 10) return "終盤に差を広げ";
    return "互角の展開から抜け出し";
  }

  // lose by score
  if (mid != null && mid >= AHEAD) return "中盤までは優勢だったが終盤に崩れ";
  if (mid != null && mid <= BEHIND) return "中盤から劣勢が続き";
  if (f.cornersOpp >= 3) return `角を${f.cornersOpp}つ取られて苦しくなり`;
  if (f.margin <= -10) return "終盤に差が開き";
  return "互角の展開から一歩及ばず";
}

export function buildLightCommentary(
  kifu: string[],
  ctx: CommentaryContext,
): string {
  const f = collectFacts(kifu, ctx);
  const ph = phaseEvals(kifu, ctx);
  let middle = lightMiddle(f, ctx, ph);
  // Early self-deviation followed by a bad middlegame is worth naming
  // (temporal, not causal: the light eval cannot judge the deviation
  // move itself). Never override an early-ending narrative.
  if (
    ctx.outcome === "lose" &&
    ctx.endLabel == null &&
    !f.isXot &&
    !f.bookEnded &&
    f.deviationBy === "user" &&
    f.deviatedAt != null &&
    f.deviatedAt <= 12 &&
    ph.middle != null &&
    ph.middle <= BEHIND
  ) {
    middle = "その後苦しい展開となり";
  }
  const comeback =
    ctx.outcome === "win" && ph.middle != null && ph.middle <= BEHIND;
  return assemble(
    f,
    middle,
    endingClause(f, ctx, { comeback }),
    detailClause(f, ctx),
  );
}

// ---------------------------------------------------------------------------
// Analysis commentary (full review analysis)

const PATTERN_SHORT: Record<string, string> = {
  corner: "角献上",
  xc: "C/X打ち",
  wing: "辺の形の崩れ",
  overtake: "取りすぎ",
};

export function buildAnalysisCommentary(
  analyses: MoveAnalysis[],
  kifu: string[],
  ctx: CommentaryContext,
): string {
  const f = collectFacts(kifu, ctx);
  const summary = summarizeReview(analyses, ctx.playerColor);
  const userColor = ctx.playerColor === BLACK ? "black" : "white";
  const moveNoOf = new Map<number, number>();
  {
    let n = 0;
    for (const a of analyses) if (a.move !== "pass") moveNoOf.set(a.ply, ++n);
  }
  const mine = analyses.filter((a) => a.color === userColor && a.move !== "pass");
  const oppMoves = analyses.filter((a) => a.color !== userColor && a.move !== "pass");
  const worstMine = mine.length
    ? [...mine].sort((a, b) => b.lossDiscs - a.lossDiscs)[0]!
    : null;
  const exactMine = mine.filter((a) => a.exact);
  const exactLoss = exactMine.reduce((s, a) => s + a.lossDiscs, 0);
  const lastEval = analyses.length
    ? analyses[analyses.length - 1]!.evalAfterUserDiscs
    : null;
  const replay = replayKifu(kifu);

  const moveRef = (a: MoveAnalysis): string => {
    const boardBefore = replay.boards[a.ply - 1];
    let pattern = "";
    if (boardBefore && a.color === userColor) {
      const hits = detectPatterns(
        a,
        moveNoOf.get(a.ply) ?? a.ply,
        boardBefore,
        ctx.playerColor,
      );
      const moveNo = moveNoOf.get(a.ply) ?? a.ply;
      const short = hits
        .filter((h) => h.key === "corner" || moveNo <= 40)
        .map((h) => PATTERN_SHORT[h.key])
        .find(Boolean);
      if (short) pattern = short;
    }
    return pattern
      ? `${moveNoOf.get(a.ply) ?? a.ply}手目の${pattern}（${lossText(a.lossDiscs, a.exact)}）`
      : `${moveNoOf.get(a.ply) ?? a.ply}手目${a.move}（${lossText(a.lossDiscs, a.exact)}）`;
  };

  // Turning points, with the same guards the improvement report uses.
  const rawTp = summary.turningPoint;
  const tpMine =
    rawTp &&
    rawTp.lossDiscs >= 1.5 &&
    rawTp.evalBeforeUserDiscs >= 0 &&
    rawTp.evalAfterUserDiscs < 0 &&
    rawTp.evalBeforeUserDiscs - rawTp.evalAfterUserDiscs >= 2
      ? rawTp
      : null;
  const tpOpp =
    oppMoves
      .filter(
        (a) =>
          a.lossDiscs >= 1.5 &&
          a.evalBeforeUserDiscs < 0 &&
          a.evalAfterUserDiscs > 0 &&
          a.evalAfterUserDiscs - a.evalBeforeUserDiscs >= 2,
      )
      .sort((a, b) => b.lossDiscs - a.lossDiscs)[0] ?? null;

  const goodGame =
    summary.avgLoss < 1.2 && summary.bestRate >= 0.6 && exactLoss < 4;
  const ending = endingClause(f, ctx, {
    goodGame: goodGame && ctx.outcome === "win",
  });
  const comebackEnding = endingClause(f, ctx, {
    goodGame: goodGame && ctx.outcome === "win",
    comeback: true,
  });
  const earlyEnd = ctx.endLabel != null;

  if (ctx.outcome === "unfinished") {
    const middle =
      f.totalMoves === 0
        ? ""
        : lastEval != null && lastEval >= 3
        ? "現局面は優勢の形勢にあり"
        : lastEval != null && lastEval <= -3
          ? "現局面は劣勢の形勢にあり"
          : "現局面は互角に近い形勢にあり";
    return assemble(f, middle, ending, detailClause(f, ctx));
  }

  if (earlyEnd && ctx.outcome === "win") {
    const middle =
      f.totalMoves === 0
        ? ""
        : lastEval != null && lastEval <= -3
        ? "劣勢の形勢だったが"
        : lastEval != null && lastEval >= 3
          ? "優位な形勢で"
           : "互角の形勢で";
    return assemble(f, middle, ending, detailClause(f, ctx));
  }
  if (earlyEnd && ctx.outcome === "lose") {
    if (ctx.endLabel !== "投了" && lastEval != null && lastEval >= 2) {
      return assemble(
        f,
        lastEval >= 4 ? "優勢な形勢だったが" : "やや優勢な形勢だったが",
        ending,
        detailClause(f, ctx),
      );
    }
    if (
      worstMine &&
      worstMine.lossDiscs >= 6 &&
      lastEval != null &&
      lastEval <= -2
    ) {
      return assemble(f, `${moveRef(worstMine)}で崩れ`, ending);
    }
    const middle =
      lastEval != null && lastEval <= -3 ? "劣勢が続き"  : "互角の形勢で";
    return assemble(f, middle, ending, detailClause(f, ctx));
  }

  if (ctx.outcome === "draw") {
    const exactEvals = exactMine.map((a) => a.evalBeforeUserDiscs);
    const maxExact = exactEvals.length ? Math.max(...exactEvals) : 0;
    const minExact = exactEvals.length ? Math.min(...exactEvals) : 0;
    const allEvals = analyses.map((a) => a.evalBeforeUserDiscs);
    const swung =
      allEvals.length > 0 &&
      (Math.max(...allEvals) >= 4 || Math.min(...allEvals) <= -4);
    const middle =
      maxExact >= 4 && exactLoss >= 2
        ? "終盤は優勢だったが勝ち切れず"
        : minExact <= -4
          ? "終盤の劣勢から追いつき"
          : swung
            ? "形勢が揺れる展開で"
            : "最後まで互角に近い展開で";
    return assemble(f, middle, ending, detailClause(f, ctx));
  }

  if (ctx.outcome === "lose") {
    if (tpMine) {
      return assemble(
        f,
        tpMine.evalBeforeUserDiscs >= 1
          ? `${moveRef(tpMine)}で形勢を逆転され`
          : `${moveRef(tpMine)}で形勢を悪くし`,
        ending,
        detailClause(f, ctx),
      );
    }
    if (
      exactLoss >= 4 &&
      exactMine.length > 0 &&
      (exactMine[0]?.evalBeforeUserDiscs ?? -99) >= -2
    ) {
      return assemble(f, `終盤の詰めで${Math.round(exactLoss)}石取りこぼし`, ending);
    }
    if (worstMine && worstMine.lossDiscs >= 6) {
      return assemble(f, `${moveRef(worstMine)}が響き`, ending);
    }
    if (
      summary.avgLoss < 1.3 &&
      (worstMine?.lossDiscs ?? 0) < 3 &&
      f.margin >= -6
    ) {
      return assemble(f, "大きな悪手なく互角に戦ったが一歩及ばず", ending);
    }
    const phases = [
      ["序盤", summary.phaseLoss.opening],
      ["中盤", summary.phaseLoss.middlegame],
      ["終盤", summary.phaseLoss.endgame],
    ] as const;
    const worstPhase = [...phases].sort((a, b) => b[1] - a[1])[0]!;
    if (worstPhase[1] >= 6) {
      return assemble(f, `${worstPhase[0]}に損が重なって崩れ`, ending);
    }
    return assemble(f, "少しずつ差が開き", ending);
  }

  // win by score
  if (tpOpp) {
    // 逃さず only when the next own move actually kept the advantage;
    // 逆転 only when clearly behind before the opponent's mistake.
    const nextMine = mine.find((a) => a.ply > tpOpp.ply);
    const kept = !nextMine || nextMine.lossDiscs < 1.5;
    const ref = `${moveNoOf.get(tpOpp.ply) ?? tpOpp.ply}手目の相手の悪手（${lossText(tpOpp.lossDiscs, tpOpp.exact)}）`;
    return assemble(
      f,
      tpOpp.evalBeforeUserDiscs <= -1
        ? kept
          ? `${ref}を逃さず逆転し`
          : `${ref}で形勢が傾き`
        : kept
          ? `${ref}を逃さず優位に立ち`
          : `${ref}で優位に立ち`,
      comebackEnding,
      detailClause(f, ctx),
    );
  }
  if (tpMine) {
    return assemble(
      f,
      tpMine.evalBeforeUserDiscs >= 1
        ? `${moveNoOf.get(tpMine.ply) ?? tpMine.ply}手目で一度逆転されたが盛り返し`
        : `${moveNoOf.get(tpMine.ply) ?? tpMine.ply}手目で形勢を悪くしたが盛り返し`,
      comebackEnding,
      detailClause(f, ctx),
    );
  }
  if (exactLoss >= 4) {
    return assemble(f, `終盤に${Math.round(exactLoss)}石取りこぼしながらも`, ending, detailClause(f, ctx));
  }
  if (goodGame && exactMine.length >= 3) {
    return assemble(f, "終盤の詰めも正確に指し切り", ending);
  }
  if (goodGame) {
    return assemble(f, "大きな悪手なく指し切り", ending);
  }
  if (f.cornersMine >= 3) {
    return assemble(f, `角を${f.cornersMine}つ確保して主導権を握り`, ending);
  }
  if (summary.avgLoss < 1.5) {
    return assemble(f, "大きな悪手なく優位を保ち", ending);
  }
  return assemble(f, "互角の展開から抜け出し", ending);
}
