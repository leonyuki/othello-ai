// Why-is-this-move-good/bad explanations for the post-game review.
// Every sentence is derived from computed feature changes (corners, stable
// discs, mobility, frontier, X/C danger, parity, ...) and the principal
// variation — never invented. When the features show no clear difference,
// the explanation says so instead of fabricating a reason.

import {
  BLACK,
  applyMove,
  countStones,
  legalMoves,
  opponent,
  squareName,
  type Color,
} from "./othello";

const CORNERS = [0, 7, 56, 63];
const CORNER_INFO = [
  { corner: 0, x: 9, c: [1, 8], cNext: [2, 16] },
  { corner: 7, x: 14, c: [6, 15], cNext: [5, 23] },
  { corner: 56, x: 49, c: [48, 57], cNext: [40, 58] },
  { corner: 63, x: 54, c: [55, 62], cNext: [47, 61] },
];
const EDGES = [
  { corners: [0, 7], cs: [1, 6], mid: [2, 3, 4, 5] },
  { corners: [56, 63], cs: [57, 62], mid: [58, 59, 60, 61] },
  { corners: [0, 56], cs: [8, 48], mid: [16, 24, 32, 40] },
  { corners: [7, 63], cs: [15, 55], mid: [23, 31, 39, 47] },
];
const DIRS = [
  [-1, -1], [0, -1], [1, -1],
  [-1, 0], [1, 0],
  [-1, 1], [0, 1], [1, 1],
] as const;
const AXES = [[1, 0], [0, 1], [1, 1], [1, -1]] as const;

const row = (sq: number) => Math.floor(sq / 8);
const col = (sq: number) => sq % 8;
const inside = (r: number, c: number) => r >= 0 && r < 8 && c >= 0 && c < 8;

/** Discs that can never flip (fixpoint propagation from occupied corners). */
export function stableCount(board: ArrayLike<number>, color: Color): number {
  const stable = new Set<number>();
  for (const sq of CORNERS) if (board[sq] === color) stable.add(sq);
  if (stable.size === 0) return 0;
  let changed = true;
  while (changed) {
    changed = false;
    for (let sq = 0; sq < 64; sq++) {
      if (board[sq] !== color || stable.has(sq)) continue;
      const r = row(sq);
      const c = col(sq);
      const ok = AXES.every(([dc, dr]) => {
        // An axis is safe when one side is the board edge or a stable disc:
        // flipping along it would need a bracketing disc beyond both sides.
        const side = (s: number) => {
          const nr = r + dr * s;
          const nc = c + dc * s;
          if (!inside(nr, nc)) return true;
          return stable.has(nr * 8 + nc);
        };
        return side(1) || side(-1);
      });
      if (ok) {
        stable.add(sq);
        changed = true;
      }
    }
  }
  return stable.size;
}

function frontierCount(board: ArrayLike<number>, color: Color): number {
  let n = 0;
  for (let sq = 0; sq < 64; sq++) {
    if (board[sq] !== color) continue;
    const r = row(sq);
    const c = col(sq);
    if (DIRS.some(([dc, dr]) => inside(r + dr, c + dc) && board[(r + dr) * 8 + c + dc] === 0)) n++;
  }
  return n;
}

/** Empty squares next to `color`'s discs (potential mobility of the opponent). */
function potentialOf(board: ArrayLike<number>, color: Color): number {
  const seen = new Set<number>();
  for (let sq = 0; sq < 64; sq++) {
    if (board[sq] !== color) continue;
    const r = row(sq);
    const c = col(sq);
    for (const [dc, dr] of DIRS) {
      const nr = r + dr;
      const nc = c + dc;
      if (inside(nr, nc) && board[nr * 8 + nc] === 0) seen.add(nr * 8 + nc);
    }
  }
  return seen.size;
}

function oddEmptyRegions(board: ArrayLike<number>): number {
  const seen = new Array<boolean>(64).fill(false);
  let odd = 0;
  for (let sq = 0; sq < 64; sq++) {
    if (board[sq] !== 0 || seen[sq]) continue;
    let size = 0;
    const stack = [sq];
    seen[sq] = true;
    while (stack.length) {
      const cur = stack.pop()!;
      size++;
      const r = row(cur);
      const c = col(cur);
      for (const [dc, dr] of DIRS) {
        const nr = r + dr;
        const nc = c + dc;
        if (inside(nr, nc) && board[nr * 8 + nc] === 0 && !seen[nr * 8 + nc]) {
          seen[nr * 8 + nc] = true;
          stack.push(nr * 8 + nc);
        }
      }
    }
    if (size % 2 === 1) odd++;
  }
  return odd;
}

interface Features {
  empties: number;
  discDiff: number;
  myMob: number;
  oppMob: number;
  myStable: number;
  oppStable: number;
  myFrontier: number;
  oppFrontier: number;
  myPotential: number;
  oppPotential: number;
  oppCornerMoves: number[];
  oddRegions: number;
  /** Edges where I hold both C squares, opponent the middle, corners empty. */
  myWings: number;
  oppWings: number;
}

function features(board: Int8Array, me: Color): Features {
  const opp = opponent(me);
  const counts = countStones(board);
  const myDiscs = me === BLACK ? counts.black : counts.white;
  const oppDiscs = me === BLACK ? counts.white : counts.black;
  const wing = (color: Color, other: Color) =>
    EDGES.filter(
      (e) =>
        e.corners.every((sq) => board[sq] === 0) &&
        e.cs.every((sq) => board[sq] === color) &&
        e.mid.every((sq) => board[sq] === other),
    ).length;
  return {
    empties: counts.empty,
    discDiff: myDiscs - oppDiscs,
    myMob: legalMoves(board, me).length,
    oppMob: legalMoves(board, opp).length,
    myStable: stableCount(board, me),
    oppStable: stableCount(board, opp),
    myFrontier: frontierCount(board, me),
    oppFrontier: frontierCount(board, opp),
    myPotential: potentialOf(board, opp),
    oppPotential: potentialOf(board, me),
    oppCornerMoves: legalMoves(board, opp).filter((sq) => CORNERS.includes(sq)),
    oddRegions: oddEmptyRegions(board),
    myWings: wing(me, opp),
    oppWings: wing(opp, me),
  };
}

export interface ExplainArgs {
  /** Position before the move. */
  board: number[];
  color: Color;
  sq: number;
  /** This move's value, mover's perspective, in discs. */
  scoreDiscs: number;
  bestScoreDiscs: number;
  bestSq: number | null;
  exact: boolean;
  /** This move's principal variation (squares, -1 = pass), if computed. */
  pv?: number[];
  isBookMove?: boolean;
  isDeviation?: boolean;
}

function fmt(v: number, exact: boolean): string {
  const r = exact ? Math.round(v) : Math.round(v * 10) / 10;
  if (r === 0) return "0";
  const s = exact ? String(r) : r.toFixed(1);
  return r > 0 ? `+${s}` : s;
}

/**
 * Ranked reasons (most important first, at most 4) for why `sq` is good or
 * bad in this position. Positive and negative facts are both reported as
 * computed; the header (最善/悪手 etc.) is the caller's job.
 */
export function explainMove(args: ExplainArgs): string[] {
  const { color, sq, scoreDiscs, bestScoreDiscs, bestSq, exact } = args;
  const board = Int8Array.from(args.board);
  const opp = opponent(color);
  const before = features(board, color);
  const { board: afterBoard, flipped } = applyMove(board, sq, color);
  const after = features(afterBoard, color);
  const loss = Math.max(0, bestScoreDiscs - scoreDiscs);
  const isBest = loss < 0.05;
  // For a clearly bad move, purely positive minor merits (parity, frontier)
  // would mislead; the explanation focuses on what went wrong.
  const bad = loss >= 3;

  // Best-move position for comparison (mobility etc. the best move achieves).
  let bestAfter: Features | null = null;
  if (bestSq != null && bestSq !== sq && legalMoves(board, color).includes(bestSq)) {
    bestAfter = features(applyMove(board, bestSq, color).board, color);
  }

  const reasons: Array<{ p: number; text: string }> = [];
  const add = (p: number, text: string) => reasons.push({ p, text });

  if (args.isDeviation) add(96, "ここで定石から外れた手です");
  else if (args.isBookMove && !bad) add(60, "定石通りの手です");

  // Corners.
  if (CORNERS.includes(sq)) {
    add(100, `角${squareName(sq)}を確保し、確定石が${before.myStable}→${after.myStable}個になります`);
  } else if (after.oppCornerMoves.length > 0) {
    for (const corner of after.oppCornerMoves) {
      const oppStableAfter = stableCount(applyMove(afterBoard, corner, opp).board, opp);
      const unavoidable = bestAfter?.oppCornerMoves.includes(corner);
      add(
        98,
        unavoidable
          ? `角${squareName(corner)}は避けられず、相手に取られます（相手の確定石が${after.oppStable}→${oppStableAfter}個に）`
          : `相手に角${squareName(corner)}を取られます（次手で相手の確定石が${after.oppStable}→${oppStableAfter}個に）`,
      );
    }
  }
  // Corner appearing later in the principal variation.
  if (args.pv && args.pv.length > 1) {
    for (let i = 1; i < args.pv.length; i++) {
      const pvSq = args.pv[i]!;
      if (!CORNERS.includes(pvSq)) continue;
      // Whose move is pv[i]? Passes (-1) flip the side without a stone.
      let side: Color = color;
      for (let j = 0; j < i; j++) side = opponent(side);
      if (side === color && !CORNERS.includes(sq) && !bad) {
        add(88, `読み筋では${i}手先に角${squareName(pvSq)}を確保できます`);
      } else if (side === opp && after.oppCornerMoves.length === 0 && loss >= 0.5) {
        add(87, `読み筋では${i}手先に相手に角${squareName(pvSq)}を取られます`);
      }
      break;
    }
  }

  // X / C danger while the corner is empty.
  for (const info of CORNER_INFO) {
    if (board[info.corner] !== 0) continue;
    if (sq === info.x) {
      add(85, `X打ち（角${squareName(info.corner)}の斜め隣）で、角を相手に渡しやすい形になります`);
    } else if (info.c.includes(sq)) {
      const idx = info.c.indexOf(sq);
      const supported =
        afterBoard[info.cNext[idx]!] === color &&
        !after.oppCornerMoves.includes(info.corner) &&
        !bad;
      add(
        supported ? 45 : 80,
        supported
          ? `C打ち（角${squareName(info.corner)}の隣）ですが、辺の形が整っており危険は小さめです`
          : `C打ち（角${squareName(info.corner)}の隣）で、角を相手に渡す危険があります`,
      );
    }
  }

  // Pass.
  if (after.oppMob === 0 && after.empties > 0 && after.myMob > 0) {
    add(90, "相手に合法手がなく、パスを強いて連続で打てます");
  }

  // Stable discs (skip when the corner sentence already covered it).
  if (!CORNERS.includes(sq) && after.myStable - before.myStable >= 2) {
    add(72, `確定石が${before.myStable}→${after.myStable}個に増えます`);
  }

  // Mobility.
  if (bestAfter && after.oppMob - bestAfter.oppMob >= 3 && after.empties > 8) {
    add(
      68,
      `相手の合法手が${after.oppMob}手残ります（最善手${squareName(bestSq!)}なら${bestAfter.oppMob}手に制限できます）`,
    );
  } else if (loss < 1.5 && after.oppMob <= 3 && after.oppMob > 0 && after.empties > 12) {
    add(66, `相手の合法手を${after.oppMob}手に制限し、打ち回しを窮屈にします`);
  }
  if (bestAfter && bestAfter.myMob - after.myMob >= 4 && after.myMob <= 5 && after.empties > 12) {
    add(58, `自分の着手可能箇所が${after.myMob}か所と少なく、選択肢が狭くなります（最善手なら${bestAfter.myMob}か所）`);
  }

  // Wing shape on an edge.
  if (after.myWings > before.myWings) {
    add(64, "辺の両端のCマスを占め中央が相手の形になり、角を取られやすい形です");
  } else if (!bad && after.oppWings > before.oppWings) {
    add(63, "相手の辺が両端Cマス・中央自分の形になり、角を取りやすい形です");
  }

  // Frontier / potential mobility.
  const frontierDelta = after.myFrontier - before.myFrontier;
  if (frontierDelta >= 4 && after.empties > 16) {
    add(56, `フロンティア石（空きに接する石）が${before.myFrontier}→${after.myFrontier}個に増え、相手に打たれやすくなります`);
  } else if (!bad && frontierDelta <= -4 && after.empties > 16) {
    add(55, `フロンティア石が${before.myFrontier}→${after.myFrontier}個に減り、相手に打たれにくい形です`);
  }
  if (bestAfter && after.oppPotential - bestAfter.oppPotential >= 5 && after.empties > 16) {
    add(50, `相手の潜在的な着手箇所が最善手より${after.oppPotential - bestAfter.oppPotential}か所多くなります`);
  }

  // Disc count: taking many discs midgame, or the endgame count itself.
  if (!isBest && after.empties > 20 && flipped.length >= 6) {
    add(48, `中盤に${flipped.length}枚も返して石を取りすぎる手です（石数より形が大事な局面）`);
  }
  // Only cite the disc count when it agrees with the evaluation; a move
  // can be ahead on discs yet losing (and vice versa) in the endgame.
  if (
    after.empties <= 12 &&
    Math.abs(after.discDiff) >= 6 &&
    Math.sign(after.discDiff) === Math.sign(scoreDiscs) &&
    !bad
  ) {
    add(52, `終盤の石数で${fmt(after.discDiff, true)}石の差がつきます`);
  }

  // Parity in the endgame approach (side to move is the opponent now).
  // Local parity: leaving more odd-sized empty regions than the best move
  // does is unfavourable; eliminating the last odd region is favourable.
  // (oddRegions % 2 alone only reflects the empty count, not the move.)
  if (!exact && after.empties >= 4 && after.empties <= 14 && after.oppMob > 0) {
    if (!bad && after.oddRegions === 0 && before.oddRegions > 0) {
      add(44, "奇数マスの空き領域を消し、終盤のパリティが有利な形です");
    } else if (bestAfter && after.oddRegions - bestAfter.oddRegions >= 2) {
      add(
        44,
        `奇数マスの空き領域が${after.oddRegions}個残り、パリティが不利です（最善手なら${bestAfter.oddRegions}個）`,
      );
    }
  }

  reasons.sort((a, b) => b.p - a.p);
  const strong0 = reasons.some((r) => r.p >= 55);
  const top = reasons.slice(0, strong0 ? 3 : 2).map((r) => r.text);

  // Honest fallback + evaluation backing from the search itself.
  const strong = reasons.some((r) => r.p >= 55);
  if (!strong) {
    top.push(
      exact
        ? "形の面で目立った差はなく、差は終盤の読み切り（完全読み）で生じています"
        : isBest
          ? "形の面で目立った差はなく、読みの先の形勢で最善と評価されています"
          : "形の面で目立った差はなく、評価差は主に読みの先の形勢によるものです",
    );
  }
  top.push(
    exact
      ? `完全読みでは最終石差${fmt(scoreDiscs, true)}石${isBest ? "（最善）" : `（最善より約${Math.round(loss)}石損）`}`
      : `読み筋の先では約${fmt(scoreDiscs, false)}石と推定されます${isBest ? "（最善）" : `（最善より約${loss.toFixed(1)}石損）`}`,
  );
  return top.slice(0, 4);
}
