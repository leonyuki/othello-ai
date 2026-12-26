// Post-game improvement report (改善ポイント) in prose form.
//
// Every number and claim here is derived from the whole-game analysis
// (MoveAnalysis[]), the joseki book status, and computed board features
// (corner gifts, X/C squares, mobility, wings, frontier, parity of empty
// regions). Nothing is invented: a theme is only mentioned when the data
// shows it, and a good game is reported as a good game instead of hunting
// for faults. Losses before the endgame are estimates; losses in the
// exact-solve range (<=16 empties, flagged `exact`) are exact, and the
// text keeps that distinction visible.

import { summarizeReview, type MoveAnalysis} from "./analysis";
import { stableCount} from "./explain";
import { josekiStatus, nextBookMoves, parseSquare} from "./joseki";
import {
BLACK,
WHITE,
applyMove,
countStones,
legalMoves,
levelDisplayName,
opponent,
squareName,
type Color,
} from "./othello";

export interface ReportJump {
/** Position ply to jump to (the position before the move in question). */
targetPly: number;
label: string;
}

export interface ReportItem {
text: string;
jump?: ReportJump;
}

export interface ReportSection {
heading: string;
paragraphs: string[];
/** Numbered items (used for the priority list). */
items?: ReportItem[];
jumps: ReportJump[];
}

export interface ImprovementReport {
sections: ReportSection[];
plainText: string;
}

export interface PastGameAnalysis {
kifu: string[];
playerColor: Color;
analyses: MoveAnalysis[];
}

export type PastState =
| { status: "loading"}
| { status: "error"}
/** Human-vs-human game: not comparable with the user's own record. */
| { status: "excluded"}
| { status: "ready"; games: PastGameAnalysis[]};

export interface ReportArgs {
analyses: MoveAnalysis[];
playerColor: Color;
kifu: string[];
/** Replay boards; boards[i] is the position before kifu entry i+1. */
boards: number[][];
resultLabel?: string;
level?: number;
/** Imported partial kifu: not finished, but also not a resignation. */
unfinished?: boolean;
past: PastState;
/** Recorded result, when known: a resignation or timeout cannot be derived
 *  from the board, and the opponent may be the one who resigned. */
outcome?: "win" | "lose" | "draw";
/** Human-vs-human game: name the sides 黒/白 instead of あなた/AI. */
pvp?: boolean;
}

// ---------------------------------------------------------------------------
// Small helpers

const f1 = (v: number) => v.toFixed(1);
const signed = (v: number) => `${v > 0? "+": ""}${f1(v)}`;
const pct = (v: number) => `${Math.round(v * 100)}%`;

type PhaseKey = "opening" | "middlegame" | "endgame";
const PHASE_LABEL: Record<PhaseKey, string> = {
opening: "序盤（1〜20手）",
middlegame: "中盤（21〜40手）",
endgame: "終盤（41手以降）",
};
function phaseOf(moveNo: number): PhaseKey {
if (moveNo <= 20) return "opening";
if (moveNo <= 40) return "middlegame";
return "endgame";
}

interface PhaseStat {
moves: number;
loss: number;
avg: number;
best: number;
worst: MoveAnalysis | null;
}

const CORNERS = [0, 7, 56, 63];
const CORNER_INFO = [
{ corner: 0, x: 9, c: [1, 8]},
{ corner: 7, x: 14, c: [6, 15]},
{ corner: 56, x: 49, c: [48, 57]},
{ corner: 63, x: 54, c: [55, 62]},
];
const EDGES = [
{ corners: [0, 7], cs: [1, 6], mid: [2, 3, 4, 5]},
{ corners: [56, 63], cs: [57, 62], mid: [58, 59, 60, 61]},
{ corners: [0, 56], cs: [8, 48], mid: [16, 24, 32, 40]},
{ corners: [7, 63], cs: [15, 55], mid: [23, 31, 39, 47]},
];
const DIRS = [
[-1, -1], [0, -1], [1, -1],
[-1, 0], [1, 0],
[-1, 1], [0, 1], [1, 1],
] as const;
const rowOf = (sq: number) => Math.floor(sq / 8);
const colOf = (sq: number) => sq % 8;
const inside = (r: number, c: number) => r >= 0 && r < 8 && c >= 0 && c < 8;

function frontierCount(board: ArrayLike<number>, color: Color): number {
let n = 0;
for (let sq = 0; sq < 64; sq++) {
if (board[sq]!== color) continue;
const r = rowOf(sq);
const c = colOf(sq);
if (DIRS.some(([dc, dr]) => inside(r + dr, c + dc) && board[(r + dr) * 8 + c + dc] === 0)) n++;
}
return n;
}

/** Number of empty regions (8-connected) with an odd number of squares. */
function oddEmptyRegions(board: ArrayLike<number>): number {
const seen = new Array<boolean>(64).fill(false);
let odd = 0;
for (let sq = 0; sq < 64; sq++) {
if (board[sq]!== 0 || seen[sq]) continue;
let size = 0;
const stack = [sq];
seen[sq] = true;
while (stack.length) {
const cur = stack.pop()!;
size++;
const r = rowOf(cur);
const c = colOf(cur);
for (const [dc, dr] of DIRS) {
const nr = r + dr;
const nc = c + dc;
if (inside(nr, nc) && board[nr * 8 + nc] === 0 &&!seen[nr * 8 + nc]) {
seen[nr * 8 + nc] = true;
stack.push(nr * 8 + nc);
}
}
}
if (size % 2 === 1) odd++;
}
return odd;
}

function wingCount(board: ArrayLike<number>, color: Color): number {
const other = opponent(color);
return EDGES.filter(
(e) =>
e.corners.every((sq) => board[sq] === 0) &&
e.cs.every((sq) => board[sq] === color) &&
e.mid.every((sq) => board[sq] === other),
).length;
}

// ---------------------------------------------------------------------------
// Mistake patterns

export type PatternKey = "corner" | "xc" | "mobility" | "wing" | "frontier" | "overtake" | "parity";

export const PATTERN_LABEL: Record<PatternKey, string> = {
corner: "角の献上",
xc: "C/X打ち",
mobility: "相手の着手数（モビリティ）の管理",
wing: "辺の形（両端のCマス）",
frontier: "フロンティア石の増加",
overtake: "中盤の取りすぎ",
parity: "偶数理論（空き領域の偶奇）",
};

export interface PatternHit {
key: PatternKey;
analysis: MoveAnalysis;
moveNo: number;
detail: string;
}

export function detectPatterns(
a: MoveAnalysis,
moveNo: number,
boardBefore: number[],
playerColor: Color,
minLoss = 1.5,
): PatternHit[] {
const hits: PatternHit[] = [];
if (a.move === "pass" || a.lossDiscs < minLoss) return hits;
const board = Int8Array.from(boardBefore);
const sq = parseSquare(a.move);
if (sq < 0 ||!legalMoves(board, playerColor).includes(sq)) return hits;
const opp = opponent(playerColor);
const { board: after, flipped} = applyMove(board, sq, playerColor);
const emptiesAfter = countStones(after).empty;
const bestSq = a.bestMove? parseSquare(a.bestMove): -1;
const bestResult =
bestSq >= 0 && bestSq!== sq && legalMoves(board, playerColor).includes(bestSq)
? applyMove(board, bestSq, playerColor)
: null;
const bestAfter = bestResult?.board ?? null;

// Corner gift (only when the best move would not have given it away too).
const oppCorners = legalMoves(after, opp).filter((s) => CORNERS.includes(s));
const bestOppCorners = bestAfter
? legalMoves(bestAfter, opp).filter((s) => CORNERS.includes(s))
: [];
for (const corner of oppCorners) {
if (!bestOppCorners.includes(corner)) {
const oppStable = stableCount(applyMove(after, corner, opp).board, opp);
hits.push({
key: "corner",
analysis: a,
moveNo,
detail: `相手に角${squareName(corner)}を取られ、相手の確定石が${oppStable}個まで増える形になりました`,
});
}
}

// X / C square while its corner is empty (skip when it already gave the
// corner away — that is counted as 角の献上 above).
if (hits.length === 0) {
for (const info of CORNER_INFO) {
if (board[info.corner]!== 0) continue;
if (sq === info.x) {
hits.push({
key: "xc",
analysis: a,
moveNo,
detail: `X打ち（角${squareName(info.corner)}の斜め隣）で、角を相手に渡しやすい形になりました`,
});
} else if (info.c.includes(sq)) {
hits.push({
key: "xc",
analysis: a,
moveNo,
detail: `C打ち（角${squareName(info.corner)}の隣）で、角を相手に渡す危険のある形になりました`,
});
}
}
}

// Mobility: the opponent keeps far more moves than after the best move.
if (bestAfter && emptiesAfter > 8) {
const oppMob = legalMoves(after, opp).length;
const bestOppMob = legalMoves(bestAfter, opp).length;
if (oppMob - bestOppMob >= 3) {
hits.push({
key: "mobility",
analysis: a,
moveNo,
detail: `相手の合法手が${oppMob}手残りました（最善手${a.bestMove}なら${bestOppMob}手に制限できました）`,
});
}
}

// Wing shape created on an edge.
if (wingCount(after, playerColor) > wingCount(board, playerColor)) {
hits.push({
key: "wing",
analysis: a,
moveNo,
detail: "辺の両端のCマスを占め中央が相手の形になり、角を取られやすい形になりました",
});
}

// Frontier discs ballooning in the middlegame.
const frontierDelta = frontierCount(after, playerColor) - frontierCount(board, playerColor);
const frontierVsBest = bestAfter ? frontierCount(after, playerColor) - frontierCount(bestAfter, playerColor) : frontierDelta;
if (frontierDelta >= 4 && frontierVsBest >= 3 && emptiesAfter > 16) {
hits.push({
key: "frontier",
analysis: a,
moveNo,
detail: `フロンティア石（空きに接する石）が${frontierCount(board, playerColor)}個から${frontierCount(after, playerColor)}個に増え、相手に打たれやすくなりました`,
});
}

// Taking far too many discs while the shape still matters.
if (emptiesAfter > 20 && flipped.length >= 6 && flipped.length - (bestResult?.flipped.length ?? 0) >= 3) {
hits.push({
key: "overtake",
analysis: a,
moveNo,
detail: `${moveNo <= 20 ? "序盤" : "中盤"}に${flipped.length}枚も返して石を取りすぎました（この局面は石数より形が大事でした）`,
});
}

// Parity: leaving at least two more odd-sized empty regions than the best
// move does, once the board is filling up (empties <= 20 after the move).
if (bestAfter && emptiesAfter >= 3 && emptiesAfter <= 20) {
const odd = oddEmptyRegions(after);
const bestOdd = oddEmptyRegions(bestAfter);
if (odd - bestOdd >= 2) {
hits.push({
key: "parity",
analysis: a,
moveNo,
detail: `空き${emptiesAfter}マスの局面で奇数マスの空き領域が${odd}個残りました（最善手${a.bestMove}なら${bestOdd}個でした）。偶数理論の観点では、奇数領域を多く残すとその領域の最後の1手を相手に取られやすく、終盤の主導権を失いやすくなります`,
});
}
}

return hits;
}

// ---------------------------------------------------------------------------
// Report construction

export function buildImprovementReport(args: ReportArgs): ImprovementReport {
const { analyses, playerColor, kifu, boards} = args;
const userColor = playerColor === BLACK? "black": "white";
const me = args.pvp ? (playerColor === BLACK ? "黒" : "白") : "あなた";
const opp = args.pvp ? (playerColor === BLACK ? "白" : "黒") : "AI";
const summary = summarizeReview(analyses, playerColor);

const moveNoOf = new Map<number, number>();
{
let n = 0;
for (const a of analyses) if (a.move!== "pass") moveNoOf.set(a.ply, ++n);
}
const mine = analyses.filter((a) => a.color === userColor && a.move!== "pass");
const aiMoves = analyses.filter((a) => a.color!== userColor && a.move!== "pass");
const aiLoss = aiMoves.reduce((s, a) => s + a.lossDiscs, 0);
const playedSquares = kifu.filter((k) => k!== "pass").map(parseSquare);
const totalPlayed = playedSquares.length;

const finalBoard = Int8Array.from(boards[boards.length - 1]?? []);
const finalCounts = countStones(finalBoard);
const gameOver =
finalBoard.length === 64 &&
legalMoves(finalBoard, BLACK).length === 0 &&
legalMoves(finalBoard, WHITE).length === 0;
const unfinished = !gameOver && args.unfinished === true;
const resigned =!gameOver && !unfinished;
const myFinal = playerColor === BLACK? finalCounts.black: finalCounts.white;
const aiFinal = playerColor === BLACK? finalCounts.white: finalCounts.black;
const outcome: "win" | "lose" | "draw" = !unfinished && args.outcome
? args.outcome
: resigned
? "lose"
: myFinal > aiFinal
? "win"
: myFinal < aiFinal
? "lose"
: "draw";
const resultText =
args.resultLabel??
(unfinished
? `途中棋譜（${totalPlayed}手目まで）`
: resigned
? `投了（${totalPlayed}手目まで）`
: outcome === "win"
? `${me}の勝ち ${myFinal}-${aiFinal}`
: outcome === "lose"
? `${opp}の勝ち ${aiFinal}-${myFinal}`
: `引き分け ${myFinal}-${aiFinal}`);

// Phase statistics (user moves).
const phaseStats = {} as Record<PhaseKey, PhaseStat>;
for (const key of ["opening", "middlegame", "endgame"] as PhaseKey[]) {
const rows = mine.filter((a) => phaseOf(moveNoOf.get(a.ply)?? a.ply) === key);
const loss = rows.reduce((s, a) => s + a.lossDiscs, 0);
phaseStats[key] = {
moves: rows.length,
loss,
avg: rows.length? loss / rows.length: 0,
best: rows.filter((a) => a.lossDiscs < 0.5).length,
worst: rows.length? [...rows].sort((x, y) => y.lossDiscs - x.lossDiscs)[0]!: null,
};
}

// Exact-solve range (<=16 empties) statistics.
const exactMine = mine.filter((a) => a.exact);
const exactLoss = exactMine.reduce((s, a) => s + a.lossDiscs, 0);
const exactWorst = exactMine.length
? [...exactMine].sort((x, y) => y.lossDiscs - x.lossDiscs)[0]!
: null;
const lastUserMoves = mine.slice(-3);
const lastLoss = lastUserMoves.reduce((s, a) => s + a.lossDiscs, 0);

// Joseki.
const joseki = josekiStatus(playedSquares);
let deviationEntryPly: number | null = null;
if (joseki.deviatedAt) {
let played = 0;
for (let i = 0; i < kifu.length; i++) {
if (kifu[i]!== "pass") played++;
if (played === joseki.deviatedAt) {
deviationEntryPly = i + 1;
break;
}
}
}
const deviationAnalysis =
deviationEntryPly!= null? analyses.find((a) => a.ply === deviationEntryPly): undefined;
const deviationByUser = deviationAnalysis?.color === userColor;
const bookMovesAtDeviation =
joseki.deviatedAt!= null
? josekiStatus(playedSquares.slice(0, joseki.deviatedAt - 1)).nextBookMoves
: [];
// When no book move existed at the exit point, the book line simply ended
// (e.g. a 5-move named joseki with no recorded continuation): nobody
// "deviated", and it must not be reported as a mistake.
const bookEnded = joseki.deviatedAt!= null && bookMovesAtDeviation.length === 0;

// Patterns across the user's questionable-or-worse moves.
const allHits: PatternHit[] = [];
for (const a of mine) {
const boardBefore = boards[a.ply - 1];
if (boardBefore) allHits.push(...detectPatterns(a, moveNoOf.get(a.ply)?? a.ply, boardBefore, playerColor));
}
const patternAgg = new Map<PatternKey, { hits: PatternHit[]; loss: number}>();
for (const hit of allHits) {
const agg = patternAgg.get(hit.key)?? { hits: [], loss: 0};
if (!agg.hits.some((h) => h.analysis.ply === hit.analysis.ply)) {
agg.hits.push(hit);
agg.loss += hit.analysis.lossDiscs;
}
patternAgg.set(hit.key, agg);
}

const jumpToMove = (a: MoveAnalysis, label?: string): ReportJump => ({
targetPly: a.ply - 1,
label: label?? `${moveNoOf.get(a.ply)?? a.ply}手目 ${a.move} の局面へ`,
});
const moveRef = (a: MoveAnalysis) =>
`${moveNoOf.get(a.ply)?? a.ply}手目 ${a.move}（約${f1(a.lossDiscs)}石損、最善は ${a.bestMove?? "—"}${a.exact? "、完全読み": "、推定"}）`;

const sections: ReportSection[] = [];

// ---- 1. 総評 -------------------------------------------------------------
{
const paras: string[] = [];
const goodGame = summary.avgLoss < 1.2 && summary.bestRate >= 0.6 && exactLoss < 4;
let lead = `結果は「${resultText}」${args.level? `（${levelDisplayName(args.level)}）`: ""}でした。`;
if (unfinished) {
lead += `途中棋譜のため、このレポートは${totalPlayed}手目までの解析に基づきます（結果は未確定です）。`;
} else if (resigned) {
lead += `投了したため、このレポートは${totalPlayed}手目までの解析に基づきます。`;
}
lead += `${me}の手は${summary.userMoves}手で、総石損は約${f1(summary.totalLoss)}石（平均${summary.avgLoss.toFixed(2)}石/手）、最善手率は${pct(summary.bestRate)}でした。`;
lead +=
exactMine.length > 0
? `石損のうち中盤以前は推定値ですが、空き16マス以下の完全読み範囲では約${f1(exactLoss)}石の損が正確に分かっています。`
: `完全読み範囲（空き16マス以下）までは進んでいないため、石損はすべて推定値です。`;
paras.push(lead);

// Turning point / how the game was decided.
const rawTp = summary.turningPoint;
const tp = rawTp && rawTp.lossDiscs >= 1.5 && rawTp.evalBeforeUserDiscs >= 0 && rawTp.evalAfterUserDiscs < 0 && rawTp.evalBeforeUserDiscs - rawTp.evalAfterUserDiscs >= 2 ? rawTp : null;
if (tp) {
const tpLead = outcome === "win" ? "一度形勢を逆転させたのは" : "勝敗を分けたのは";
const tpTail = outcome === "win" ? "その後盛り返して勝ち切りましたが、ここがこの対局で最も大きな分岐点でした。" : "ここがこの対局で最も大きな分岐点です。";
paras.push(
tp.evalBeforeUserDiscs < 1
? `${tpLead}${moveRef(tp)}で、形勢が${me}視点で${signed(tp.evalBeforeUserDiscs)}石の互角圏から${signed(tp.evalAfterUserDiscs)}石へ不利に傾きました。${tpTail}`
: `${tpLead}${moveRef(tp)}で、形勢が${me}視点で${signed(tp.evalBeforeUserDiscs)}石から${signed(tp.evalAfterUserDiscs)}石へ逆転しました。${tpTail}`,
);
} else if (outcome === "win") {
paras.push(
aiLoss > summary.totalLoss + 2
? `形勢を逆転させるような大きな悪手はなく、${opp}側の石損（約${f1(aiLoss)}石、推定含む）が${me}の石損を上回ったことも勝因の一つです。`
: `形勢を逆転させるような大きな悪手はなく、優位を保ったまま勝ち切りました。`,
);
} else if (outcome === "lose" &&!resigned) {
paras.push(
summary.totalLoss < 8
? `一度の逆転というより、${opp}側の石損が約${f1(aiLoss)}石（推定含む）と小さく、少しずつ差が開いた対局でした。`
: `決定的な一手というより、石損の積み重ねで差が開いた対局でした。`,
);
}

// Positives — only ones the data supports.
const positives: string[] = [];
const meaningful = mine.filter((a) => a.candidates.length > 1);
const meaningfulBestRate = meaningful.length ? meaningful.filter((a) => a.lossDiscs < 0.5).length / meaningful.length : 0;
if (meaningfulBestRate >= 0.7 && summary.avgLoss < 2) positives.push(`選択肢のある局面での最善手率${pct(meaningfulBestRate)}は高い水準です`);
if (summary.classCounts.大悪手 === 0 && summary.userMoves >= 10)
positives.push("大悪手（6石以上の損）が一手もありませんでした");
const bestPhase = (["opening", "middlegame"] as PhaseKey[])
.filter((k) => phaseStats[k].moves >= 4)
.sort((x, y) => phaseStats[x].avg - phaseStats[y].avg)[0];
if (bestPhase && phaseStats[bestPhase].avg < 0.8 && summary.avgLoss < 2.5) {
positives.push(
`${PHASE_LABEL[bestPhase]}は平均${phaseStats[bestPhase].avg.toFixed(2)}石/手の損で安定していました`,
);
}
if (exactMine.length >= 3 && exactLoss < 1 && (exactMine[0]?.evalBeforeUserDiscs ?? 0) > -12) {
positives.push(`完全読み範囲の石損が約${f1(exactLoss)}石と、最後の詰めは正確でした`);
}
const cornersTaken = mine.filter((a) => CORNERS.includes(parseSquare(a.move))).length;
if (cornersTaken >= 3) positives.push(`角を${cornersTaken}つ確保できました`);
if (positives.length === 0 && summary.classCounts.最善 > 0) {
positives.push(`最善手が${summary.classCounts.最善}手あり、良い手も打てていました`);
}
if (positives.length > 0) {
paras.push(`良かった点として、${positives.slice(0, 2).join("。また、")}。`);
}
if (goodGame) {
paras.push(outcome === "lose"
? "結果は負けでも、内容としては良い対局です。以下は欠点探しではなく、さらに伸ばすための確認として読んでください。"
: "全体として内容の良い対局です。以下は欠点探しではなく、さらに伸ばすための確認として読んでください。");
}

sections.push({
heading: "総評",
paragraphs: paras,
jumps: tp? [jumpToMove(tp, `分岐点の${moveNoOf.get(tp.ply)?? tp.ply}手目 ${tp.move} の局面へ`)]: [],
});
}

// ---- 2. 序盤・定石 --------------------------------------------------------
{
const paras: string[] = [];
const jumps: ReportJump[] = [];
const opening = phaseStats.opening;
if (joseki.deviatedAt == null) {
paras.push(
joseki.label
? `定石は${joseki.label}の流れで、${totalPlayed}手目まで定石ブックの範囲内で進みました。`
: `${totalPlayed}手目まで定石ブックの範囲内で進みました。`,
);
if (opening.moves > 0) {
paras.push(
opening.loss < 3
? `序盤（1〜20手）の石損は約${f1(opening.loss)}石（推定）で小さく、定石通りに進めて損を抑えられています。この定石の理解は身についていると言えます。`
: `ただし序盤（1〜20手）の石損は約${f1(opening.loss)}石（推定）あり、定石の範囲内でも手の選択で損をしています。${opening.worst && opening.worst.lossDiscs >= 1.5? `特に${moveRef(opening.worst)}が大きく、定石手の中でも評価の差があることを確認しておくとよいでしょう。`: ""}`,
);
if (opening.worst && opening.worst.lossDiscs >= 1.5) jumps.push(jumpToMove(opening.worst));
}
} else {
const dev = deviationAnalysis;
const devMoveNo = joseki.deviatedAt;
let text = bookEnded
? `定石は${joseki.label ?? "定石ブック"}で${joseki.bookPlies}手目まで定石通りでした。定石ブックの収録はここまでで、${devMoveNo}手目以降は定石の範囲外です（誰かが定石を外したわけではありません）。`
: joseki.label
? `定石は${joseki.label}で${joseki.bookPlies}手目まで定石通りでしたが、${devMoveNo}手目`
: `${joseki.bookPlies}手目まで定石通りでしたが、${devMoveNo}手目`;
if (dev && dev.move!== "pass" && !bookEnded) {
text += deviationByUser
? `に${me}が ${dev.move} と打って定石から外れました。`
: `に${opp}が ${dev.move} と打って定石から外れました（${me}のミスではありません）。`;
if (deviationByUser) {
text +=
dev.lossDiscs < 0.5
? `この手自体は最善手で、定石から外れても損はありませんでした。定石を覚えることより、この局面の判断ができていた点を評価できます。`
: dev.lossDiscs < 1.5
? `この手の損は約${f1(dev.lossDiscs)}石（推定）と小さく、定石外れ自体が大きな問題ではありませんでした。`
: `この手は約${f1(dev.lossDiscs)}石損（推定、最善は ${dev.bestMove}）で、定石外れがそのまま損につながりました。${bookMovesAtDeviation.length? `定石手は ${bookMovesAtDeviation.map(squareName).join(" ")} でした。`: ""}`;
const afterLoss = mine
.filter((a) => {
const n = moveNoOf.get(a.ply)?? a.ply;
return n > devMoveNo && n <= 20;
})
.reduce((s, a) => s + a.lossDiscs, 0);
if (dev.lossDiscs >= 1.5 && afterLoss >= 2) {
text += `外れた後の序盤でも約${f1(afterLoss)}石（推定）の損が続いており、知らない形で不利を引きずった可能性があります。`;
}
} else {
const nextUser = mine.find((a) => (moveNoOf.get(a.ply)?? a.ply) > devMoveNo);
if (nextUser) {
text +=
nextUser.lossDiscs < 1.5
? `その後の${me}の${moveRef(nextUser).replace(/（.*）/, "")}は大きな損がなく、定石外れへの対応はできていました。`
: `ただし、その後の${me}の${moveRef(nextUser)}で損をしており、相手の定石外れへの対応が課題になりました。`;
if (nextUser.lossDiscs >= 1.5) jumps.push(jumpToMove(nextUser));
}
}
jumps.push(jumpToMove(dev, `定石から外れた${devMoveNo}手目 ${dev.move} の局面へ`));
} else if (!bookEnded) {
text += "で定石から外れました。";
}
if (joseki.reentered) {
text += "その後、局面は定石ブックの形に戻っています。";
}
paras.push(text);
if (opening.moves > 0) {
paras.push(
`序盤全体（1〜20手）の石損は約${f1(opening.loss)}石（推定、平均${opening.avg.toFixed(2)}石/手）でした。${
!bookEnded && deviationByUser && dev && dev.lossDiscs >= 1.5
? `${joseki.label? `${joseki.label}の`: ""}${devMoveNo}手目以降の変化を覚え直すことが、序盤の改善に直結します。`
: opening.loss < 3
? "序盤の損は小さく抑えられています。"
: opening.worst && opening.worst.lossDiscs >= 3 && opening.worst.ply !== dev?.ply
? `特に${moveRef(opening.worst)}が大きく、序盤の損の中心でした。`
: ""
}`,
);
}
}
if (opening.worst && opening.worst.lossDiscs >= 3 && !jumps.some((j) => j.targetPly === opening.worst!.ply - 1)) jumps.push(jumpToMove(opening.worst));
sections.push({ heading: "序盤・定石", paragraphs: paras, jumps});
}

// ---- 3. 中盤 --------------------------------------------------------------
{
const paras: string[] = [];
const jumps: ReportJump[] = [];
const mid = phaseStats.middlegame;
if (mid.moves === 0) {
paras.push("中盤（21〜40手）まで進んでいないため、中盤の評価はありません。");
} else {
let text = `中盤（21〜40手）の石損は約${f1(mid.loss)}石（推定、平均${mid.avg.toFixed(2)}石/手、最善手${mid.best}/${mid.moves}手）でした。`;
const midWorst = mine
.filter((a) => phaseOf(moveNoOf.get(a.ply)?? a.ply) === "middlegame" && a.lossDiscs >= 1.5)
.sort((x, y) => y.lossDiscs - x.lossDiscs)
.slice(0, 2);
if (midWorst.length > 0) {
text += `主な損は${midWorst.map(moveRef).join("と")}です。`;
for (const a of midWorst) jumps.push(jumpToMove(a));
} else if (mid.loss < 3) {
text += "疑問手以上の損はなく、中盤は安定していました。";
}
paras.push(text);

// Pattern sentences: middlegame patterns, plus parity wherever it hit.
const patternParas: string[] = [];
const relevant = [...patternAgg.entries()]
.map(([key, agg]) => ({
key,
agg,
hits: agg.hits.filter(
(h) => phaseOf(h.moveNo) === "middlegame" || key === "parity",
),
}))
.filter((e) => e.hits.length > 0)
.sort(
(x, y) =>
y.hits.reduce((s, h) => s + h.analysis.lossDiscs, 0) -
x.hits.reduce((s, h) => s + h.analysis.lossDiscs, 0),
)
.slice(0, 3);
for (const { key, hits} of relevant) {
const worstHit = [...hits].sort((x, y) => y.analysis.lossDiscs - x.analysis.lossDiscs)[0]!;
const loss = hits.reduce((s, h) => s + h.analysis.lossDiscs, 0);
const exactLabel = hits.every((h) => h.analysis.exact) ? "完全読み" : hits.some((h) => h.analysis.exact) ? "推定含む" : "推定";
const phaseNote = key === "parity" && hits.some((h) => h.moveNo > 40) ? "終盤の局面も含みますが、" : "";
patternParas.push(
`${phaseNote}${PATTERN_LABEL[key]}の観点では、${hits.length}手で約${f1(loss)}石（${exactLabel}）の損がありました。代表例は${moveRef(worstHit.analysis)}で、${worstHit.detail}。`,
);
if (!jumps.some((j) => j.targetPly === worstHit.analysis.ply - 1)) {
jumps.push(jumpToMove(worstHit.analysis));
}
}
if (patternParas.length > 0) {
paras.push(...patternParas);
} else if (mid.loss >= 3) {
paras.push(
"角の献上やC/X打ち、着手数の管理といった目立った型のミスは検出されませんでした。中盤の損は、形の大きな崩れというより読みの先の形勢差によるものが中心です。",
);
}
// Parity is only mentioned when it actually cost discs (above). If it
// did not, we deliberately say nothing about 偶数理論 here.
}
sections.push({ heading: "中盤", paragraphs: paras, jumps});
}

// ---- 4. 終盤・最後の詰め ---------------------------------------------------
{
const paras: string[] = [];
const jumps: ReportJump[] = [];
const end = phaseStats.endgame;
if (exactMine.length === 0) {
paras.push(
unfinished
? `途中棋譜で完全読み範囲（空き16マス以下）まで進んでいないため、最後の詰めの正確さは評価できません。最後の${me}の${lastUserMoves.length}手の石損は約${f1(lastLoss)}石（推定）でした。`
: resigned
? `完全読み範囲（空き16マス以下）まで進む前に投了しているため、最後の詰めの正確さは評価できません。投了直前の${me}の${lastUserMoves.length}手の石損は約${f1(lastLoss)}石（推定）でした。`
: `完全読み範囲の${me}の手がなかったため、最後の詰めの評価はありません。`,
);
} else {
let text = `${unfinished ? "途中棋譜のため、記録のある範囲までの評価です。" : resigned ? "投了時点までの評価です。" : ""}終盤（41手以降）の石損は約${f1(end.loss)}石で、そのうち完全読み範囲（空き16マス以下、${me}の${exactMine.length}手）の損は約${f1(exactLoss)}石と正確に分かっています。`;
if (end.loss - exactLoss >= 3 && end.loss - exactLoss > exactLoss) {
text += `終盤の損の大半は、完全読み範囲に入る前（空き17マス以上）の推定値によるものです。`;
}
if (exactLoss < 1) {
text += (exactMine[0]?.evalBeforeUserDiscs ?? 0) > -12
? "最後の詰めはほぼ正確で、取りこぼしはほとんどありませんでした。この正確さは強みです。"
: "すでに大きく不利な局面でしたが、それ以上の取りこぼしはほとんどありませんでした。";
} else if (exactLoss < 4) {
text += `小さな取りこぼしはありますが、致命的なものではありません。最大の損は${exactWorst? moveRef(exactWorst): ""}でした。`;
} else {
text += `完全読みで約${f1(exactLoss)}石の取りこぼしがあり、最後の詰めに改善の余地があります。最大の損は${exactWorst? moveRef(exactWorst): ""}でした。`;
}
paras.push(text);
if (exactWorst && exactWorst.lossDiscs >= 1) jumps.push(jumpToMove(exactWorst));

// Reversal / win escaped inside the exact range.
const exactReversal = exactMine
.filter((a) => a.evalBeforeUserDiscs >= 0 && a.evalAfterUserDiscs <= 0 && a.evalBeforeUserDiscs - a.evalAfterUserDiscs >= 2 && a.lossDiscs >= 1)
.sort((x, y) => y.lossDiscs - x.lossDiscs)[0];
if (exactReversal) {
paras.push(
`特に${moveRef(exactReversal)}では、完全読みで${signed(exactReversal.evalBeforeUserDiscs)}石から${signed(exactReversal.evalAfterUserDiscs)}石へ${exactReversal.evalAfterUserDiscs < 0 ? "逆転しており、勝ちを逃した手と言えます" : "勝ち形勢を逃して引き分け圏になりました"}。終盤は石差を数えながら読み切る意識が必要です。`,
);
if (!jumps.some((j) => j.targetPly === exactReversal.ply - 1)) {
jumps.push(jumpToMove(exactReversal));
}
} else if (exactMine.length > 0) {
const lastExact = exactMine.slice(-3);
const lastExactLoss = lastExact.reduce((sum, a) => sum + a.lossDiscs, 0);
paras.push(
lastExactLoss < 0.5
? `完全読み範囲の最後の${me}の${lastExact.length}手はほぼ最善で、締めくくりは正確でした。`
: `完全読み範囲の最後の${me}の${lastExact.length}手の石損は合計約${f1(lastExactLoss)}石（完全読み）でした。`,
);
}
}
sections.push({ heading: "終盤・最後の詰め", paragraphs: paras, jumps});
}

// ---- 5. 優先改善ポイント ---------------------------------------------------
interface Candidate {
score: number;
text: string;
jump?: ReportJump;
examplePly?: number;
/** Generic phase-level advice; specific patterns take precedence in dedup. */
generic?: boolean;
}
const candidates: Candidate[] = [];

if (!bookEnded && deviationByUser && deviationAnalysis && deviationAnalysis.lossDiscs >= 1.5) {
candidates.push({
score: deviationAnalysis.lossDiscs + phaseStats.opening.loss * 0.3,
text: `${joseki.label? `${joseki.label}の`: "定石の"}${joseki.deviatedAt}手目以降を覚え直すこと。${moveRef(deviationAnalysis)}で定石から外れて損をしました${bookMovesAtDeviation.length? `（定石手は ${bookMovesAtDeviation.map(squareName).join(" ")}）`: ""}。感想戦でこの局面を開き、定石手から3手先までの変化を再生して覚えるのが近道です。`,
jump: jumpToMove(deviationAnalysis),
examplePly: deviationAnalysis.ply,
});
} else if (phaseStats.opening.loss >= 6 && phaseStats.opening.worst) {
const w = phaseStats.opening.worst;
candidates.push({
score: phaseStats.opening.loss * 0.7,
generic: true,
text: `序盤の手の選択を見直すこと。序盤の石損は約${f1(phaseStats.opening.loss)}石（推定）で、特に${moveRef(w)}が大きい手でした。感想戦で候補手の損得を比べ、定石手の中でも評価の高い手を選ぶ練習をしてください。`,
jump: jumpToMove(w),
examplePly: w.ply,
});
}

if (exactLoss >= 2 && exactWorst) {
candidates.push({
score: exactLoss,
text: `最後の詰め（完全読み範囲の読み切り）を鍛えること。空き16マス以下で約${f1(exactLoss)}石の取りこぼしがあり、最大は${moveRef(exactWorst)}でした。感想戦でこの局面を分岐検討し、最善手 ${exactWorst.bestMove} から最後まで読み切って石差を数える練習が有効です。`,
jump: jumpToMove(exactWorst),
examplePly: exactWorst.ply,
});
}

const patternPractice: Record<PatternKey, (hit: PatternHit) => string> = {
corner: (hit) =>
`角を献上しない確認を習慣にすること。${moveRef(hit.analysis)}では${hit.detail}。着手前に「相手の次手に角はないか」を必ず確認してください。`,
xc: (hit) =>
`C/X打ちの危険を避けること。${moveRef(hit.analysis)}では${hit.detail}。角が空いている間は、その隣に打つ前に辺の形が整っているか確認してください。`,
mobility: (hit) =>
`着手前に相手の合法手数を数える習慣をつけること。${moveRef(hit.analysis)}では${hit.detail}。石を取る手より、相手の選択肢を狭める手を優先する意識が有効です。`,
wing: (hit) =>
`辺の両端のCマスを占める形を作らないこと。${moveRef(hit.analysis)}では${hit.detail}。辺の両端のCマスを占める前に、中央の形を確認してください。`,
frontier: (hit) =>
`フロンティア石を増やさない形を意識すること。${moveRef(hit.analysis)}では${hit.detail}。空きに接する自分の石が少ない手ほど、相手に打たれにくくなります。`,
overtake: (hit) =>
`序盤・中盤に石を取りすぎないこと。${moveRef(hit.analysis)}では${hit.detail}。返す枚数が多い手は、着手数と形の面で不利になりがちです。`,
parity: (hit) =>
`偶数理論（空き領域の偶奇）を終盤の手前に確認すること。${moveRef(hit.analysis)}では${hit.detail}。空きが20マスを切ったら、空き領域を偶数・奇数で数えてから打つ練習をしてください。`,
};
for (const [key, agg] of patternAgg.entries()) {
if (agg.loss < 2) continue;
const worstHit = [...agg.hits].sort((x, y) => y.analysis.lossDiscs - x.analysis.lossDiscs)[0]!;
candidates.push({
score: agg.loss,
text: patternPractice[key](worstHit),
jump: jumpToMove(worstHit.analysis),
examplePly: worstHit.analysis.ply,
});
}

if (phaseStats.middlegame.loss >= 6 && phaseStats.middlegame.worst) {
const w = phaseStats.middlegame.worst;
candidates.push({
score: phaseStats.middlegame.loss * 0.6,
generic: true,
text: `中盤の読みを深めること。中盤の石損は約${f1(phaseStats.middlegame.loss)}石（推定）で、特に${moveRef(w)}が大きい手でした。感想戦でこの局面の候補手上位と損得を比べ、最善手の読み筋を追う練習をしてください。`,
jump: jumpToMove(w),
examplePly: w.ply,
});
}

candidates.sort((x, y) => y.score - x.score);
const chosen: Candidate[] = [];
const usedExamples = new Set<number>();
// Specific themes (joseki / endgame / patterns) first so a generic
// phase-level item never shadows a concrete one on the same move.
for (const c of [...candidates.filter((c) => !c.generic), ...candidates.filter((c) => c.generic)]) {
if (chosen.length >= 3) break;
if (c.examplePly!= null && usedExamples.has(c.examplePly)) continue;
if (c.examplePly!= null) usedExamples.add(c.examplePly);
chosen.push(c);
}
chosen.sort((x, y) => y.score - x.score);
const priorities: ReportItem[] = chosen.map((c) => ({ text: c.text, jump: c.jump }));
if (priorities.length === 0) {
const worst = summary.worst[0];
priorities.push({
text: worst
? `大きな課題は見当たりません。あえて挙げれば最大の損だった${moveRef(worst)}を感想戦で確認し、最善手 ${worst.bestMove} との違いを押さえておくことです。今の打ち方を維持してください。`
: "大きな課題は見当たりません。疑問手以上の損がなかった対局です。今の打ち方を維持し、難易度を上げて同じ正確さを保てるか試してみてください。",
jump: worst? jumpToMove(worst): undefined,
});
}
sections.push({
heading: "優先改善ポイント",
paragraphs: [
priorities.length > 1
? "優先度の高い順に、次に取り組むべきポイントを挙げます。"
: "この対局から挙げられる優先ポイントは次の1つです。",
],
items: priorities,
jumps: [],
});

// ---- 6. 累積傾向 ------------------------------------------------------------
if (args.past.status !== "excluded") {
const paras: string[] = [];
if (args.past.status === "loading") {
paras.push("過去の保存済み解析との比較を読み込んでいます…");
} else if (args.past.status === "error") {
paras.push("過去の保存済み解析を読み込めなかったため、累積傾向の比較は省略します。");
} else {
const seenPast = new Set<string>();
const past = args.past.games
.filter((g) => {
const key = g.kifu.join(" ") + "|" + g.playerColor;
if (seenPast.has(key)) return false;
seenPast.add(key);
return !(g.kifu.join(" ") === kifu.join(" ") && g.playerColor === playerColor);
})
.map((g) => {
const s = summarizeReview(g.analyses, g.playerColor);
const gMoveNo = new Map<number, number>();
let n = 0;
for (const a of g.analyses) if (a.move!== "pass") gMoveNo.set(a.ply, ++n);
const gMine = g.analyses.filter(
(a) => a.color === (g.playerColor === BLACK? "black": "white") && a.move!== "pass",
);
const gExactLoss = gMine.filter((a) => a.exact).reduce((sum, a) => sum + a.lossDiscs, 0);
const gOpeningMoves = gMine.filter((a) => (gMoveNo.get(a.ply) ?? a.ply) <= 20).length;
const gMidMoves = gMine.filter((a) => { const n = gMoveNo.get(a.ply) ?? a.ply; return n >= 21 && n <= 40; }).length;
const gExactMoves = gMine.filter((a) => a.exact).length;
const gSeq = g.kifu.filter((k) => k!== "pass").map(parseSquare);
const gJoseki = josekiStatus(gSeq);
let devLoss = 0;
if (gJoseki.deviatedAt && nextBookMoves(gSeq.slice(0, gJoseki.deviatedAt - 1)).length > 0) {
let played = 0;
for (let i = 0; i < g.kifu.length; i++) {
if (g.kifu[i]!== "pass") played++;
if (played === gJoseki.deviatedAt) {
const dev = g.analyses.find((a) => a.ply === i + 1);
if (dev && dev.color === (g.playerColor === BLACK? "black": "white")) {
devLoss = dev.lossDiscs;
}
break;
}
}
}
return { summary: s, exactLoss: gExactLoss, devLoss, openingMoves: gOpeningMoves, midMoves: gMidMoves, exactMoves: gExactMoves };
})
.filter((g) => g.summary.userMoves >= 5);

if (past.length === 0) {
paras.push(
"比較できる過去の保存済み解析はまだありません（今回の解析は保存されるので、次回以降の対局から累積傾向を比べられます）。",
);
} else {
const mean = (vals: number[]) => vals.reduce((s, v) => s + v, 0) / vals.length;
const meanOf = (vals: number[]) => (vals.length ? mean(vals) : null);
const pastAvgLoss = mean(past.map((g) => g.summary.avgLoss));
// Phase averages only over games that actually reached the phase, so an
// early resignation does not drag the average toward zero.
const pastOpening = meanOf(past.filter((g) => g.openingMoves > 0).map((g) => g.summary.phaseLoss.opening));
const pastMid = meanOf(past.filter((g) => g.midMoves > 0).map((g) => g.summary.phaseLoss.middlegame));
const pastExact = meanOf(past.filter((g) => g.exactMoves > 0).map((g) => g.exactLoss));
const compare =
past.length < 3
? summary.avgLoss < pastAvgLoss - 0.2
? "今回は過去平均より石損が少ない計算です"
: summary.avgLoss > pastAvgLoss + 0.2
? "今回は過去平均より石損が多い計算です"
: "今回の石損は過去平均とほぼ同じ水準です"
: summary.avgLoss < pastAvgLoss - 0.2
? "今回は過去平均より石損が少なく、内容は上向いています"
: summary.avgLoss > pastAvgLoss + 0.2
? "今回は過去平均より石損が多く、やや崩れた対局でした"
: "今回の石損は過去平均とほぼ同じ水準でした";
const phaseParts: string[] = [];
if (pastOpening != null && phaseStats.opening.moves > 0) phaseParts.push(`序盤が過去平均約${f1(pastOpening)}石（今回は約${f1(phaseStats.opening.loss)}石）`);
if (pastMid != null && phaseStats.middlegame.moves > 0) phaseParts.push(`中盤が過去平均約${f1(pastMid)}石（今回は約${f1(phaseStats.middlegame.loss)}石）`);
if (pastExact != null && exactMine.length > 0) phaseParts.push(`完全読み範囲が過去平均約${f1(pastExact)}石（今回は約${f1(exactLoss)}石）`);
paras.push(
`保存済み解析のある過去${past.length}局と比べると、1手あたりの平均石損は過去平均${pastAvgLoss.toFixed(2)}石に対して今回は${summary.avgLoss.toFixed(2)}石で、${compare}。${phaseParts.length ? `フェーズ別の平均石損は、${phaseParts.join("、")}です（中盤以前は推定）。` : ""}`,
);
if (past.length < 3) {
paras.push("ただしサンプル数が少ないため、これは参考値です。傾向として断定はできません。");
} else {
const repeated: string[] = [];
const exactGames = past.filter((g) => g.exactMoves > 0);
const exactBad = exactGames.filter((g) => g.exactLoss >= 3).length;
if (exactBad >= 2 && exactGames.length > 0 && exactBad / exactGames.length >= 0.4) {
repeated.push(
`完全読み範囲で3石以上取りこぼした対局が、完全読み範囲まで進んだ過去${exactGames.length}局中${exactBad}局あり、最後の詰めは繰り返し現れる弱点の可能性があります`,
);
}
const openingBad = past.filter((g) => g.summary.phaseLoss.opening >= 5).length;
if (openingBad >= 2 && openingBad / past.length >= 0.4) {
repeated.push(
`序盤の石損が5石以上だった対局が過去${past.length}局中${openingBad}局あり、定石・序盤の理解が繰り返しの課題になっている可能性があります`,
);
}
const midGames = past.filter((g) => g.midMoves > 0);
const midBad = midGames.filter((g) => g.summary.phaseLoss.middlegame >= 6).length;
if (midBad >= 2 && midGames.length > 0 && midBad / midGames.length >= 0.4) {
repeated.push(
`中盤の石損が6石以上だった対局が、中盤まで進んだ過去${midGames.length}局中${midBad}局あり、中盤の着手数管理や読みが繰り返しの課題になっている可能性があります`,
);
}
const devBad = past.filter((g) => g.devLoss >= 1.5).length;
if (devBad >= 2 && devBad / past.length >= 0.4) {
repeated.push(
`定石から外れた手で1.5石以上損した対局が過去${past.length}局中${devBad}局あり、定石の覚え直しが効く可能性があります`,
);
}
paras.push(
repeated.length > 0
? `${repeated.join("。また、")}。`
: "過去の対局を通じて繰り返し現れる目立った弱点は、今のところ見当たりません。",
);
}
}
}
sections.push({ heading: "累積傾向", paragraphs: paras, jumps: []});
}

// ---- Plain text (for copying) ----------------------------------------------
const lines: string[] = [`改善ポイントレポート（${resultText}${args.level? `・${levelDisplayName(args.level)}`: ""}）`];
for (const section of sections) {
lines.push("", "\u3010" + section.heading + "\u3011");
for (const p of section.paragraphs) lines.push(p);
section.items?.forEach((item, i) => lines.push(`${i + 1}. ${item.text}`));
}
lines.push("", "※石損は中盤以前は推定、空き16マス以下の完全読み範囲は正確な値です。");

return { sections, plainText: lines.join("\n")};
}
