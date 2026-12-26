import { useEffect, useMemo, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { api } from "./api";
import { Board, EvalBar, EvalGraph, formatDiscs } from "./board";
import {
ANALYSIS_VERSION,
CLASS_THRESHOLDS_TEXT,
analyzeGame,
replayKifu,
summarizeReview,
type MoveAnalysis,
} from "./analysis";
import { explainMove } from "./explain";
import {
  categoryForMistake,
  phaseOfMoveNo,
  type Drill,
  type RetryGameRequest,
} from "./training-core";
import { buildImprovementReport, type PastState } from "./report";
import {
  COMMENTARY_VERSION,
  buildAnalysisCommentary,
  buildLightCommentary,
  contextFromKifu,
  type CommentaryContext,
} from "./commentary";
import { josekiStatus, josekiStatusText, parseSquare } from "./joseki";
import {
BLACK,
WHITE,
analyzePositionAsync,
applyMove,
countStones,
legalMoves,
levelDisplayName,
opponent,
squareName,
type Color,
type PositionAnalysis,
} from "./othello";

export interface ReviewGame {
  kifu: string[];
  playerColor: Color;
  level?: number;
  resultLabel?: string;
  /** False for an imported partial kifu (途中棋譜, not a resignation). */
  finished?: boolean;
  /** History row id, when opened from the list / import (commentary cache). */
  gameId?: number;
  /** Human-vs-human game: kept out of the user's cumulative statistics. */
  pvp?: boolean;
  /** Stored one-sentence commentary, shown until the analysis completes. */
  commentary?: string;
  commentarySource?: "light" | "analysis";
  /** Authoritative outcome context for the commentary (quest games etc.). */
  commentaryContext?: CommentaryContext;
}

const CLASS_STYLE: Record<string, string> = {
  最善: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-300",
  好手: "bg-teal-50 text-teal-800 dark:bg-teal-900/40 dark:text-teal-300",
  疑問手: "bg-amber-100 text-amber-900 dark:bg-amber-900/50 dark:text-amber-300",
  悪手: "bg-orange-100 text-orange-900 dark:bg-orange-900/50 dark:text-orange-300",
  大悪手: "bg-red-100 text-red-800 dark:bg-red-900/50 dark:text-red-300",
};

export function Review({
  game,
  onClose,
  onTrainDrill,
  onRetryGame,
}: {
  game: ReviewGame;
  onClose: () => void;
  onTrainDrill?: (drill: Drill) => void;
  onRetryGame?: (req: RetryGameRequest) => void;
}) {
  const { kifu, playerColor } = game;
  const replay = useMemo(() => replayKifu(kifu), [kifu]);
  const total = replay.boards.length - 1;
  const [ply, setPly] = useState(total);
  const [analyses, setAnalyses] = useState<MoveAnalysis[]>([]);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>({ done: 0, total });
  const [complete, setComplete] = useState(false);
  const [saveNote, setSaveNote] = useState("");
  const [pastState, setPastState] = useState<PastState>({ status: "loading" });
  const [reportCopied, setReportCopied] = useState(false);
  const [branch, setBranch] = useState<{ basePly: number; moves: number[] } | null>(null);
  const [branchAnalysis, setBranchAnalysis] = useState<PositionAnalysis | null>(null);
  const [branchThinking, setBranchThinking] = useState(false);
  const [showScores, setShowScores] = useState(true);
  const [scoreMode, setScoreMode] = useState<"loss" | "eval">("loss");
  const [selectedSq, setSelectedSq] = useState<number | null>(null);
  // Principal variations computed on demand for non-best moves, keyed by
  // position+move so revisiting a ply is instant.
  const [pvMap, setPvMap] = useState<Record<string, { pv: number[]; exact: boolean }>>({});
  const [pvThinking, setPvThinking] = useState(false);
  const pvCacheRef = useRef(new Map<string, { pv: number[]; exact: boolean }>());
  const pvGenRef = useRef(0);
  const cancelledRef = useRef(false);
  const branchGenRef = useRef(0);
  const analysisGenRef = useRef(0);

  const joseki = useMemo(() => josekiStatus(replay.playedSquares), [replay]);
  const deviationEntryPly = useMemo(() => {
    if (!joseki.deviatedAt) return null;
    let played = 0;
    for (let i = 0; i < kifu.length; i++) {
      if (kifu[i] !== "pass") played++;
      if (played === joseki.deviatedAt) return i + 1;
    }
    return joseki.deviatedAt;
  }, [joseki, kifu]);
  const deviationAnalysis = deviationEntryPly ? analyses[deviationEntryPly - 1] : undefined;

  async function runAnalysis(force: boolean) {
    const gen = ++analysisGenRef.current;
    const stale = () => cancelledRef.current || analysisGenRef.current !== gen;
    setComplete(false);
    setSaveNote("");
    if (!force) {
      try {
        const cached = await api.getAnalysis({
          kifu: kifu.join(" "),
          playerColor: playerColor === BLACK ? "black" : "white",
          version: ANALYSIS_VERSION,
        });
        if (stale()) return;
        if (cached.data) {
          const parsed = JSON.parse(cached.data) as MoveAnalysis[];
          if (Array.isArray(parsed) && parsed.length > 0) {
            setAnalyses(parsed);
            setProgress(null);
            setComplete(true);
            setSaveNote("保存済みの解析を表示しています");
            return;
          }
        }
      } catch {
        // Cache unavailable: fall through to a fresh analysis.
      }
    }
    setAnalyses([]);
    setProgress({ done: 0, total });
    const results = await analyzeGame(
      kifu,
      playerColor,
      (done, t, partial) => {
        if (stale()) return;
        setProgress({ done, total: t });
        setAnalyses(partial);
      },
      stale,
    );
    if (stale()) return;
    setAnalyses(results);
    setProgress(null);
    setComplete(true);
    if (game.pvp && game.gameId == null) {
      // Without a history row the server cannot tell this analysis belongs
      // to a pvp game, and it would count as the user's own.
      setSaveNote("対局が履歴に保存されていないため、解析結果は保存しません");
      return;
    }
    try {
      await api.saveAnalysis({
        kifu: kifu.join(" "),
        playerColor: playerColor === BLACK ? "black" : "white",
        version: ANALYSIS_VERSION,
        data: JSON.stringify(results),
      });
      if (!stale()) setSaveNote("解析結果を保存しました（次回は再計算しません）");
    } catch {
      if (!stale()) setSaveNote("解析結果を保存できませんでした。再訪時は再解析になります");
    }
  }

  useEffect(() => {
    cancelledRef.current = false;
    void runAnalysis(false);
    return () => {
      cancelledRef.current = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Branch position derived from the mainline ply where the branch started.
  const branchState = useMemo(() => {
    if (!branch) return null;
    let board = Int8Array.from(replay.boards[branch.basePly]!);
    let turn = replay.turns[branch.basePly]!;
    let lastMove: number | null = replay.lastMoves[branch.basePly] ?? null;
    for (const sq of branch.moves) {
      if (legalMoves(board, turn).length === 0) turn = opponent(turn);
      if (!legalMoves(board, turn).includes(sq)) break;
      board = applyMove(board, sq, turn).board;
      lastMove = sq;
      turn = opponent(turn);
    }
    if (legalMoves(board, turn).length === 0 && legalMoves(board, opponent(turn)).length > 0) {
      turn = opponent(turn);
    }
    return { board: Array.from(board), turn, lastMove };
  }, [branch, replay]);

  useEffect(() => {
    const gen = ++branchGenRef.current;
    // Clear the previous position's analysis immediately: stale pills /
    // explanations / eval sign must never show on the new branch board.
    setBranchAnalysis(null);
    if (!branch || !branchState) {
      setBranchThinking(false);
      return () => { branchGenRef.current++; };
    }
    const board = Int8Array.from(branchState.board);
    if (legalMoves(board, branchState.turn).length === 0) {
      setBranchThinking(false);
      return () => { branchGenRef.current++; };
    }
    setBranchThinking(true);
    void analyzePositionAsync(board, branchState.turn, { budgetMs: 500, maxDepth: 10, isCancelled: () => branchGenRef.current !== gen })
      .then((a) => {
        if (branchGenRef.current === gen) setBranchAnalysis(a);
      })
      .catch(() => {})
      .finally(() => {
        if (branchGenRef.current === gen) setBranchThinking(false);
      });
    return () => { branchGenRef.current++; };
  }, [branch, branchState]);

  const board = branchState ? branchState.board : replay.boards[ply]!;
  const turn = branchState ? branchState.turn : replay.turns[ply]!;
  const counts = countStones(Int8Array.from(board));
  const legal = legalMoves(Int8Array.from(board), turn);
  const nextAnalysis = !branch && ply < total ? analyses[ply] : undefined;
  const playedAnalysis = !branch && ply > 0 ? analyses[ply - 1] : undefined;
  const seqAtPly = useMemo(() => {
    const seq: number[] = [];
    for (let i = 0; i < ply && i < kifu.length; i++) {
      if (kifu[i] !== "pass") seq.push(parseSquare(kifu[i]!));
    }
    return seq;
  }, [kifu, ply]);
  const bookNext = branch ? [] : josekiStatus(seqAtPly).nextBookMoves;

  const markers: Record<number, { label: string; kind: "candidate" | "joseki" | "best" }> = {};
  for (const sq of bookNext) markers[sq] = { label: "定", kind: "joseki" };
  const bestSq = branch
    ? branchAnalysis?.bestMove
    : nextAnalysis?.bestMove
      ? parseSquare(nextAnalysis.bestMove)
      : undefined;
  if (!showScores && bestSq != null && bestSq >= 0) markers[bestSq] = { label: "最", kind: "best" };

  // Every legal move with its value (mover's perspective, in discs).
  // Mainline values come from the whole-game analysis, so the played
  // move's loss here always matches the recorded 石損 exactly.
  const candidates: Array<{ sq: number; scoreDiscs: number }> = branch
    ? (branchAnalysis?.candidates ?? []).map((c) => ({ sq: c.move, scoreDiscs: c.scoreDiscs }))
    : (nextAnalysis?.candidates ?? [])
        .map((c) => ({ sq: parseSquare(c.move), scoreDiscs: c.scoreDiscs }))
        .filter((c) => c.sq >= 0);
  const bestScore = candidates.length ? Math.max(...candidates.map((c) => c.scoreDiscs)) : null;
  const exactHere = branch ? (branchAnalysis?.exact ?? false) : (nextAnalysis?.exact ?? false);
  const playedSq =
    !branch && ply < total && kifu[ply] !== "pass" ? parseSquare(kifu[ply]!) : null;
  const scoreOf = (sq: number) => candidates.find((c) => c.sq === sq)?.scoreDiscs;
  const fmtScore = (v: number) => {
    const r = exactHere ? Math.round(v) : Math.round(v * 10) / 10;
    const s = exactHere || Number.isInteger(r) ? String(r) : r.toFixed(1);
    return r > 0 ? `+${s}` : s;
  };
  const boardScores: Record<
    number,
    { label: string; loss: number; isBest?: boolean; isPlayed?: boolean; selected?: boolean }
  > = {};
  if (showScores && bestScore != null) {
    for (const c of candidates) {
      const loss = Math.max(0, bestScore - c.scoreDiscs);
      boardScores[c.sq] = {
        label: scoreMode === "loss" ? (loss < 0.05 ? "0" : `-${fmtScore(loss).replace("+", "")}`) : fmtScore(c.scoreDiscs),
        loss,
        isBest: loss < 0.05,
        isPlayed: c.sq === playedSq,
        selected: c.sq === selectedSq,
      };
    }
  }
  const scoresComplete = candidates.length >= legal.length && legal.length > 0;

  // Principal variations for the played / tapped move (the best move's PV
  // is already stored). Computed asynchronously with a time budget and
  // cached per position+move; a generation counter drops stale results
  // when the user scrubs through plies quickly.
  const boardKey = board.join("");
  const pvTargets = [...new Set([playedSq, selectedSq].filter((s): s is number => s != null))]
    .filter((sq) => sq !== bestSq && scoreOf(sq) != null);
  const pvTargetKey = pvTargets.join(",");
  useEffect(() => {
    const targets = pvTargetKey ? pvTargetKey.split(",").map(Number) : [];
    const missing = targets.filter((sq) => !pvCacheRef.current.has(`${boardKey}|${turn}|${sq}`));
    const gen = ++pvGenRef.current;
    if (missing.length === 0) {
      setPvThinking(false);
      return () => { pvGenRef.current++; };
    }
    setPvThinking(true);
    void (async () => {
      for (const sq of missing) {
        if (pvGenRef.current !== gen) return;
        const key = `${boardKey}|${turn}|${sq}`;
        const after = applyMove(Int8Array.from(board), sq, turn).board;
        const opp = opponent(turn);
        const empties = countStones(after).empty;
        const budgetMs = empties <= 16 ? 3500 : 450;
        try {
          let result: { pv: number[]; exact: boolean };
          if (legalMoves(after, opp).length > 0) {
            const a = await analyzePositionAsync(after, opp, {
              budgetMs,
              maxDepth: 10,
              isCancelled: () => pvGenRef.current !== gen,
            });
            result = { pv: [sq, ...a.pv], exact: a.exact };
          } else if (legalMoves(after, turn).length > 0) {
            const a = await analyzePositionAsync(after, turn, {
              budgetMs,
              maxDepth: 10,
              isCancelled: () => pvGenRef.current !== gen,
            });
            result = { pv: [sq, -1, ...a.pv], exact: a.exact };
          } else {
            result = { pv: [sq], exact: true };
          }
          pvCacheRef.current.set(key, result);
          if (pvGenRef.current === gen) setPvMap((m) => ({ ...m, [key]: result }));
        } catch {
          // Cancelled or failed: the explanation simply omits the PV line.
        }
      }
      if (pvGenRef.current === gen) setPvThinking(false);
    })();
    return () => { pvGenRef.current++; };
    // board/turn are captured via boardKey; targets via pvTargetKey.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [boardKey, turn, pvTargetKey]);

  const pvFor = (sq: number): { pv: number[]; exact: boolean } | undefined => {
    if (sq === bestSq) {
      if (branch && branchAnalysis) return { pv: branchAnalysis.pv, exact: branchAnalysis.exact };
      if (!branch && nextAnalysis) {
        return {
          pv: nextAnalysis.pv.map((s) => (s === "pass" ? -1 : parseSquare(s))),
          exact: nextAnalysis.exact,
        };
      }
      return undefined;
    }
    return pvMap[`${boardKey}|${turn}|${sq}`] ?? pvCacheRef.current.get(`${boardKey}|${turn}|${sq}`);
  };

  const evalAtPly = branch
    ? branchAnalysis
      ? {
          value: (turn === playerColor ? 1 : -1) * branchAnalysis.scoreDiscs,
          exact: branchAnalysis.exact,
        }
      : null
    : nextAnalysis
      ? { value: nextAnalysis.evalBeforeUserDiscs, exact: nextAnalysis.exact }
      : playedAnalysis
        ? { value: playedAnalysis.evalAfterUserDiscs, exact: playedAnalysis.exact }
        : null;

  const graphPoints = useMemo(() => {
    const pts = analyses
      .filter((a) => a.move !== "pass")
      .map((a) => ({ ply: a.ply - 1, evalUserDiscs: a.evalBeforeUserDiscs }));
    const last = analyses[analyses.length - 1];
    if (complete && last) pts.push({ ply: total, evalUserDiscs: last.evalAfterUserDiscs });
    return pts;
  }, [analyses, complete, total]);

  const summary = complete ? summarizeReview(analyses, playerColor) : null;

  // Past saved analyses for the report's cumulative-tendency section.
  useEffect(() => {
    if (!complete) return;
    if (game.pvp) {
      setPastState({ status: "excluded" });
      return;
    }
    let cancelled = false;
    void (async () => {
      try {
        const res = await api.listSavedAnalyses({ version: ANALYSIS_VERSION, limit: 20 });
        if (cancelled) return;
        const games = res.items.flatMap((item) => {
          try {
            const parsed = JSON.parse(item.data) as MoveAnalysis[];
            if (!Array.isArray(parsed) || parsed.length === 0) return [];
            return [
              {
                kifu: item.kifu.split(" ").filter(Boolean),
                playerColor: (item.playerColor === "black" ? BLACK : WHITE) as Color,
                analyses: parsed,
              },
            ];
          } catch {
            return [];
          }
        });
        setPastState({ status: "ready", games });
      } catch {
        if (!cancelled) setPastState({ status: "error" });
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [complete, game.pvp]);

  // A pvp game has no "you": name the sides by colour instead.
  const meLabel = game.pvp ? (playerColor === BLACK ? "黒" : "白") : "あなた";
  const oppLabel = game.pvp ? (playerColor === BLACK ? "白" : "黒") : "AI";

  const report = useMemo(
    () =>
      complete && analyses.length > 0
        ? buildImprovementReport({
            analyses,
            playerColor,
            kifu,
            boards: replay.boards,
            resultLabel: game.resultLabel,
            level: game.level,
            pvp: game.pvp,
            outcome:
              game.commentaryContext && game.commentaryContext.outcome !== "unfinished"
                ? game.commentaryContext.outcome
                : undefined,
            unfinished: game.finished === false,
            past: pastState,
          })
        : null,
    [complete, analyses, playerColor, kifu, replay, game.resultLabel, game.level, game.finished, game.pvp, game.commentaryContext, pastState],
  );

  // One-sentence commentary: light estimate until the full analysis is in,
  // then regenerated from the analysis and saved back to the history row
  // (replacing the light estimate there).
  const commentaryContext = useMemo(
    () =>
      game.commentaryContext ??
      contextFromKifu(kifu, playerColor, game.finished, game.level),
    [game.commentaryContext, game.finished, game.level, kifu, playerColor],
  );
  const analysisCommentary = useMemo(
    () =>
      complete && analyses.length > 0
        ? buildAnalysisCommentary(analyses, kifu, commentaryContext)
        : null,
    [complete, analyses, kifu, commentaryContext],
  );
  const lightCommentary = useMemo(() => {
    if (game.commentary || analysisCommentary) return null;
    try {
      return buildLightCommentary(kifu, commentaryContext);
    } catch {
      return null;
    }
  }, [game.commentary, analysisCommentary, kifu, commentaryContext]);
  const commentary = analysisCommentary ?? game.commentary ?? lightCommentary;
  const commentarySavedRef = useRef<string | null>(null);
  const queryClient = useQueryClient();
  useEffect(() => {
    if (!analysisCommentary || game.gameId == null) return;
    // Already stored as this exact analysis commentary: nothing to write.
    if (
      game.commentarySource === "analysis" &&
      game.commentary === analysisCommentary
    ) {
      return;
    }
    const key = `${game.gameId}|${analysisCommentary}`;
    if (commentarySavedRef.current === key) return;
    commentarySavedRef.current = key;
    void api
      .saveCommentary({
        gameId: game.gameId,
        text: analysisCommentary,
        source: "analysis",
        version: COMMENTARY_VERSION,
      })
      .then(() => {
        // The list must show the upgraded commentary on return, not the
        // cached light estimate.
        void queryClient.invalidateQueries({ queryKey: ["history"] });
      })
      .catch(() => {
        commentarySavedRef.current = null;
      });
  }, [
    analysisCommentary,
    game.gameId,
    game.commentary,
    game.commentarySource,
    queryClient,
  ]);

  async function copyReport() {
    if (!report) return;
    try {
      await navigator.clipboard.writeText(report.plainText);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = report.plainText;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    setReportCopied(true);
    setTimeout(() => setReportCopied(false), 2000);
  }

  function jumpTo(next: number) {
    setBranch(null);
    setSelectedSq(null);
    setPly(Math.max(0, Math.min(total, next)));
  }

  // Tapping a legal square selects it and shows why it is good/bad;
  // branching / advancing is an explicit button under the explanation.
  function onCell(sq: number) {
    if (legal.includes(sq)) setSelectedSq(sq);
  }

  function playSelected() {
    if (selectedSq == null) return;
    if (branch) {
      setBranch({ ...branch, moves: [...branch.moves, selectedSq] });
    } else if (selectedSq === playedSq) {
      setPly(ply + 1);
    } else {
      setBranch({ basePly: ply, moves: [selectedSq] });
    }
    setSelectedSq(null);
  }

  return (
    <div>
      <div className="flex items-center justify-between gap-2 py-2">
        <h2 className="text-base font-bold">
          感想戦
          {game.level ? <span className="ml-2 text-sm font-medium text-[var(--dim)]">{levelDisplayName(game.level)}</span> : null}
          {game.resultLabel ? (
            <span className="ml-2 text-sm font-medium text-[var(--dim)]">{game.resultLabel}</span>
          ) : null}
        </h2>
        <button
          type="button"
          onClick={onClose}
          className="min-h-11 rounded-lg bg-[var(--surface)] px-3 text-sm font-bold shadow-sm"
        >
          対局に戻る
        </button>
      </div>
      {commentary && (
        <p className="mb-2 rounded-xl bg-[var(--surface)] px-3 py-2 text-sm leading-relaxed shadow-sm">
          <span className="mr-1.5 rounded bg-[var(--bg)] px-1 py-0.5 text-[11px] font-bold text-[var(--accent)]">
            一文講評{analysisCommentary || game.commentarySource === "analysis" ? "" : "（推定）"}
          </span>
          {commentary}
        </p>
      )}

      <div className="flex flex-col gap-2.5 lg:grid lg:grid-cols-[minmax(0,560px)_minmax(320px,1fr)] lg:items-start lg:gap-x-5">
        <div className="mx-auto w-full max-w-[560px] lg:mx-0" style={{ containerType: "inline-size" }}>
          <Board
            board={board}
            legal={legal}
            showLegalDots
            lastMove={branchState ? branchState.lastMove : replay.lastMoves[ply] ?? null}
            flipped={[]}
            hintSq={null}
            moveCount={ply}
            playerColor={turn}
            interactive
            onCell={onCell}
            markers={markers}
            scores={showScores ? boardScores : undefined}
            selectedSq={selectedSq}
          />
          {showScores && (
            <p className="mt-1 text-xs leading-relaxed text-[var(--dim)]">
              {legal.length === 0
                ? "合法手はありません（パス／終局）"
                : !scoresComplete
                  ? branchThinking || progress
                    ? "全合法手の損得を解析中です…"
                    : "この局面の解析がまだありません"
                  : scoreMode === "loss"
                    ? `数字は最善手との差（石換算）: 0=最善、-3=約3石損。緑=最善、赤いほど損失が大きい手です。実=実戦手、定=定石手。${exactHere ? "終盤のため完全読みで正確です" : "中盤以前は推定です"}。マスをタップすると理由が見られます。`
                    : `数字はその手を打った場合の評価値（手番側視点の石差換算）です。緑=最善、赤いほど最善との差が大きい手。実=実戦手、定=定石手。${exactHere ? "完全読みで正確です" : "中盤以前は推定です"}。`}
            </p>
          )}
          <p className="mt-1 text-center text-xs text-[var(--dim)]">
            黒 {counts.black} − 白 {counts.white} ・{" "}
            {branch
              ? `分岐検討中（${branch.basePly}手目から ${branch.moves.map(squareName).join(" ")}）`
              : ply === 0
                ? "初期局面"
                : `${ply}手目 ${kifu[ply - 1]} まで`}
            {" "}・ 次は{turn === BLACK ? "黒" : "白"}番{game.pvp ? "" : turn === playerColor ? "（あなた）" : "（AI）"}
          </p>
          {/* Replay controls */}
          <div className="mt-1 grid grid-cols-4 gap-2">
            <NavButton label="最初" onClick={() => jumpTo(0)} disabled={!branch && ply === 0} />
            <NavButton label="‹ 前へ" onClick={() => jumpTo(ply - 1)} disabled={!branch && ply === 0} />
            <NavButton label="次へ ›" onClick={() => jumpTo(ply + 1)} disabled={!branch && ply >= total} />
            <NavButton label="最後" onClick={() => jumpTo(total)} disabled={!branch && ply >= total} />
          </div>
          <input
            type="range"
            min={0}
            max={total}
            value={branch ? branch.basePly : ply}
            aria-label="手数ジャンプ"
            aria-valuetext={`${branch ? branch.basePly : ply}手目 / 全${total}手`}
            onChange={(e) => jumpTo(Number(e.target.value))}
            className="w-full accent-[var(--accent)]"
          />
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <button
              type="button"
              aria-pressed={showScores}
              onClick={() => setShowScores(!showScores)}
              className={`min-h-11 rounded-full px-3 text-sm font-bold shadow-sm ${
                showScores ? "bg-[var(--accent)] text-[var(--on-accent)]" : "bg-[var(--surface)]"
              }`}
            >
              全合法手の損得 {showScores ? "ON" : "OFF"}
            </button>
            {showScores && (
              <div className="flex overflow-hidden rounded-full bg-[var(--surface)] shadow-sm" role="group" aria-label="数字の意味">
                {(
                  [
                    ["loss", "最善との差"],
                    ["eval", "評価値"],
                  ] as const
                ).map(([mode, label]) => (
                  <button
                    key={mode}
                    type="button"
                    aria-pressed={scoreMode === mode}
                    onClick={() => setScoreMode(mode)}
                    className={`min-h-11 px-3 text-sm font-bold ${
                      scoreMode === mode ? "bg-[var(--accent)] text-[var(--on-accent)]" : ""
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            )}
          </div>
          {branch ? (
            <div className="mt-1 flex gap-2">
              <button
                type="button"
                disabled={!branchAnalysis || branchThinking}
                onClick={() => {
                  if (branchAnalysis) setBranch({ ...branch, moves: [...branch.moves, branchAnalysis.bestMove] });
                  setSelectedSq(null);
                }}
                className="min-h-11 flex-1 rounded-xl bg-[var(--surface)] text-sm font-bold shadow-sm disabled:opacity-40"
              >
                {branchThinking ? "AI応手を計算中…" : `AIの応手${branchAnalysis ? `（${squareName(branchAnalysis.bestMove)}）` : ""}`}
              </button>
              <button
                type="button"
                onClick={() => {
                  setBranch(null);
                  setSelectedSq(null);
                }}
                className="min-h-11 flex-1 rounded-xl bg-[var(--accent)] text-sm font-bold text-[var(--on-accent)]"
              >
                本線に戻る
              </button>
            </div>
          ) : (
            <p className="mt-1 text-center text-xs text-[var(--dim)]">
              合法手をタップすると、その手の理由と読み筋が見られます
            </p>
          )}

          {!(bestScore != null && bestSq != null && candidates.length > 0) &&
            selectedSq != null &&
            legal.includes(selectedSq) && (
              <button
                type="button"
                onClick={playSelected}
                className="mt-2 min-h-11 w-full rounded-xl bg-[var(--accent)] text-sm font-bold text-[var(--on-accent)]"
              >
                {branch
                  ? `${squareName(selectedSq)} を分岐で打つ`
                  : selectedSq === playedSq
                    ? `実戦手 ${squareName(selectedSq)} に進む`
                    : `${squareName(selectedSq)} から分岐を検討する`}
              </button>
            )}

          {/* Why best / played / tapped move is good or bad */}
          {bestScore != null && bestSq != null && candidates.length > 0 && (
            <section className="mt-2.5 rounded-2xl bg-[var(--surface)] p-3 shadow-sm" aria-label="手の理由">
              <h3 className="text-sm font-bold">
                なぜこの手か（{turn === BLACK ? "黒" : "白"}番{game.pvp ? "" : turn === playerColor ? "・あなた" : "・AI"}）
                {pvThinking && <span className="ml-2 text-xs font-medium text-[var(--dim)]">読み筋を計算中…</span>}
              </h3>
              <div className="mt-2 space-y-3">
                <ExplainBlock
                  title="最善手"
                  sq={bestSq}
                  scoreDiscs={bestScore}
                  bestScore={bestScore}
                  exact={exactHere}
                  reasons={explainMove({
                    board,
                    color: turn,
                    sq: bestSq,
                    scoreDiscs: bestScore,
                    bestScoreDiscs: bestScore,
                    bestSq,
                    exact: exactHere,
                    pv: pvFor(bestSq)?.pv,
                    isBookMove: bookNext.includes(bestSq),
                  })}
                  pv={pvFor(bestSq)?.pv}
                />
                {playedSq != null && playedSq !== bestSq && scoreOf(playedSq) != null && (
                  <ExplainBlock
                    title="実戦手"
                    sq={playedSq}
                    scoreDiscs={scoreOf(playedSq)!}
                    bestScore={bestScore}
                    exact={exactHere}
                    reasons={explainMove({
                      board,
                      color: turn,
                      sq: playedSq,
                      scoreDiscs: scoreOf(playedSq)!,
                      bestScoreDiscs: bestScore,
                      bestSq,
                      exact: exactHere,
                      pv: pvFor(playedSq)?.pv,
                      isBookMove: bookNext.includes(playedSq),
                      isDeviation: deviationEntryPly === ply + 1,
                    })}
                    pv={pvFor(playedSq)?.pv}
                  />
                )}
                {playedSq != null && playedSq === bestSq && (
                  <p className="text-sm text-emerald-700 dark:text-emerald-400">
                    実戦手 {squareName(playedSq)} は最善手でした。
                  </p>
                )}
                {selectedSq != null && selectedSq !== bestSq && selectedSq !== playedSq && scoreOf(selectedSq) != null && (
                  <ExplainBlock
                    title="選択した手"
                    sq={selectedSq}
                    scoreDiscs={scoreOf(selectedSq)!}
                    bestScore={bestScore}
                    exact={exactHere}
                    reasons={explainMove({
                      board,
                      color: turn,
                      sq: selectedSq,
                      scoreDiscs: scoreOf(selectedSq)!,
                      bestScoreDiscs: bestScore,
                      bestSq,
                      exact: exactHere,
                      pv: pvFor(selectedSq)?.pv,
                      isBookMove: bookNext.includes(selectedSq),
                    })}
                    pv={pvFor(selectedSq)?.pv}
                  />
                )}
              </div>
              {/* All candidates ranked; tap to inspect */}
              <div className="mt-3 flex flex-wrap gap-1.5" aria-label="全候補手ランキング">
                {[...candidates]
                  .sort((a, b) => b.scoreDiscs - a.scoreDiscs)
                  .map((c) => {
                    const loss = Math.max(0, bestScore - c.scoreDiscs);
                    return (
                      <button
                        key={c.sq}
                        type="button"
                        aria-label={`${squareName(c.sq)} ${loss < 0.05 ? "最善" : `約${loss.toFixed(1)}石損`}${c.sq === playedSq ? " 実戦手" : ""} の理由を見る`}
                        aria-pressed={selectedSq === c.sq}
                        onClick={() => setSelectedSq(c.sq)}
                        className={`min-h-11 rounded-lg px-2 text-[13px] font-bold tabular-nums ${
                          selectedSq === c.sq
                            ? "bg-[var(--accent)] text-[var(--on-accent)]"
                            : loss < 0.5
                              ? "bg-emerald-100 text-emerald-900 dark:bg-emerald-900/50 dark:text-emerald-200"
                              : loss < 3
                                ? "bg-amber-100 text-amber-900 dark:bg-amber-900/50 dark:text-amber-200"
                                : "bg-red-100 text-red-900 dark:bg-red-900/50 dark:text-red-200"
                        }`}
                      >
                        <span className="font-mono">{squareName(c.sq)}</span>{" "}
                        {loss < 0.05 ? "0" : `-${exactHere ? Math.round(loss) : loss.toFixed(1)}`}
                        {c.sq === playedSq ? " 実" : ""}
                        {bookNext.includes(c.sq) ? " 定" : ""}
                      </button>
                    );
                  })}
              </div>
              {selectedSq != null && legal.includes(selectedSq) && (
                <button
                  type="button"
                  onClick={playSelected}
                  className="mt-2 min-h-11 w-full rounded-xl bg-[var(--accent)] text-sm font-bold text-[var(--on-accent)]"
                >
                  {branch
                    ? `${squareName(selectedSq)} を分岐で打つ`
                    : selectedSq === playedSq
                      ? `実戦手 ${squareName(selectedSq)} に進む`
                      : `${squareName(selectedSq)} から分岐を検討する`}
                </button>
              )}
            </section>
          )}
        </div>

        <div className="min-w-0 space-y-2.5">
          {/* Analysis progress / status */}
          <section className="rounded-2xl bg-[var(--surface)] p-3 shadow-sm" aria-label="解析状況">
            {progress ? (
              <div>
                <p className="text-sm font-bold">
                  全手を解析中… {progress.done} / {progress.total}手
                </p>
                <div className="mt-1.5 h-2 overflow-hidden rounded-full bg-[var(--bg)]">
                  <div
                    className="h-full bg-[var(--accent)] transition-[width]"
                    style={{ width: `${progress.total ? (progress.done / progress.total) * 100 : 0}%` }}
                  />
                </div>
              </div>
            ) : (
              <div className="flex items-center justify-between gap-2">
                <p className="text-sm font-bold">解析完了（{analyses.length}手）</p>
                <button
                  type="button"
                  onClick={() => void runAnalysis(true)}
                  className="min-h-11 rounded-lg bg-[var(--bg)] px-3 text-xs font-medium"
                >
                  再解析
                </button>
              </div>
            )}
            <p className="mt-1 text-xs text-[var(--dim)]">
              石損は中盤以前は推定、空き16マス以下の終盤は完全読みで正確です。エンジン更新（解析v4）のため、旧エンジンの保存解析は再計算されます。{saveNote}
            </p>
            <p className="mt-1 text-xs text-[var(--dim)]">{CLASS_THRESHOLDS_TEXT}</p>
          </section>

          {/* Current position */}
          <section className="rounded-2xl bg-[var(--surface)] p-3 shadow-sm" aria-label="局面の解析">
            {evalAtPly ? (
              <EvalBar evalUserDiscs={evalAtPly.value} exact={evalAtPly.exact} />
            ) : (
              <p className="text-sm text-[var(--dim)]">この局面の評価は解析中です</p>
            )}
            {branch ? (
              <div className="mt-2 text-sm">
                <p>
                  分岐: <span className="font-mono font-bold">{branch.moves.map(squareName).join(" ")}</span>
                </p>
                {branchAnalysis ? (
                  <p className="mt-1 text-[var(--dim)]">
                    最善応手{" "}
                    <span className="font-mono font-bold text-[var(--text)]">
                      {squareName(branchAnalysis.bestMove)}
                    </span>{" "}
                    ・ 読み筋{" "}
                    <span className="font-mono">
                      {branchAnalysis.pv.map((sq) => (sq < 0 ? "pass" : squareName(sq))).join(" ")}
                    </span>
                    （深さ{branchAnalysis.depth}・{branchAnalysis.exact ? "完全読み" : "推定"}）
                  </p>
                ) : (
                  <p className="mt-1 text-[var(--dim)]">{branchThinking ? "評価を計算中…" : "終局局面です"}</p>
                )}
              </div>
            ) : (
              <div className="mt-2 space-y-1 text-sm">
                {playedAnalysis && playedAnalysis.move !== "pass" && (
                  <p>
                    {playedAnalysis.ply}手目{" "}
                    <span className="font-mono font-bold">{playedAnalysis.move}</span>
                    （{playedAnalysis.color === (playerColor === BLACK ? "black" : "white") ? meLabel : oppLabel}）
                    <span className={`ml-2 rounded-md px-1.5 py-0.5 text-xs font-bold ${CLASS_STYLE[playedAnalysis.classification]}`}>
                      {playedAnalysis.classification}
                    </span>
                    <span className="ml-2 text-[var(--dim)]">
                      {playedAnalysis.lossDiscs < 0.5
                        ? "最善手です"
                        : `約${playedAnalysis.lossDiscs.toFixed(1)}石損（最善は ${playedAnalysis.bestMove}）`}
                      {playedAnalysis.exact ? "・完全読み" : "・推定"}
                    </span>
                  </p>
                )}
                {nextAnalysis && nextAnalysis.move !== "pass" ? (
                  <p className="text-[var(--dim)]">
                    次の最善手{" "}
                    <span className="font-mono font-bold text-[var(--text)]">{nextAnalysis.bestMove}</span>
                    {" "}・ 読み筋{" "}
                    <span className="font-mono">{nextAnalysis.pv.join(" ")}</span>
                    （深さ{nextAnalysis.depth}・{nextAnalysis.exact ? "完全読み" : "推定"}）
                    {bookNext.length > 0 && (
                      <>
                        {" "}・ 定石手{" "}
                        <span className="font-mono font-bold text-emerald-700 dark:text-emerald-400">
                          {bookNext.map(squareName).join(" ")}
                        </span>
                      </>
                    )}
                  </p>
                ) : ply >= total ? (
                  <p className="text-[var(--dim)]">最終局面です</p>
                ) : null}
                <p className="text-xs text-[var(--dim)]">{josekiStatusText(seqAtPly)}</p>
              </div>
            )}
            {graphPoints.length > 1 && (
              <div className="mt-2 text-[var(--text)]">
                <EvalGraph
                  points={graphPoints}
                  currentPly={branch ? branch.basePly : ply}
                  deviationPly={deviationEntryPly}
                  onSelectPly={jumpTo}
                />
                <p className="text-center text-[10px] text-[var(--dim)]">
                  形勢の推移（{meLabel}視点）・グラフをタップで局面移動
                </p>
              </div>
            )}
          </section>

          {/* Improvement report (prose, derived from the analysis) */}
          <section className="rounded-2xl bg-[var(--surface)] p-3 shadow-sm" aria-label="改善ポイントレポート">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-bold">改善ポイント</h3>
              <button
                type="button"
                disabled={!report || pastState.status === "loading"}
                onClick={() => void copyReport()}
                className="min-h-11 shrink-0 rounded-lg bg-[var(--bg)] px-3 text-xs font-medium disabled:opacity-40"
              >
                {reportCopied ? "コピーしました" : "レポートをコピー"}
              </button>
            </div>
            {!report ? (
              <p className="mt-1 text-sm text-[var(--dim)]">
                全手の解析が終わると、改善ポイントを文章でまとめます…
              </p>
            ) : (
              <div className="mt-1 space-y-3">
                {report.sections.map((section) => (
                  <div key={section.heading}>
                    <h4 className="text-sm font-bold text-[var(--accent)]">{section.heading}</h4>
                    {section.paragraphs.map((p, i) => (
                      <p key={i} className="mt-1 text-sm leading-relaxed">
                        {p}
                      </p>
                    ))}
                    {section.items && (
                      <ol className="mt-1 list-decimal space-y-2 pl-5">
                        {section.items.map((item, i) => (
                          <li key={i} className="text-sm leading-relaxed">
                            {item.text}
                            {item.jump && (
                              <button
                                type="button"
                                onClick={() => jumpTo(item.jump!.targetPly)}
                                className="ml-2 inline-flex min-h-11 items-center rounded-lg bg-[var(--bg)] px-2 align-middle text-xs font-bold text-[var(--accent)]"
                              >
                                {item.jump.label}
                              </button>
                            )}
                          </li>
                        ))}
                      </ol>
                    )}
                    {section.jumps.length > 0 && (
                      <div className="mt-1 flex flex-wrap gap-1.5">
                        {section.jumps.map((jump, i) => (
                          <button
                            key={i}
                            type="button"
                            onClick={() => jumpTo(jump.targetPly)}
                            className="min-h-11 rounded-lg bg-[var(--bg)] px-2 text-xs font-bold text-[var(--accent)]"
                          >
                            {jump.label}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
                <p className="text-xs text-[var(--dim)]">
                  ※石損は中盤以前は推定、空き16マス以下の完全読み範囲は正確な値です。
                </p>
              </div>
            )}
          </section>

          {/* Summary */}
          {summary && (
            <section className="rounded-2xl bg-[var(--surface)] p-3 shadow-sm" aria-label="感想戦サマリ">
              <h3 className="text-sm font-bold">サマリ（{meLabel}の手）</h3>
              <p className="mt-1 text-sm tabular-nums">
                総石損 <span className="font-bold">{summary.totalLoss.toFixed(1)}石</span>
                （平均 {summary.avgLoss.toFixed(2)}石/手）・ 最善手率{" "}
                <span className="font-bold">{Math.round(summary.bestRate * 100)}%</span>
                （{summary.userMoves}手中）
              </p>
              <p className="mt-1 text-sm tabular-nums text-[var(--dim)]">
                最善{summary.classCounts.最善} ・ 好手{summary.classCounts.好手} ・ 疑問手
                {summary.classCounts.疑問手} ・ 悪手{summary.classCounts.悪手} ・ 大悪手
                {summary.classCounts.大悪手}
              </p>
              <p className="mt-1 text-sm tabular-nums text-[var(--dim)]">
                石損内訳: 序盤（1-20手）{summary.phaseLoss.opening.toFixed(1)} ・ 中盤（21-40手）
                {summary.phaseLoss.middlegame.toFixed(1)} ・ 終盤（41手以降）
                {summary.phaseLoss.endgame.toFixed(1)}
              </p>
              <p className="mt-1 text-sm">
                定石: {josekiStatusText(replay.playedSquares)}
                {deviationAnalysis && deviationAnalysis.move !== "pass" && (
                  <span className="text-[var(--dim)]">
                    {" "}・ 外れた手 {deviationAnalysis.move} は{deviationAnalysis.classification}
                    （約{deviationAnalysis.lossDiscs.toFixed(1)}石損{deviationAnalysis.exact ? "・完全読み" : "・推定"}）
                  </span>
                )}
              </p>
              {summary.turningPoint && (
                <button
                  type="button"
                  onClick={() => jumpTo(summary.turningPoint!.ply - 1)}
                  className="mt-2 block min-h-11 w-full rounded-xl bg-amber-50 px-3 py-2 text-left text-sm dark:bg-amber-900/30"
                >
                  勝敗を分けた手: {summary.turningPoint.ply}手目{" "}
                  <span className="font-mono font-bold">{summary.turningPoint.move}</span> で形勢が{" "}
                  {formatDiscs(summary.turningPoint.evalBeforeUserDiscs)} →{" "}
                  {formatDiscs(summary.turningPoint.evalAfterUserDiscs)}石に逆転（タップで局面へ）
                </button>
              )}
              <h4 className="mt-3 text-sm font-bold">最大の悪手トップ3</h4>
              {summary.worst.length === 0 && (
                <p className="mt-1 text-sm text-[var(--dim)]">0.5石以上損した手はありませんでした</p>
              )}
              <ul className="mt-1 divide-y divide-[var(--border)]">
                {summary.worst.map((a) => (
                  <li key={a.ply}>
                    <button
                      type="button"
                      onClick={() => jumpTo(a.ply - 1)}
                      className="flex min-h-11 w-full flex-wrap items-center gap-x-2 py-1.5 text-left text-sm"
                    >
                      <span className="font-medium">{a.ply}手目</span>
                      <span className="font-mono font-bold">{a.move}</span>
                      <span className={`rounded-md px-1.5 py-0.5 text-xs font-bold ${CLASS_STYLE[a.classification]}`}>
                        {a.classification}
                      </span>
                      <span className="tabular-nums text-[var(--dim)]">
                        約{a.lossDiscs.toFixed(1)}石損 ・ 最善は {a.bestMove}
                        {a.exact ? "（完全読み）" : "（推定）"}
                      </span>
                      <span className="block w-full text-[13px] leading-relaxed text-[var(--dim)]">
                        {explainMove({
                          board: replay.boards[a.ply - 1]!,
                          color: a.color === "black" ? BLACK : WHITE,
                          sq: parseSquare(a.move),
                          scoreDiscs: a.playedDiscs,
                          bestScoreDiscs: a.bestDiscs,
                          bestSq: a.bestMove ? parseSquare(a.bestMove) : null,
                          exact: a.exact,
                          isDeviation: deviationEntryPly === a.ply,
                          isBookMove: josekiStatus(
                            kifu
                              .slice(0, a.ply - 1)
                              .filter((e) => e !== "pass")
                              .map(parseSquare),
                          ).nextBookMoves.includes(parseSquare(a.move)),
                        })
                          .slice(0, 2)
                          .join("。")}
                        。タップで局面と読み筋へ
                      </span>
                    </button>
                    {(onTrainDrill || onRetryGame) && (
                      <div className="flex gap-2 pb-2">
                        {onTrainDrill && (
                          <button
                            type="button"
                            aria-label={`${a.ply}手目の局面で訓練する`}
                            onClick={() => {
                              const moveNo = kifu
                                .slice(0, a.ply)
                                .filter((e) => e !== "pass").length;
                              const boardBefore = replay.boards[a.ply - 1]!;
                              onTrainDrill({
                                id: `own:${kifu.join(" ")}|${playerColor}|${a.ply}`,
                                category: categoryForMistake(a, moveNo, boardBefore, playerColor),
                                source: "own",
                                board: [...boardBefore],
                                color: playerColor,
                                context: `感想戦の悪手・${moveNo}手目`,
                                prompt: "この局面で最善手を選んでください",
                                candidates: a.candidates
                                  .map((c) => ({ move: parseSquare(c.move), scoreDiscs: c.scoreDiscs }))
                                  .filter((c) => c.move >= 0),
                                bestMove: a.bestMove ? parseSquare(a.bestMove) : null,
                                exact: a.exact,
                                playedMove: parseSquare(a.move),
                                playedLoss: a.lossDiscs,
                                phase: phaseOfMoveNo(moveNo),
                                pv: a.pv,
                                kifuPrefix: kifu.slice(0, a.ply - 1),
                              });
                            }}
                            className="min-h-11 flex-1 rounded-xl bg-[var(--accent)] px-3 text-sm font-bold text-[var(--on-accent)]"
                          >
                            この局面で訓練
                          </button>
                        )}
                        {onRetryGame && (
                          <button
                            type="button"
                            aria-label={`${a.ply}手目の局面からAIと対戦する`}
                            onClick={() =>
                              onRetryGame({
                                board: [...replay.boards[a.ply - 1]!],
                                color: playerColor,
                                kifuPrefix: kifu.slice(0, a.ply - 1),
                              })
                            }
                            className="min-h-11 flex-1 rounded-xl border-2 border-[var(--accent)] px-3 text-sm font-bold text-[var(--accent)]"
                          >
                            この局面からAIと対戦
                          </button>
                        )}
                      </div>
                    )}
                  </li>
                ))}
              </ul>
            </section>
          )}

          {/* Move timeline */}
          <section className="rounded-2xl bg-[var(--surface)] p-3 shadow-sm" aria-label="手のタイムライン">
            <h3 className="text-sm font-bold">全手</h3>
            <ol className="mt-2 grid grid-cols-2 gap-1 sm:grid-cols-3">
              {kifu.map((entry, i) => {
                const a = analyses[i];
                const isUser = replay.turns[i] === playerColor;
                const isDeviation = deviationEntryPly === i + 1;
                return (
                  <li key={i}>
                    <button
                      type="button"
                      onClick={() => jumpTo(i + 1)}
                      aria-label={`${i + 1}手目 ${entry}${a ? ` ${a.classification} 約${a.lossDiscs.toFixed(1)}石損` : ""}${isDeviation ? " 定石から外れた手" : ""}`}
                      className={`flex min-h-11 w-full items-center gap-1 rounded-lg px-2 text-left text-[13px] tabular-nums ${
                        !branch && ply === i + 1 ? "bg-[#e7f1ea] font-bold dark:bg-[#1e3328]" : "bg-[var(--bg)]"
                      }`}
                    >
                      <span className="text-[var(--dim)]">{i + 1}.</span>
                      <span className="font-mono font-bold">{entry}</span>
                      <span className="text-[10px] text-[var(--dim)]">{isUser ? meLabel : oppLabel}</span>
                      {isDeviation && (
                        <span className="rounded bg-amber-600 px-1 text-[10px] font-bold text-white">定石外れ</span>
                      )}
                      {a && entry !== "pass" && (
                        <span className={`ml-auto rounded px-1 text-[10px] font-bold ${CLASS_STYLE[a.classification]}`}>
                          {a.classification}
                          {a.lossDiscs >= 0.5 ? ` -${a.lossDiscs.toFixed(1)}` : ""}
                        </span>
                      )}
                    </button>
                  </li>
                );
              })}
            </ol>
          </section>
        </div>
      </div>
    </div>
  );
}

function ExplainBlock({
  title,
  sq,
  scoreDiscs,
  bestScore,
  exact,
  reasons,
  pv,
}: {
  title: string;
  sq: number;
  scoreDiscs: number;
  bestScore: number;
  exact: boolean;
  reasons: string[];
  pv?: number[];
}) {
  const loss = Math.max(0, bestScore - scoreDiscs);
  const fmt = (v: number) => {
    const r = exact ? Math.round(v) : Math.round(v * 10) / 10;
    const s = exact || Number.isInteger(r) ? String(r) : r.toFixed(1);
    return r > 0 ? `+${s}` : s;
  };
  return (
    <div>
      <p className="text-sm">
        <span className="font-bold">{title}</span>{" "}
        <span className="font-mono font-bold">{squareName(sq)}</span>{" "}
        <span className="tabular-nums text-[var(--dim)]">
          評価値 {fmt(scoreDiscs)}石{exact ? "（完全読み）" : "（推定）"}
          {loss >= 0.05 ? ` ・ 最善より約${exact ? Math.round(loss) : loss.toFixed(1)}石損` : " ・ 最善"}
        </span>
      </p>
      <ul className="mt-1 list-disc space-y-0.5 pl-5 text-sm leading-relaxed">
        {reasons.map((r, i) => (
          <li key={i}>{r}</li>
        ))}
      </ul>
      {pv && pv.length > 1 && (
        <p className="mt-1 text-[13px] text-[var(--dim)]">
          読み筋（最善応酬）:{" "}
          <span className="font-mono">{pv.map((s) => (s < 0 ? "pass" : squareName(s))).join(" ")}</span>
        </p>
      )}
    </div>
  );
}

function NavButton({ label, onClick, disabled }: { label: string; onClick: () => void; disabled?: boolean }) {
  return (
    <button
      type="button"
      aria-label={label}
      onClick={onClick}
      disabled={disabled}
      className="h-12 rounded-xl bg-[var(--surface)] text-[15px] font-bold shadow-sm disabled:opacity-40"
    >
      {label}
    </button>
  );
}
