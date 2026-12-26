import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { SafeAreaTopScrim } from "@hatch/space-sdk/client";
import { api } from "./api";
import {
BLACK,
WHITE,
analyzePositionAsync,
applyMove,
chooseMoveAsync,
countStones,
hintMoveAsync,
initialBoard,
legalMoves,
opponent,
scoreToDiscs,
squareName,
type AiLevel,
type Color,
type PositionAnalysis,
type SearchProgress,
} from "./othello";
import { Board, EvalBar, EvalGraph, formatDiscs, type EvalPoint } from "./board";
import { JOSEKI_STATS, josekiStatus, josekiStatusText, nextBookMoves, parseSquare } from "./joseki";
import { CLASS_THRESHOLDS_TEXT, classifyLoss, type MoveClass } from "./analysis";
import { Review, type ReviewGame } from "./review";
import { Training } from "./training";
import type { Drill, RetryGameRequest } from "./training-core";
import { HistoryPanel } from "./history-panel";
import { PvpGame } from "./pvp";

type Level = AiLevel;
type Phase = "setup" | "playing" | "finished";

const LEVEL_INFO: Record<Level, { name: string; chip: string; short: string; desc: string }> = {
  5: {
    name: "あなたと同じレベル",
    chip: "同じレベル",
    short: "クエスト棋譜の石損分布で校正",
    desc: "あなたのオセロクエスト5分対局の石損分布（序中盤は堅く、終盤は普段正確だが時々大きく取りこぼす傾向）に合わせて校正したAIです。外部レート相当を保証するものではないので、実際の手応えは対戦して確かめてください",
  },
  1: { name: "Lv1 初級", chip: "Lv1 初級", short: "肩慣らしに", desc: "浅い読み＋ときどきミス。肩慣らしに" },
  2: { name: "Lv2 中級", chip: "Lv2 中級", short: "基本の手筋", desc: "角と着手数を意識する基本の手筋" },
  3: { name: "Lv3 上級", chip: "Lv3 上級", short: "空き16から完全読み", desc: "深い読み＋空き16マスから終盤完全読み（17マスでも挑戦）" },
  4: { name: "Lv4 最強", chip: "Lv4 最強", short: "空き18から完全読み", desc: "最深の読み＋空き18マスから完全読み（20マスまで挑戦）。1手数秒かかることがあります" },
};

type View = "game" | "history";
type Tab = "game" | "training" | "history";

interface Snapshot {
  board: number[];
  turn: Color;
  lastMove: number | null;
  kifu: string[];
}

interface FeedbackInfo {
  move: string;
  lossDiscs: number;
  bestMove: string;
  classification: MoveClass;
  exact: boolean;
  joseki: boolean;
  pending?: boolean;
}

interface AiInfo {
  move: string;
  depth: number;
  evalUserDiscs: number | null;
  exact: boolean;
  pv: string[];
  source?: string;
}

interface ResultInfo {
  outcome: "win" | "lose" | "draw";
  black: number;
  white: number;
  resigned: boolean;
}

const delay = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

export function App() {
  const queryClient = useQueryClient();
  const [phase, setPhase] = useState<Phase>("setup");
  const [playerColor, setPlayerColor] = useState<Color>(BLACK);
  const [level, setLevel] = useState<Level>(3);
  const [board, setBoard] = useState<number[]>(() => Array.from(initialBoard()));
  const [turn, setTurn] = useState<Color>(BLACK);
  const [lastMove, setLastMove] = useState<number | null>(null);
  const [flipped, setFlipped] = useState<number[]>([]);
  const [kifu, setKifu] = useState<string[]>([]);
  const [past, setPast] = useState<Snapshot[]>([]);
  const [notice, setNotice] = useState("");
  const [thinking, setThinking] = useState(false);
  const [showLegal, setShowLegal] = useState(true);
  const [hint, setHint] = useState<{ sq: number; score: number; exact: boolean; pv: string[]; depth: number } | null>(null);
  const [hintThinking, setHintThinking] = useState(false);
  const [result, setResult] = useState<ResultInfo | null>(null);
  const [confirmResign, setConfirmResign] = useState(false);
  const [confirmRestart, setConfirmRestart] = useState(false);
  const [copied, setCopied] = useState("");
  const [recordError, setRecordError] = useState(false);
  // History row id of the just-finished game, so the review can save its
  // one-sentence commentary back to that row.
  const [recordedGameId, setRecordedGameId] = useState<number | null>(null);
  // Learning mode: thinking display (persisted; OFF for serious games).
  const [showThinking, setShowThinking] = useState<boolean>(() => {
    try {
      return localStorage.getItem("othello-show-thinking") !== "off";
    } catch {
      return true;
    }
  });
  const [positionAnalysis, setPositionAnalysis] = useState<{ ply: number; analysis: PositionAnalysis } | null>(null);
  const [analysisThinking, setAnalysisThinking] = useState(false);
  const [feedback, setFeedback] = useState<FeedbackInfo | null>(null);
  const [aiInfo, setAiInfo] = useState<AiInfo | null>(null);
  const [aiProgress, setAiProgress] = useState<AiInfo | null>(null);
  const [evalPoints, setEvalPoints] = useState<EvalPoint[]>([]);
  const [view, setView] = useState<View>("game");
  const [confirmSetup, setConfirmSetup] = useState(false);
  const [confirmTab, setConfirmTab] = useState<Tab | null>(null);
  const [reviewGame, setReviewGame] = useState<ReviewGame | null>(null);
  const [trainingOpen, setTrainingOpen] = useState(false);
  const [pendingDrill, setPendingDrill] = useState<Drill | null>(null);
  const [trainingKey, setTrainingKey] = useState(0);
  // True when the game started from a generated position with no kifu
  // prefix: review/joseki/kifu-from-start do not apply to such a game.
  const [customStart, setCustomStart] = useState(false);
  // Opponent choice on the setup screen: AI, or human-vs-human on this
  // device (pass & play). The pvp game keeps its own state in PvpGame and
  // stays mounted (hidden) across tab switches so it is never lost.
  const [opponentMode, setOpponentMode] = useState<"ai" | "pvp">("ai");
  const [pvpBlackName, setPvpBlackName] = useState<string>(() => {
    try { return localStorage.getItem("othello-pvp-black") ?? ""; } catch { return ""; }
  });
  const [pvpWhiteName, setPvpWhiteName] = useState<string>(() => {
    try { return localStorage.getItem("othello-pvp-white") ?? ""; } catch { return ""; }
  });
  const [pvpGame, setPvpGame] = useState<{ black: string; white: string; key: number } | null>(null);
  // Set by PvpGame while an unfinished game would be lost by discarding it.
  const pvpActiveRef = useRef(false);
  // Retry game waiting for the user to confirm discarding that pvp game.
  const [pendingRetry, setPendingRetry] = useState<RetryGameRequest | null>(null);
  // Candidate PV preview: replay a top-3 candidate's best-response line on
  // the board before committing to the move.
  const [pvPreview, setPvPreview] = useState<{
    move: number; pv: number[]; rank: number; step: number; playing: boolean;
  } | null>(null);
  const boardWrapRef = useRef<HTMLDivElement>(null);
  const [lastMover, setLastMover] = useState<Color | null>(null);
  const pendingFeedbackRef = useRef<{ board: number[]; sq: number; historyBefore: number[] } | null>(null);

  const showThinkingRef = useRef(showThinking);
  useEffect(() => {
    showThinkingRef.current = showThinking;
    try {
      localStorage.setItem("othello-show-thinking", showThinking ? "on" : "off");
    } catch {
      // storage unavailable; toggle still works for this session
    }
  }, [showThinking]);

  useEffect(() => {
    setPvPreview(null);
  }, [board, turn, phase, showThinking, view, trainingOpen, reviewGame, pvpGame]);
  useEffect(() => {
    setPendingRetry(null);
  }, [view, trainingOpen, reviewGame]);
  useEffect(() => {
    if (!pvPreview?.playing) return;
    const t = setInterval(() => {
      setPvPreview((prev) => {
        if (!prev) return prev;
        if (prev.step >= prev.pv.length) return { ...prev, playing: false };
        return { ...prev, step: prev.step + 1, playing: prev.step + 1 < prev.pv.length };
      });
    }, 900);
    return () => clearInterval(t);
  }, [pvPreview?.playing]);

  const gameTokenRef = useRef(0);
  const recordedRef = useRef(false);

  const recordGame = useMutation({
    mutationFn: (args: Parameters<typeof api.recordGame>[0]) => api.recordGame(args),
    onSuccess: (data, variables) => {
      setRecordError(false);
      setRecordedGameId(data.id);
      // If the review was opened before the record landed, backfill the
      // game id so its commentary still saves to this history row.
      setReviewGame((prev) =>
        prev && prev.gameId == null && prev.kifu.join(" ") === variables.kifu
          ? { ...prev, gameId: data.id }
          : prev,
      );
      void queryClient.invalidateQueries({ queryKey: ["history"] });
    },
    onError: () => setRecordError(true),
  });
  const counts = useMemo(() => countStones(Int8Array.from(board)), [board]);
  const myLegal = useMemo(
    () =>
      phase === "playing" && turn === playerColor && !thinking
        ? legalMoves(Int8Array.from(board), playerColor)
        : [],
    [board, phase, turn, playerColor, thinking],
  );

  const playedSquares = useMemo(
    () => kifu.filter((k) => k !== "pass").map(parseSquare),
    [kifu],
  );

  function upsertEvalPoint(ply: number, evalUserDiscs: number) {
    setEvalPoints((pts) => {
      const next = pts.filter((pt) => pt.ply !== ply);
      next.push({ ply, evalUserDiscs });
      return next.sort((a, b) => a.ply - b.ply);
    });
  }

  function resetThinking() {
    setPositionAnalysis(null);
    setAnalysisThinking(false);
    setFeedback(null);
    setAiInfo(null);
    setAiProgress(null);
    setEvalPoints([]);
    pendingFeedbackRef.current = null;
  }

  function startGame(color: Color, lv: Level) {
    setPvpGame(null);
    gameTokenRef.current++;
    recordedRef.current = false;
    setRecordedGameId(null);
    setCustomStart(false);
    setLastMover(null);
    setPlayerColor(color);
    setLevel(lv);
    setBoard(Array.from(initialBoard()));
    setTurn(BLACK);
    setLastMove(null);
    setFlipped([]);
    setKifu([]);
    setPast([]);
    setNotice(color === BLACK ? "あなたの番です（黒）" : "AI（黒）の番です");
    setThinking(false);
    setHint(null);
    setResult(null);
    setConfirmResign(false);
    setConfirmRestart(false);
    setRecordError(false);
    resetThinking();
    setReviewGame(null);
    setPhase("playing");
  }

  function backToSetup() {
    const played = kifu.filter((k) => k !== "pass").length;
    if (phase === "playing" && played >= 1 && !confirmSetup) {
      setConfirmSetup(true);
      setConfirmResign(false);
      setConfirmRestart(false);
      return;
    }
    setConfirmSetup(false);
    setView("game");
    gameTokenRef.current++;
    setRecordedGameId(null);
    setCustomStart(false);
    setLastMover(null);
    setThinking(false);
    setHint(null);
    setResult(null);
    setConfirmResign(false);
    setConfirmRestart(false);
    setBoard(Array.from(initialBoard()));
    setTurn(BLACK);
    setLastMove(null);
    setFlipped([]);
    setKifu([]);
    setPast([]);
    setNotice("");
    resetThinking();
    setReviewGame(null);
    setPhase("setup");
  }

  /** Retry game, asking first when it would discard a pvp game in progress. */
  function requestRetryGame(req: RetryGameRequest) {
    if (pvpActiveRef.current) setPendingRetry(req);
    else startRetryGame(req);
  }

  /** Restart a real game from a drill/review position (リトライ対局). */
  function startRetryGame(req: RetryGameRequest) {
    setPvpGame(null);
    gameTokenRef.current++;
    // Without a kifu prefix the game cannot be replayed from the initial
    // position, so it is not recorded in history (review would break).
    recordedRef.current = !req.kifuPrefix;
    setRecordedGameId(null);
    setCustomStart(!req.kifuPrefix);
    setLastMover(null);
    setPlayerColor(req.color);
    setBoard([...req.board]);
    setTurn(req.color);
    const prefix = req.kifuPrefix ?? [];
    const lastEntry = [...prefix].reverse().find((k) => k !== "pass");
    setLastMove(lastEntry ? parseSquare(lastEntry) : null);
    setFlipped([]);
    setKifu(prefix);
    setPast([]);
    setNotice(
      req.kifuPrefix
        ? "リトライ対局です。あなたの番です"
        : "リトライ対局です（生成局面のため履歴には保存されません）。あなたの番です",
    );
    setThinking(false);
    setHint(null);
    setResult(null);
    setConfirmResign(false);
    setConfirmRestart(false);
    setRecordError(false);
    resetThinking();
    setReviewGame(null);
    setTrainingOpen(false);
    setPendingDrill(null);
    setPhase("playing");
  }

  /** Apply a move by `mover`, then resolve pass / game end / next turn. */
  function applyAndAdvance(current: Snapshot, sq: number, mover: Color) {
    const { board: nextBoard, flipped: flips } = applyMove(Int8Array.from(current.board), sq, mover);
    const nextArr = Array.from(nextBoard);
    const nextKifu = [...current.kifu, squareName(sq)];
    setPast((p) => [...p, current]);
    setBoard(nextArr);
    setLastMove(sq);
    setLastMover(mover);
    setFlipped(flips);
    setHint(null);
    setConfirmResign(false);
    setConfirmRestart(false);

    const opp = opponent(mover);
    const oppMoves = legalMoves(nextBoard, opp);
    const moverMoves = legalMoves(nextBoard, mover);
    const c = countStones(nextBoard);

    if (oppMoves.length === 0 && moverMoves.length === 0) {
      setKifu(nextKifu);
      setTurn(opp);
      const playerCount = playerColor === BLACK ? c.black : c.white;
      const aiCount = playerColor === BLACK ? c.white : c.black;
      setResult({
        outcome: playerCount > aiCount ? "win" : playerCount < aiCount ? "lose" : "draw",
        black: c.black,
        white: c.white,
        resigned: false,
      });
      setNotice("終局しました");
      setPhase("finished");
      return;
    }
    if (oppMoves.length === 0) {
      // Opponent passes; mover plays again.
      setKifu([...nextKifu, "pass"]);
      setTurn(mover);
      setNotice(
        opp === playerColor
          ? "あなたは打てる場所がないためパスです。AIが続けます"
          : "AIは打てる場所がないためパスです。あなたの番です",
      );
      return;
    }
    setKifu(nextKifu);
    setTurn(opp);
    setNotice(opp === playerColor ? "あなたの番です" : "AIの番です");
  }

  function onCellClick(sq: number) {
    if (phase !== "playing" || turn !== playerColor || thinking) return;
    if (!myLegal.includes(sq)) return;
    if (showThinking) {
      const historyBefore = playedSquares;
      const isJoseki = nextBookMoves(historyBefore).includes(sq);
      const ply = historyBefore.length;
      if (positionAnalysis && positionAnalysis.ply === ply) {
        const a = positionAnalysis.analysis;
        const played = a.candidates.find((c) => c.move === sq);
        const playedDiscs = played ? played.scoreDiscs : a.scoreDiscs;
        const loss = Math.max(0, a.scoreDiscs - playedDiscs);
        setFeedback({
          move: squareName(sq),
          lossDiscs: loss,
          bestMove: squareName(a.bestMove),
          classification: classifyLoss(loss),
          exact: a.exact,
          joseki: isJoseki,
        });
        upsertEvalPoint(ply + 1, playedDiscs);
      } else {
        // Moved before the candidate analysis finished: analyze the pre-move
        // position after the AI reply so the two searches never compete.
        pendingFeedbackRef.current = { board: [...board], sq, historyBefore };
        setFeedback({
          move: squareName(sq), lossDiscs: 0, bestMove: "", classification: "最善",
          exact: false, joseki: isJoseki, pending: true,
        });
      }
      setPositionAnalysis(null);
    }
    applyAndAdvance({ board, turn, lastMove, kifu }, sq, playerColor);
  }

  // Candidate analysis on the user's turn (learning mode). Generation-guarded
  // by the effect cleanup so a stale position's result is never shown.
  useEffect(() => {
    if (!showThinking || phase !== "playing" || turn !== playerColor || thinking) return;
    if (view !== "game" || trainingOpen || reviewGame) return;
    let cancelled = false;
    const ply = playedSquares.length;
    const boardSnapshot = [...board];
    setAnalysisThinking(true);
    void (async () => {
      try {
        const pending = pendingFeedbackRef.current;
        if (pending) {
          pendingFeedbackRef.current = null;
          const pre = await analyzePositionAsync(Int8Array.from(pending.board), playerColor, { budgetMs: 400, maxDepth: 10, isCancelled: () => cancelled });
          if (cancelled) return;
          const played = pre.candidates.find((c) => c.move === pending.sq);
          const playedDiscs = played ? played.scoreDiscs : pre.scoreDiscs;
          const loss = Math.max(0, pre.scoreDiscs - playedDiscs);
          setFeedback({
            move: squareName(pending.sq),
            lossDiscs: loss,
            bestMove: squareName(pre.bestMove),
            classification: classifyLoss(loss),
            exact: pre.exact,
            joseki: nextBookMoves(pending.historyBefore).includes(pending.sq),
          });
          upsertEvalPoint(pending.historyBefore.length + 1, playedDiscs);
        }
        const analysis = await analyzePositionAsync(Int8Array.from(boardSnapshot), playerColor, { budgetMs: 450, maxDepth: 10, isCancelled: () => cancelled });
        if (cancelled) return;
        setPositionAnalysis({ ply, analysis });
        upsertEvalPoint(ply, analysis.scoreDiscs);
      } catch {
        // Analysis is advisory; a failure just leaves the panel without candidates.
      } finally {
        if (!cancelled) setAnalysisThinking(false);
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [showThinking, phase, turn, playerColor, thinking, board, view, trainingOpen, reviewGame]);

  // AI turn.
  useEffect(() => {
    if (phase !== "playing" || turn === playerColor) return;
    // Pause while another tab is shown so the board never changes unseen;
    // the effect reruns on return and the AI moves then.
    if (view !== "game" || trainingOpen || reviewGame) return;
    const token = gameTokenRef.current;
    const snapshot: Snapshot = { board, turn, lastMove, kifu };
    let cancelled = false;
    setThinking(true);
    void (async () => {
      // Brief pause so the player's move registers; a forced move (only one
      // legal move) is played almost immediately instead of waiting.
      await delay(legalMoves(Int8Array.from(snapshot.board), turn).length === 1 ? 80 : 350);
      if (cancelled || token !== gameTokenRef.current) return;
      try {
        const history = snapshot.kifu.filter((k) => k !== "pass").map(parseSquare);
        const choice = await chooseMoveAsync(Int8Array.from(snapshot.board), turn, level, {
          history: customStart ? undefined : history,
          isCancelled: () => cancelled || token !== gameTokenRef.current,
          onProgress: showThinkingRef.current
            ? (prog: SearchProgress) => {
                if (cancelled || token !== gameTokenRef.current) return;
                setAiProgress({
                  move: squareName(prog.move),
                  depth: prog.depth,
                  evalUserDiscs: -scoreToDiscs(prog.score, prog.exact),
                  exact: prog.exact,
                  pv: prog.pv.map((sq) => (sq < 0 ? "pass" : squareName(sq))),
                });
              }
            : undefined,
        });
        if (cancelled || token !== gameTokenRef.current) return;
        setThinking(false);
        setAiProgress(null);
        if (showThinkingRef.current) {
          const reliable = choice.source !== "forced" && choice.source !== "random";
          const evalUser = reliable ? -scoreToDiscs(choice.score, choice.exact) : null;
          setAiInfo({
            move: squareName(choice.move),
            depth: choice.depthReached,
            evalUserDiscs: evalUser,
            exact: choice.exact,
            pv: (choice.pv ?? [choice.move]).map((sq) => (sq < 0 ? "pass" : squareName(sq))),
            source: choice.source,
          });
          if (evalUser != null) upsertEvalPoint(history.length, evalUser);
        }
        applyAndAdvance(snapshot, choice.move, turn);
      } catch {
        if (!cancelled && token === gameTokenRef.current) {
          setThinking(false);
          setNotice("AIの思考でエラーが発生しました。再対局してください");
        }
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, turn, board, playerColor, level, view, trainingOpen, reviewGame]);

  // Record finished game once.
  useEffect(() => {
    if (phase !== "finished" || !result || recordedRef.current) return;
    recordedRef.current = true;
    recordGame.mutate({
      level,
      playerColor: playerColor === BLACK ? "black" : "white",
      result: result.outcome,
      blackCount: result.black,
      whiteCount: result.white,
      kifu: kifu.join(" "),
      resigned: result.resigned,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, result]);

  // Two-step confirmations (resign / restart) expire after 3 seconds.
  useEffect(() => {
    if (!confirmResign && !confirmRestart && !confirmSetup) return;
    const t = setTimeout(() => {
      setConfirmResign(false);
      setConfirmRestart(false);
      setConfirmSetup(false);
    }, 3000);
    return () => clearTimeout(t);
  }, [confirmResign, confirmRestart, confirmSetup]);

  function undo() {
    if (phase !== "playing") return;
    // Most recent snapshot where it was the player's turn, before their last move.
    for (let i = past.length - 1; i >= 0; i--) {
      const snap = past[i]!;
      if (snap.turn === playerColor && snap.kifu.length < kifu.length) {
        gameTokenRef.current++;
        setThinking(false);
        setBoard(snap.board);
        setTurn(snap.turn);
        setLastMove(snap.lastMove);
        setLastMover(snap.lastMove != null ? opponent(snap.turn) : null);
        setFlipped([]);
        setKifu(snap.kifu);
        setPast(past.slice(0, i));
        setHint(null);
        setConfirmResign(false);
        setConfirmRestart(false);
        setFeedback(null);
        setAiInfo(null);
        setAiProgress(null);
        setPositionAnalysis(null);
        pendingFeedbackRef.current = null;
        setEvalPoints((pts) => pts.filter((pt) => pt.ply <= snap.kifu.filter((k) => k !== "pass").length));
        setNotice("待ったしました。あなたの番です");
        return;
      }
    }
  }
  const canUndo =
    phase === "playing" && past.some((s) => s.turn === playerColor && s.kifu.length < kifu.length);

  async function showHint() {
    if (phase !== "playing" || turn !== playerColor || thinking || hintThinking) return;
    setHintThinking(true);
    try {
      const choice = await hintMoveAsync(Int8Array.from(board), playerColor);
      setHint({
        sq: choice.move,
        score: choice.score,
        exact: choice.exact,
        pv: (choice.pv ?? [choice.move]).map((sq) => (sq < 0 ? "pass" : squareName(sq))),
        depth: choice.depthReached,
      });
    } catch {
      setNotice("ヒントの計算に失敗しました");
    } finally {
      setHintThinking(false);
    }
  }

  function resign() {
    if (!confirmResign) {
      setConfirmResign(true);
      setConfirmRestart(false);
      return;
    }
    gameTokenRef.current++;
    setThinking(false);
    setConfirmResign(false);
    setConfirmRestart(false);
    setResult({ outcome: "lose", black: counts.black, white: counts.white, resigned: true });
    setNotice("投了しました");
    setPhase("finished");
  }

  async function copyText(text: string, label: string) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    setCopied(label);
    setTimeout(() => setCopied(""), 2000);
  }

  function restart() {
    const played = kifu.filter((k) => k !== "pass").length;
    if (phase === "playing" && played >= 1 && !confirmRestart) {
      setConfirmRestart(true);
      setConfirmResign(false);
      return;
    }
    startGame(playerColor, level);
  }

  const playerCount = playerColor === BLACK ? counts.black : counts.white;
  const aiCount = playerColor === BLACK ? counts.white : counts.black;
  const kifuText = kifu.join(" ");
  const playedMoves = kifu.filter((k) => k !== "pass");
  const lastPlayed = playedMoves[playedMoves.length - 1];
  // Kifu entries (passes included) alternate colors starting with black, so
  // the mover's color comes from the entry index, not the played-move count.
  const lastEntryIndex = kifu.length - 1 - [...kifu].reverse().findIndex((k) => k !== "pass");
  const lastMoverColor: Color = lastMover ?? (lastEntryIndex % 2 === 0 ? BLACK : WHITE);
  const lastMoveInfo = lastPlayed
    ? `${lastMoverColor === playerColor ? "あなた" : "AI"}: ${lastPlayed} ・ ${playedMoves.length}手目`
    : null;

  // --- Thinking display derived values ---
  const joseki = josekiStatus(playedSquares);
  const bookNextMoves = !customStart && phase === "playing" && turn === playerColor ? joseki.nextBookMoves : [];
  const boardMarkers: Record<number, { label: string; kind: "candidate" | "joseki" | "best" }> = {};
  if (showThinking && phase === "playing") {
    for (const sq of bookNextMoves) boardMarkers[sq] = { label: "定", kind: "joseki" };
    if (positionAnalysis && turn === playerColor) {
      positionAnalysis.analysis.candidates.slice(0, 3).forEach((c, i) => {
        boardMarkers[c.move] = { label: String(i + 1), kind: "candidate" };
      });
    }
  }
  // Board state while previewing a candidate's PV (null = live position).
  const previewState = useMemo(() => {
    if (!pvPreview) return null;
    let b = board;
    let side: Color = playerColor;
    let last: number | null = lastMove;
    let flips: number[] = [];
    for (let i = 0; i < pvPreview.step && i < pvPreview.pv.length; i++) {
      const e = pvPreview.pv[i]!;
      if (e >= 0) {
        const res = applyMove(Int8Array.from(b), e, side);
        b = Array.from(res.board);
        flips = res.flipped;
        last = e;
      } else {
        flips = [];
      }
      side = opponent(side);
    }
    return { board: b, lastMove: last, flipped: flips };
  }, [pvPreview, board, lastMove, playerColor]);

  function openPvPreview(move: number, pv: number[], rank: number) {
    setPvPreview({ move, pv, rank, step: 0, playing: false });
    const el = boardWrapRef.current;
    if (el) {
      const rect = el.getBoundingClientRect();
      if (rect.top < 90 || rect.bottom > window.innerHeight) {
        window.scrollTo({ top: rect.top + window.scrollY - 96, behavior: "smooth" });
      }
    }
  }

  const currentEval: { value: number; exact: boolean } | null =
    positionAnalysis && turn === playerColor && phase === "playing"
      ? { value: positionAnalysis.analysis.scoreDiscs, exact: positionAnalysis.analysis.exact }
      : aiProgress?.evalUserDiscs != null
        ? { value: aiProgress.evalUserDiscs, exact: aiProgress.exact }
        : aiInfo?.evalUserDiscs != null
          ? { value: aiInfo.evalUserDiscs, exact: aiInfo.exact }
          : evalPoints.length > 0
            ? { value: evalPoints[evalPoints.length - 1]!.evalUserDiscs, exact: false }
            : null;

  const activeTab: Tab = trainingOpen ? "training" : view;
  function goTab(tab: Tab) {
    // Leaving training (session lost) or review (analysis cancelled) by an
    // accidental thumb tap is guarded with a two-step confirm on the tab.
    const leavingWork =
      (trainingOpen && tab !== "training") || (reviewGame != null && tab !== activeTab);
    if (leavingWork && confirmTab !== tab) {
      setConfirmTab(tab);
      setTimeout(() => setConfirmTab((c) => (c === tab ? null : c)), 3000);
      return;
    }
    setConfirmTab(null);
    window.scrollTo(0, 0);
    if (tab === "training") {
      setReviewGame(null);
      setTrainingOpen(true);
      return;
    }
    setTrainingOpen(false);
    setPendingDrill(null);
    setReviewGame(null);
    setView(tab);
  }
  const bottomNav = <BottomNav active={activeTab} confirmTab={confirmTab} onSelect={goTab} />;
  const pvpVisible = pvpGame != null && activeTab === "game" && !reviewGame;
  const pvpElement = pvpGame ? (
    <div className={pvpVisible ? "" : "hidden"} aria-hidden={!pvpVisible}>
      <PvpGame
        key={pvpGame.key}
        initialBlackName={pvpGame.black}
        initialWhiteName={pvpGame.white}
        onExit={() => {
          setPvpGame(null);
          setOpponentMode("pvp");
          setPhase("setup");
        }}
        onOpenReview={setReviewGame}
        onActiveChange={(active) => { pvpActiveRef.current = active; }}
      />
    </div>
  ) : null;
  const bottomSpacer = (
    <div className="pb-safe" aria-hidden="true">
      <div className="h-24" />
    </div>
  );

  // One shell for every tab: the pvp game element sits at a fixed position
  // in the tree (hidden outside the game tab) so switching tabs never
  // unmounts it and loses the game in progress.
  return (
    <div className="min-h-screen bg-[var(--bg)] text-[var(--text)]">
      <SafeAreaTopScrim backgroundColor="var(--bg)" />
      <main
        className={
          view === "history" && !trainingOpen && !reviewGame
            ? "mx-auto w-full max-w-xl px-3 pb-4 pt-2 sm:px-4 lg:max-w-3xl"
            : "mx-auto w-full max-w-xl px-3 pb-4 pt-1 sm:px-4 lg:max-w-5xl"
        }
      >
        {trainingOpen ? (
          <Training
            key={trainingKey}
            level={level}
            initialDrill={pendingDrill}
            onClose={() => { setTrainingOpen(false); setPendingDrill(null); }}
            onRetryGame={requestRetryGame}
          />
        ) : reviewGame ? (
          <Review
            game={reviewGame}
            onClose={() => setReviewGame(null)}
            onTrainDrill={(drill) => {
              setPendingDrill(drill);
              setTrainingKey((k) => k + 1);
              setReviewGame(null);
              setTrainingOpen(true);
            }}
            onRetryGame={requestRetryGame}
          />
        ) : view === "history" ? (
          <HistoryPanel onOpenReview={setReviewGame} />
        ) : pvpGame ? null : (
        <>
        {/* Score + status: pinned so they stay visible with the board and controls. */}
        {phase !== "setup" && (
        <div className="sticky top-0 z-20 -mx-3 bg-[var(--bg)]/95 px-3 pb-0.5 pt-2 backdrop-blur sm:-mx-4 sm:px-4">
          {/* One-line score bar: ● あなた 3 − 3 AI ○, turn side highlighted. */}
          <div
            className="grid grid-cols-[1fr_auto_1fr] items-center rounded-full bg-[var(--surface)] px-1 py-1 shadow-sm"
            aria-label={`石数 黒${counts.black} 白${counts.white} ${LEVEL_INFO[level].name}`}
          >
            <div aria-hidden="true" />
            <div className="flex items-center gap-1">
            <ScoreSide
              color="black"
              count={counts.black}
              label={playerColor === BLACK ? "あなた" : "AI"}
              active={phase === "playing" && turn === BLACK}
            />
            <span className="shrink-0 text-sm text-[var(--dim)]" aria-hidden="true">−</span>
            <ScoreSide
              color="white"
              count={counts.white}
              label={playerColor === WHITE ? "あなた" : "AI"}
              active={phase === "playing" && turn === WHITE}
              flip
            />
            </div>
            <span className="justify-self-end shrink-0 whitespace-nowrap rounded-full bg-[var(--bg)] px-2 py-1 text-[11px] font-semibold text-[var(--dim)]">
              {LEVEL_INFO[level].chip}
            </span>
          </div>

          {/* Status: a single centred line; hint text takes this line over. */}
          <div className="flex h-8 items-center justify-center text-center" role="status" aria-live="polite">
            {phase === "finished" && result ? (
              <p className="truncate text-base font-bold">
                {result.resigned
                  ? "投了 — AIの勝ち"
                  : result.outcome === "win"
                    ? `あなたの勝ち！ ${playerCount} − ${aiCount}（${playerCount - aiCount}石差）`
                    : result.outcome === "lose"
                      ? `AIの勝ち ${aiCount} − ${playerCount}（${aiCount - playerCount}石差）`
                      : `引き分け ${playerCount} − ${aiCount}`}
              </p>
            ) : thinking ? (
              <p className="flex items-center gap-2 truncate text-sm font-medium">
                <span
                  aria-hidden="true"
                  className="h-4 w-4 shrink-0 animate-spin rounded-full border-2 border-[var(--border)] border-t-[var(--accent)]"
                />
                AI思考中…
                {lastMoveInfo && <span className="font-normal text-[var(--dim)]">・ {lastMoveInfo}</span>}
              </p>
            ) : hint && phase === "playing" ? (
              <p className="truncate text-sm">
                あなたの番です ・ 推奨手{" "}
                <span className="font-mono font-bold text-[#2e6f8e] dark:text-[#8fc3dd]">{squareName(hint.sq)}</span>
                <span className="text-[var(--dim)]">
                  {" "}・{" "}
                  {hint.exact
                    ? `完全読みで ${hint.score >= 0 ? "+" : ""}${(hint.score / 100).toFixed(0)}石`
                    : `評価 ${hint.score >= 0 ? "+" : ""}${(hint.score / 100).toFixed(1)}石相当`}
                </span>
              </p>
            ) : (
              <p className="truncate text-sm font-medium">
                {notice}
                {lastMoveInfo && <span className="font-normal text-[var(--dim)]"> ・ {lastMoveInfo}</span>}
              </p>
            )}
          </div>
        </div>
        )}
        {recordError && phase === "finished" && (
          <p className="pb-1 text-center text-xs text-red-600">対局履歴の保存に失敗しました</p>
        )}

        {/*
          Mobile order: setup → settings, board, history (start button first,
          board at full size below it); playing → board, controls, history.
          Desktop: board fills its 560px column so its edges align with the
          score header and the panel.
        */}
        <div className="flex flex-col gap-2.5 lg:grid lg:grid-cols-[minmax(0,560px)_minmax(320px,1fr)] lg:items-start lg:gap-x-5 lg:gap-y-3">
          <div
            className={`mx-auto w-full max-w-[560px] lg:mx-0 ${
              phase === "setup" ? "order-2 hidden lg:block" : "order-1"
            } lg:sticky lg:top-[92px] lg:order-none lg:col-start-1 lg:row-span-2 lg:row-start-1 lg:self-start`}
            style={{ containerType: "inline-size" }}
            ref={boardWrapRef}
          >
            <Board
              board={previewState?.board ?? board}
              legal={pvPreview ? [] : myLegal}
              showLegalDots={showLegal}
              lastMove={previewState ? previewState.lastMove : lastMove}
              flipped={previewState ? previewState.flipped : flipped}
              hintSq={pvPreview ? null : (hint?.sq ?? null)}
              moveCount={kifu.length + (pvPreview?.step ?? 0)}
              playerColor={playerColor}
              interactive={phase === "playing" && turn === playerColor && !thinking && !pvPreview}
              onCell={onCellClick}
              markers={pvPreview ? undefined : boardMarkers}
            />
          </div>

          {/* Panel: settings, or controls + kifu while playing. */}
          <div
            className={`${phase === "setup" ? "order-1" : "order-2"} min-w-0 lg:order-none lg:col-start-2 lg:row-start-1`}
          >
        {phase === "setup" ? (
          <section className="rounded-2xl bg-[var(--surface)] p-3 shadow-sm sm:p-4" aria-label="対局設定">
            <h2 className="text-base font-bold">対局設定</h2>
            <h3 className="mt-3 text-sm font-bold">対戦相手</h3>
            <div className="mt-2 grid grid-cols-2 gap-2">
              <ChoiceButton selected={opponentMode === "ai"} onClick={() => setOpponentMode("ai")} label="AIと対戦">
                AIと対戦
              </ChoiceButton>
              <ChoiceButton selected={opponentMode === "pvp"} onClick={() => setOpponentMode("pvp")} label="人対人（同じ端末）">
                人対人（同じ端末）
              </ChoiceButton>
            </div>
            {opponentMode === "ai" ? (
            <>
            <h3 className="mt-3 text-sm font-bold">手番</h3>
            <div className="mt-2 grid grid-cols-2 gap-2">
              <ChoiceButton
                selected={playerColor === BLACK}
                onClick={() => setPlayerColor(BLACK)}
                label="先手（黒）"
              >
                <span className="stone-black mr-2 inline-block h-4 w-4 rounded-full align-[-2px]" />
                先手（黒）
              </ChoiceButton>
              <ChoiceButton
                selected={playerColor === WHITE}
                onClick={() => setPlayerColor(WHITE)}
                label="後手（白）"
              >
                <span className="stone-white mr-2 inline-block h-4 w-4 rounded-full align-[-2px]" />
                後手（白）
              </ChoiceButton>
            </div>
            <h3 className="mt-4 text-sm font-bold">難易度</h3>
            <div className="mt-2 grid grid-cols-2 gap-2">
              <ChoiceButton
                selected={level === 5}
                onClick={() => setLevel(5)}
                label={LEVEL_INFO[5].name}
                alignLeft
                className="col-span-2"
              >
                <span className="block font-bold">{LEVEL_INFO[5].name}</span>
                <span className="mt-0.5 block text-[11px] leading-tight text-[var(--dim)]">{LEVEL_INFO[5].short}</span>
              </ChoiceButton>
              {([1, 2, 3, 4] as Level[]).map((lv) => (
                <ChoiceButton key={lv} selected={level === lv} onClick={() => setLevel(lv)} label={LEVEL_INFO[lv].name} alignLeft>
                  <span className="block font-bold">{LEVEL_INFO[lv].name}</span>
                  <span className="mt-0.5 block text-[11px] leading-tight text-[var(--dim)]">{LEVEL_INFO[lv].short}</span>
                </ChoiceButton>
              ))}
            </div>
            <p className="mt-2 min-h-10 text-xs leading-relaxed text-[var(--dim)]" aria-live="polite">
              {LEVEL_INFO[level].name}: {LEVEL_INFO[level].desc}
            </p>
            <div className="mt-3 flex items-center justify-between gap-2">
              <ThinkingToggle showThinking={showThinking} onToggle={() => setShowThinking((v) => !v)} />
              <span className="text-xs text-[var(--dim)]">形勢・候補手・定石・着手評価を表示</span>
            </div>
            </>
            ) : (
            <>
              <h3 className="mt-3 text-sm font-bold">プレイヤー名（任意）</h3>
              <div className="mt-2 grid grid-cols-2 gap-2">
                <div>
                  <label htmlFor="pvp-black-name" className="flex items-center gap-1.5 text-sm font-medium">
                    <span className="stone-black inline-block h-4 w-4 rounded-full" aria-hidden="true" />
                    黒（先手）
                  </label>
                  <input
                    id="pvp-black-name"
                    type="text"
                    value={pvpBlackName}
                    maxLength={20}
                    onChange={(e) => setPvpBlackName(e.target.value)}
                    placeholder="黒"
                    autoComplete="off"
                    className="mt-1 min-h-12 w-full rounded-xl border border-[var(--border)] bg-[var(--bg)] px-3 text-base"
                  />
                </div>
                <div>
                  <label htmlFor="pvp-white-name" className="flex items-center gap-1.5 text-sm font-medium">
                    <span className="stone-white inline-block h-4 w-4 rounded-full" aria-hidden="true" />
                    白（後手）
                  </label>
                  <input
                    id="pvp-white-name"
                    type="text"
                    value={pvpWhiteName}
                    maxLength={20}
                    onChange={(e) => setPvpWhiteName(e.target.value)}
                    placeholder="白"
                    autoComplete="off"
                    className="mt-1 min-h-12 w-full rounded-xl border border-[var(--border)] bg-[var(--bg)] px-3 text-base"
                  />
                </div>
              </div>
              <p className="mt-2 text-xs leading-relaxed text-[var(--dim)]">
                同じ端末で黒・白を交代で打ちます。ヒント・思考表示・定石表示などのアシストは使えません。終局後は履歴に保存され、感想戦で振り返れます。
              </p>
            </>
            )}
            <button
              type="button"
              onClick={() => {
                if (opponentMode === "pvp") {
                  try {
                    localStorage.setItem("othello-pvp-black", pvpBlackName.trim());
                    localStorage.setItem("othello-pvp-white", pvpWhiteName.trim());
                  } catch { /* names still apply to this game */ }
                  setPvpGame({ black: pvpBlackName.trim(), white: pvpWhiteName.trim(), key: Date.now() });
                } else {
                  startGame(playerColor, level);
                }
              }}
              className="mt-3 min-h-[52px] w-full rounded-xl bg-[var(--accent)] text-lg font-bold text-[var(--on-accent)] active:opacity-80"
            >
              対局開始
            </button>
          </section>
        ) : (
          <>
            {phase === "playing" && (
            <>
            {/* Controls */}
            <div className="grid grid-cols-4 gap-2">
              <ControlButton label="待った" onClick={undo} disabled={!canUndo} />
              <ControlButton
                label={hintThinking ? "計算中…" : "ヒント"}
                onClick={() => void showHint()}
                disabled={phase !== "playing" || turn !== playerColor || thinking || hintThinking}
              />
              <ControlButton
                label={confirmResign ? "本当に投了？" : "投了"}
                onClick={resign}
                disabled={phase !== "playing"}
                danger={confirmResign}
                quiet
              />
              <ControlButton
                label={confirmRestart ? "本当に再対局？" : "再対局"}
                onClick={restart}
                danger={confirmRestart}
                quiet
              />
            </div>
            <div className="mt-0.5 flex flex-wrap items-center justify-between gap-x-2">
              <button
                type="button"
                role="switch"
                aria-checked={showLegal}
                aria-label="合法手を表示"
                onClick={() => setShowLegal((v) => !v)}
                className="flex min-h-11 items-center gap-2 pr-2 text-sm text-[var(--dim)]"
              >
                <span
                  aria-hidden="true"
                  className={`relative h-6 w-10 shrink-0 rounded-full transition-colors ${
                    showLegal ? "bg-[var(--accent)]" : "bg-[var(--border)]"
                  }`}
                >
                  <span
                    className={`absolute top-0.5 h-5 w-5 rounded-full bg-white shadow transition-all ${
                      showLegal ? "left-[18px]" : "left-0.5"
                    }`}
                  />
                </span>
                合法手
              </button>
              <ThinkingToggle showThinking={showThinking} onToggle={() => setShowThinking((v) => !v)} />
              <button
                type="button"
                onClick={backToSetup}
                aria-label="設定に戻る（手番・難易度変更）"
                className={`min-h-11 rounded-lg px-2 text-sm active:bg-[var(--surface)] ${
                  confirmSetup ? "bg-red-600 font-bold text-white" : "text-[var(--dim)]"
                }`}
              >
                {confirmSetup ? "本当に設定へ？" : "設定へ"}
              </button>
            </div>
            </>
            )}

            {phase === "finished" && !customStart && (
              <button
                type="button"
                onClick={() =>
                  setReviewGame({
                    kifu: [...kifu],
                    playerColor,
                    level,
                    gameId: recordedGameId ?? undefined,
                    commentaryContext: result
                      ? {
                          playerColor,
                          outcome: result.outcome,
                          endLabel: result.resigned ? "投了" : null,
                          blackCount: result.black,
                          whiteCount: result.white,
                          level,
                          finished: !result.resigned,
                        }
                      : undefined,
                    resultLabel: result
                      ? result.resigned
                        ? "投了"
                        : result.outcome === "win"
                          ? `あなたの勝ち ${playerCount}-${aiCount}`
                          : result.outcome === "lose"
                            ? `AIの勝ち ${aiCount}-${playerCount}`
                            : `引き分け ${playerCount}-${aiCount}`
                      : undefined,
                  })
                }
                className="min-h-[52px] w-full rounded-xl bg-[var(--accent)] text-base font-bold text-[var(--on-accent)] active:opacity-80"
              >
                感想戦を開く
              </button>
            )}
            {phase === "finished" && (
              <>
                <div className="mt-2 grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={restart}
                    className="min-h-[52px] rounded-xl bg-[var(--surface)] text-base font-bold shadow-sm active:opacity-80"
                  >
                    再対局
                  </button>
                  <button
                    type="button"
                    onClick={backToSetup}
                    className="min-h-[52px] rounded-xl bg-[var(--surface)] text-base font-bold shadow-sm active:opacity-80"
                  >
                    設定へ
                  </button>
                </div>
                <button
                  type="button"
                  onClick={() => setTrainingOpen(true)}
                  className="mt-2 min-h-[52px] w-full rounded-xl border-2 border-[var(--accent)] text-base font-bold text-[var(--accent)] active:opacity-80"
                >
                  訓練モードで弱点を鍛える
                </button>
              </>
            )}

            {showThinking && (
              <section className="mt-1.5 rounded-2xl bg-[var(--surface)] p-3 shadow-sm sm:p-4" aria-label="思考表示">
                {currentEval ? (
                  <EvalBar evalUserDiscs={currentEval.value} exact={currentEval.exact} />
                ) : (
                  <p className="text-sm text-[var(--dim)]">
                    形勢（あなた視点）: {analysisThinking || thinking ? "計算中…" : "着手後に表示されます"}
                  </p>
                )}
                {!customStart && (
                <>
                <p className="mt-1.5 text-sm">
                  <span className="font-bold">定石</span>{" "}
                  <span className={joseki.onBook || joseki.completed ? "text-emerald-700 dark:text-emerald-400" : "text-amber-700 dark:text-amber-400"}>
                    {josekiStatusText(playedSquares)}
                  </span>
                  {bookNextMoves.length > 0 && (
                    <span className="text-[var(--dim)]">
                      {" "}・ 定石手{" "}
                      <span className="font-mono font-bold text-emerald-700 dark:text-emerald-400">
                        {bookNextMoves.map(squareName).join(" ")}
                      </span>
                    </span>
                  )}
                </p>
                <p className="mt-0.5 text-[11px] text-[var(--dim)]">
                  定石ブック収録 {JOSEKI_STATS.lines}ライン・{JOSEKI_STATS.positions}局面・最長{JOSEKI_STATS.maxDepth}手（転置・回転・反転も判定）
                </p>
                </>
                )}
                {customStart && (
                  <p className="mt-1.5 text-sm text-[var(--dim)]">
                    生成局面からのリトライ対局のため、定石判定と感想戦は対象外です。
                  </p>
                )}

                {feedback && (
                  <p className="mt-1.5 text-sm" role="status">
                    あなたの手 <span className="font-mono font-bold">{feedback.move}</span>
                    {feedback.joseki && (
                      <span className="ml-2 rounded-md bg-emerald-100 px-1.5 py-0.5 text-xs font-bold text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-300">
                        定石通りです
                      </span>
                    )}
                    {feedback.pending ? (
                      <span className="ml-2 text-[var(--dim)]">評価を計算中…</span>
                    ) : (
                      <>
                        <span className={`ml-2 rounded-md px-1.5 py-0.5 text-xs font-bold ${CLASS_STYLE[feedback.classification]}`}>
                          {feedback.classification}
                        </span>
                        <span className="ml-2 text-[var(--dim)]">
                          {feedback.lossDiscs < 0.5
                            ? `${feedback.move} は最善手です`
                            : `約${feedback.lossDiscs.toFixed(1)}石損（最善は ${feedback.bestMove}）`}
                          {feedback.exact ? "・完全読み" : "・推定"}
                        </span>
                      </>
                    )}
                  </p>
                )}

                {phase === "playing" && turn === playerColor && (
                  <div className="mt-1.5 text-sm">
                    <span className="font-bold">候補手</span>
                    <span className="ml-1 text-xs text-[var(--dim)]">
                      上位3手と、その後の最善応酬（読み筋・6手先まで）。タップで盤面再生
                    </span>
                    {positionAnalysis ? (
                      <>
                        <div className="mt-1.5 space-y-1.5">
                          {positionAnalysis.analysis.candidates.slice(0, 3).map((c, i) => (
                            <div
                              key={c.move}
                              className={`rounded-xl px-2 py-1.5 ${
                                pvPreview?.move === c.move
                                  ? "bg-[#e7f1ea] outline outline-2 outline-[var(--accent)] dark:bg-[#1e3328]"
                                  : "bg-[var(--bg)]"
                              }`}
                            >
                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  disabled={thinking}
                                  onClick={() => openPvPreview(c.move, c.pv, i + 1)}
                                  aria-label={`候補${i + 1} ${squareName(c.move)}の読み筋を盤面で確認`}
                                  aria-pressed={pvPreview?.move === c.move}
                                  className="flex min-h-11 flex-1 items-center rounded-lg px-1.5 text-left tabular-nums active:bg-[var(--border)] disabled:opacity-40"
                                >
                                  <span className="mr-1.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-[#2e6f8e] text-[11px] font-bold text-white">
                                    {i + 1}
                                  </span>
                                  <span className="font-mono font-bold">{squareName(c.move)}</span>
                                  <span className="ml-1.5">
                                    {formatDiscs(c.scoreDiscs, positionAnalysis.analysis.exact)}石
                                  </span>
                                  {bookNextMoves.includes(c.move) && (
                                    <span className="ml-1.5 rounded bg-emerald-600 px-1 text-[10px] font-bold text-white">定石</span>
                                  )}
                                  <span className="ml-auto shrink-0 text-xs font-bold text-[var(--accent)]">読み筋を再生 ›</span>
                                </button>
                                <button
                                  type="button"
                                  disabled={thinking}
                                  onClick={() => { setPvPreview(null); onCellClick(c.move); }}
                                  aria-label={`候補${i + 1} ${squareName(c.move)}を打つ`}
                                  className="min-h-11 shrink-0 rounded-lg bg-[var(--surface)] px-2.5 text-sm font-bold shadow-sm active:bg-[var(--border)] disabled:opacity-40"
                                >
                                  打つ
                                </button>
                              </div>
                              <PvLine pv={c.pv} startColor={playerColor} />
                            </div>
                          ))}
                        </div>
                        <p className="mt-1 text-xs text-[var(--dim)]">
                          深さ{positionAnalysis.analysis.depth}・
                          {positionAnalysis.analysis.exact
                            ? "完全読み（読み筋も正確な最善応酬です）"
                            : "推定（読み筋は探索で得た最善応酬の見込みです）"}
                        </p>
                      </>
                    ) : (
                      <span className="ml-2 text-[var(--dim)]">{analysisThinking ? "計算中…" : "—"}</span>
                    )}
                  </div>
                )}

                {(thinking && aiProgress) || (!thinking && aiInfo) ? (
                  <p className="mt-1.5 text-sm text-[var(--dim)]">
                    <span className="font-bold text-[var(--text)]">AIの思考</span>{" "}
                    {thinking && aiProgress ? (
                      <>
                        候補 <span className="font-mono font-bold text-[var(--text)]">{aiProgress.move}</span>
                        {" "}・ 深さ{aiProgress.depth}
                        {aiProgress.evalUserDiscs != null && (
                          <> ・ 評価 あなた視点 {formatDiscs(aiProgress.evalUserDiscs, aiProgress.exact)}石（{aiProgress.exact ? "完全読み" : "推定"}）</>
                        )}
                        {" "}・ 読み筋 <span className="font-mono">{aiProgress.pv.join(" ")}</span>
                      </>
                    ) : aiInfo ? (
                      <>
                        <span className="font-mono font-bold text-[var(--text)]">{aiInfo.move}</span>
                        {aiInfo.source === "book" && (
                          <span className="ml-1 rounded bg-emerald-600 px-1 text-[10px] font-bold text-white">定石</span>
                        )}
                        {aiInfo.source === "forced" ? (
                          <> ・ 強制手（合法手が1つ）</>
                        ) : aiInfo.source === "random" ? (
                          <> ・ ランダム手（Lv1）</>
                        ) : (
                          <>
                            {" "}・ 深さ{aiInfo.depth}
                            {aiInfo.evalUserDiscs != null && (
                              <> ・ 評価 あなた視点 {formatDiscs(aiInfo.evalUserDiscs, aiInfo.exact)}石（{aiInfo.exact ? "完全読み" : "推定"}）</>
                            )}
                            {" "}・ 読み筋 <span className="font-mono">{aiInfo.pv.join(" ")}</span>
                          </>
                        )}
                      </>
                    ) : null}
                  </p>
                ) : null}

                {hint && phase === "playing" && (
                  <p className="mt-1.5 text-sm text-[var(--dim)]">
                    <span className="font-bold text-[var(--text)]">ヒント</span>{" "}
                    <span className="font-mono font-bold text-[var(--text)]">{squareName(hint.sq)}</span>
                    {" "}・ 深さ{hint.depth} ・ 読み筋 <span className="font-mono">{hint.pv.join(" ")}</span>
                  </p>
                )}

                {evalPoints.length > 1 && (
                  <div className="mt-1">
                    <EvalGraph points={evalPoints} currentPly={playedSquares.length} deviationPly={joseki.deviatedAt} height={64} />
                    <p className="text-center text-[10px] text-[var(--dim)]">形勢の推移（あなた視点・推定）</p>
                  </div>
                )}
                <p className="mt-1 text-[11px] leading-snug text-[var(--dim)]">
                  評価・石損は中盤以前は推定、空き16マス以下は完全読みです。{CLASS_THRESHOLDS_TEXT}
                </p>
              </section>
            )}

            {/* Kifu */}
            <section className="mt-1.5 rounded-2xl bg-[var(--surface)] p-3 shadow-sm sm:p-4" aria-label="棋譜">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-bold">棋譜（{kifu.filter((k) => k !== "pass").length}手）</h2>
                <button
                  type="button"
                  disabled={kifu.length === 0}
                  onClick={() => void copyText(kifuText, "kifu")}
                  className="min-h-11 rounded-lg bg-[var(--bg)] px-3 text-sm font-medium disabled:opacity-40"
                >
                  {copied === "kifu" ? "コピーしました" : "棋譜をコピー"}
                </button>
              </div>
              {kifu.length === 0 ? (
                <p className="mt-2 text-sm text-[var(--dim)]">まだ着手がありません</p>
              ) : (
                <ol className="mt-2 grid grid-cols-3 gap-x-3 gap-y-1 font-mono text-sm tabular-nums sm:grid-cols-4 lg:grid-cols-3">
                  {pairKifu(kifu).map((pair, i) => (
                    <li key={i} className="whitespace-nowrap">
                      <span className="mr-1 text-[var(--dim)]">{i + 1}.</span>
                      {pair}
                    </li>
                  ))}
                </ol>
              )}
            </section>
          </>
        )}

          </div>

        </div>
        </>
        )}
        {pvpElement}
        {bottomSpacer}
      </main>
      {pvPreview && !trainingOpen && !reviewGame && view === "game" && !pvpGame && (
        <div
          className="fixed inset-x-3 bottom-24 z-40 mx-auto max-w-xl rounded-2xl border border-[var(--border)] bg-[var(--surface)]/97 p-2 shadow-lg backdrop-blur"
          role="group"
          aria-label="読み筋プレビュー操作"
        >
          <p className="px-1 text-center text-sm font-bold" role="status" aria-live="polite">
            候補{pvPreview.rank} {squareName(pvPreview.move)} の読み筋 {pvPreview.step}/{pvPreview.pv.length}手
            {pvPreview.step > 0 && (
              <span className="ml-1.5 font-normal text-[var(--dim)]">
                {(pvPreview.step - 1) % 2 === 0
                  ? playerColor === BLACK ? "黒" : "白"
                  : playerColor === BLACK ? "白" : "黒"}
                {pvPreview.pv[pvPreview.step - 1]! < 0
                  ? " pass"
                  : ` ${squareName(pvPreview.pv[pvPreview.step - 1]!)}`}
              </span>
            )}
          </p>
          <div className="mt-1 grid grid-cols-5 gap-1.5">
            <button type="button" aria-label="読み筋を1手戻す" disabled={pvPreview.step === 0}
              onClick={() => setPvPreview((p) => p && { ...p, step: Math.max(0, p.step - 1), playing: false })}
              className="min-h-11 rounded-lg bg-[var(--bg)] text-sm font-bold disabled:opacity-40">◀ 戻る</button>
            <button type="button" aria-label={pvPreview.playing ? "自動再生を止める" : "読み筋を自動再生"}
              onClick={() => setPvPreview((p) => p && {
                ...p,
                playing: !p.playing,
                step: !p.playing && p.step >= p.pv.length ? 0 : p.step,
              })}
              className="min-h-11 rounded-lg bg-[var(--bg)] text-sm font-bold">
              {pvPreview.playing ? "停止" : "自動再生"}
            </button>
            <button type="button" aria-label="読み筋を1手進める" disabled={pvPreview.step >= pvPreview.pv.length}
              onClick={() => setPvPreview((p) => p && { ...p, step: Math.min(p.pv.length, p.step + 1), playing: false })}
              className="min-h-11 rounded-lg bg-[var(--bg)] text-sm font-bold disabled:opacity-40">進む ▶</button>
            <button type="button" aria-label={`候補${pvPreview.rank} ${squareName(pvPreview.move)}を打つ`}
              onClick={() => { const m = pvPreview.move; setPvPreview(null); onCellClick(m); }}
              className="min-h-11 rounded-lg bg-[var(--accent)] text-sm font-bold text-[var(--on-accent)]">この手を打つ</button>
            <button type="button" aria-label="読み筋プレビューを閉じる"
              onClick={() => setPvPreview(null)}
              className="min-h-11 rounded-lg bg-[var(--bg)] text-sm font-bold">閉じる</button>
          </div>
        </div>
      )}
      {pendingRetry && (
        <div
          className="fixed inset-x-3 bottom-24 z-40 mx-auto max-w-xl rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-3 shadow-lg"
          role="alertdialog"
          aria-label="人対人の対局を破棄する確認"
        >
          <p className="text-center text-sm font-bold" role="status" aria-live="polite">
            人対人の対局が途中です。破棄してAIと対戦しますか？
          </p>
          <div className="mt-2 grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={() => setPendingRetry(null)}
              className="min-h-11 rounded-lg bg-[var(--bg)] text-sm font-bold"
            >
              やめる
            </button>
            <button
              type="button"
              onClick={() => { const req = pendingRetry; setPendingRetry(null); startRetryGame(req); }}
              className="min-h-11 rounded-lg bg-red-600 text-sm font-bold text-white"
            >
              破棄して対戦
            </button>
          </div>
        </div>
      )}
      {bottomNav}
    </div>
  );
}

function pairKifu(kifu: string[]): string[] {
  const pairs: string[] = [];
  for (let i = 0; i < kifu.length; i += 2) {
    pairs.push(kifu[i + 1] ? `${kifu[i]} ${kifu[i + 1]}` : kifu[i]!);
  }
  return pairs;
}

/** One side of the score bar; the side to move gets a green tint. */
function ScoreSide({
  color,
  count,
  label,
  active,
  flip,
}: {
  color: "black" | "white";
  count: number;
  label: string;
  active: boolean;
  /** Mirror order (count, label, stone) for the right-hand side. */
  flip?: boolean;
}) {
  const stone = (
    <span
      className={`${color === "black" ? "stone-black" : "stone-white"} h-[18px] w-[18px] shrink-0 rounded-full`}
      aria-hidden="true"
    />
  );
  const name = (
    <span className={`whitespace-nowrap text-sm ${active ? "font-bold" : "font-medium text-[var(--dim)]"}`}>
      {label}
    </span>
  );
  const num = <span className="text-lg font-bold tabular-nums leading-none">{count}</span>;
  return (
    <div
      aria-current={active ? "true" : undefined}
      className={`flex shrink-0 items-center gap-1.5 rounded-full px-2.5 py-1.5 transition-colors ${
        active ? "bg-[#e7f1ea] dark:bg-[#1e3328]" : ""
      }`}
    >
      {flip ? (
        <>
          {num}
          {name}
          {stone}
        </>
      ) : (
        <>
          {stone}
          {name}
          {num}
        </>
      )}
    </div>
  );
}

function ChoiceButton({
  selected,
  onClick,
  label,
  alignLeft,
  className,
  children,
}: {
  selected: boolean;
  onClick: () => void;
  label: string;
  alignLeft?: boolean;
  className?: string;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      aria-pressed={selected}
      onClick={onClick}
      className={`min-h-11 rounded-xl border-2 px-3 py-2 text-sm ${alignLeft ? "text-left" : ""} ${className ?? ""} ${
        selected
          ? "border-[var(--accent)] bg-[#e7f1ea] font-bold dark:bg-[#1e3328]"
          : "border-[var(--border)] bg-[var(--surface)]"
      }`}
    >
      {children}
    </button>
  );
}

function ControlButton({
  label,
  onClick,
  disabled,
  danger,
  quiet,
}: {
  label: string;
  onClick: () => void;
  disabled?: boolean;
  danger?: boolean;
  /** Outline-only, de-emphasized (resign / restart) to prevent mis-taps. */
  quiet?: boolean;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      onClick={onClick}
      disabled={disabled}
      className={`h-[52px] rounded-xl px-1 text-[15px] disabled:opacity-40 ${
        danger
          ? "bg-red-600 font-bold text-white shadow-sm"
          : quiet
            ? "border border-[var(--border)] bg-[var(--surface)]/60 font-medium text-[var(--text)]/70"
            : "bg-[var(--surface)] font-bold shadow-sm"
      }`}
    >
      {label}
    </button>
  );
}

const CLASS_STYLE: Record<MoveClass, string> = {
  最善: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-300",
  好手: "bg-teal-50 text-teal-800 dark:bg-teal-900/40 dark:text-teal-300",
  疑問手: "bg-amber-100 text-amber-900 dark:bg-amber-900/50 dark:text-amber-300",
  悪手: "bg-orange-100 text-orange-900 dark:bg-orange-900/50 dark:text-orange-300",
  大悪手: "bg-red-100 text-red-800 dark:bg-red-900/50 dark:text-red-300",
};

/** Learning-mode toggle; OFF hides eval/candidates/joseki for serious games. */
function ThinkingToggle({ showThinking, onToggle }: { showThinking: boolean; onToggle: () => void }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={showThinking}
      aria-label="思考表示"
      onClick={onToggle}
      className="flex min-h-11 items-center gap-2 pr-2 text-sm text-[var(--dim)]"
    >
      <span
        aria-hidden="true"
        className={`relative h-6 w-10 shrink-0 rounded-full transition-colors ${
          showThinking ? "bg-[var(--accent)]" : "bg-[var(--border)]"
        }`}
      >
        <span
          className={`absolute top-0.5 h-5 w-5 rounded-full bg-white shadow transition-all ${
            showThinking ? "left-[18px]" : "left-0.5"
          }`}
        />
      </span>
      思考表示
    </button>
  );
}

/**
 * Bottom tab bar: 対局 / 訓練 / 過去対戦. Always visible (including review
 * and training) so the current place and the way back are never in doubt.
 * Switching tabs preserves the game in progress.
 */
function BottomNav({
  active,
  confirmTab,
  onSelect,
}: {
  active: Tab;
  confirmTab: Tab | null;
  onSelect: (tab: Tab) => void;
}) {
  const tabs: Array<{ key: Tab; label: string; icon: ReactNode }> = [
    {
      key: "game",
      label: "対局",
      icon: (
        <svg viewBox="0 0 24 24" className="h-6 w-6" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
          <rect x="3.5" y="3.5" width="17" height="17" rx="2" />
          <path d="M3.5 12h17M12 3.5v17" />
          <circle cx="8" cy="8" r="2.2" fill="currentColor" stroke="none" />
          <circle cx="16" cy="16" r="2.2" />
        </svg>
      ),
    },
    {
      key: "training",
      label: "訓練",
      icon: (
        <svg viewBox="0 0 24 24" className="h-6 w-6" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
          <circle cx="12" cy="12" r="8.5" />
          <circle cx="12" cy="12" r="4.5" />
          <circle cx="12" cy="12" r="1.4" fill="currentColor" stroke="none" />
        </svg>
      ),
    },
    {
      key: "history",
      label: "過去対戦",
      icon: (
        <svg viewBox="0 0 24 24" className="h-6 w-6" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
          <path d="M8 6h12M8 12h12M8 18h12" strokeLinecap="round" />
          <circle cx="4.5" cy="6" r="1.3" fill="currentColor" stroke="none" />
          <circle cx="4.5" cy="12" r="1.3" fill="currentColor" stroke="none" />
          <circle cx="4.5" cy="18" r="1.3" fill="currentColor" stroke="none" />
        </svg>
      ),
    },
  ];
  return (
    <nav
      aria-label="画面切り替え"
      className="fixed inset-x-0 bottom-0 z-30 border-t border-[var(--border)] bg-[var(--surface)]/95 backdrop-blur"
    >
      <div className="pb-safe mx-auto grid w-full max-w-xl grid-cols-3">
        {tabs.map((tab) => {
          const selected = active === tab.key;
          const confirming = confirmTab === tab.key;
          return (
            <button
              key={tab.key}
              type="button"
              aria-current={selected ? "page" : undefined}
              aria-label={confirming ? `${tab.label}へ移動する（訓練・感想戦を終了）` : tab.label}
              onClick={() => onSelect(tab.key)}
              className={`flex min-h-[56px] flex-col items-center justify-center gap-0.5 py-1.5 text-xs ${
                confirming
                  ? "bg-red-600 font-bold text-white"
                  : selected
                    ? "font-bold text-[var(--accent)]"
                    : "font-medium text-[var(--dim)]"
              }`}
            >
              {tab.icon}
              {confirming ? "移動する？" : tab.label}
            </button>
          );
        })}
      </div>
    </nav>
  );
}

/**
 * A candidate's best-response line: ●f5 → ○d6 → ●c5 … with the mover's
 * stone colour on each entry and passes spelled out. Wraps on phones.
 */
function PvLine({ pv, startColor }: { pv: number[]; startColor: Color }) {
  return (
    <p className="mt-0.5 flex flex-wrap items-center gap-x-1 gap-y-0.5 px-1.5 font-mono text-[13px] tabular-nums text-[var(--dim)]">
      <span className="font-sans text-[11px] font-bold">読み筋</span>
      {pv.map((e, i) => {
        const side = i % 2 === 0 ? startColor : opponent(startColor);
        return (
          <span key={i} className="flex items-center gap-1">
            {i > 0 && <span aria-hidden="true">→</span>}
            <span
              aria-hidden="true"
              className={`${side === BLACK ? "stone-black" : "stone-white"} inline-block h-3 w-3 rounded-full`}
            />
            <span className={i === 0 ? "font-bold text-[var(--text)]" : ""}>
              {e < 0 ? "pass" : squareName(e)}
            </span>
          </span>
        );
      })}
      {pv.length < 6 && <span className="font-sans text-[11px]">（ここまで）</span>}
    </p>
  );
}
