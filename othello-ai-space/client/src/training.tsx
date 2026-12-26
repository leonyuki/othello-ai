// Training mode screen (訓練モード): weakness diagnosis from saved game
// analyses, a daily menu built around the user's weakest categories, and
// drill sessions (own-mistake replay / joseki recall / generated positions)
// with immediate judgement, explanations, review re-queuing, and persisted
// per-category accuracy.

import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "./api";
import { ANALYSIS_VERSION, analyzeGame, type MoveAnalysis } from "./analysis";
import { Board, EvalBar, formatDiscs } from "./board";
import { explainMove } from "./explain";
import { BLACK, WHITE, legalMoves, levelDisplayName, squareName, type Color } from "./othello";
import {
  CATEGORIES,
  CATEGORY_KEYS,
  PHASE_LABEL,
  diagnose,
  drillFromReviewItem,
  generatedDrills,
  josekiDrills,
  type CategoryKey,
  type Diagnosis,
  type Drill,
  type PhaseKey,
  type RetryGameRequest,
  type SavedGame,
} from "./training-core";

type View = "home" | "generating" | "session" | "summary";
type SessionKind =
  | { type: "menu" }
  | { type: "category"; key: CategoryKey }
  | { type: "phase"; phase: PhaseKey };

interface DrillResult {
  drill: Drill;
  correct: boolean;
  loss: number | null;
}

const f1 = (v: number) => v.toFixed(1);

export function Training({
  onClose,
  level,
  onRetryGame,
  initialDrill,
}: {
  onClose: () => void;
  level: number;
  onRetryGame: (req: RetryGameRequest) => void;
  initialDrill?: Drill | null;
}) {
  const queryClient = useQueryClient();
  const [view, setView] = useState<View>(initialDrill ? "session" : "home");
  const [menuSize, setMenuSize] = useState<5 | 10 | 20>(10);
  const [genText, setGenText] = useState("");
  const [sessionLabel, setSessionLabel] = useState(initialDrill ? "感想戦の悪手から訓練" : "");
  const [sessionKind, setSessionKind] = useState<SessionKind>({ type: "menu" });
  const [drills, setDrills] = useState<Drill[]>(initialDrill ? [initialDrill] : []);
  const [index, setIndex] = useState(0);
  const [chosen, setChosen] = useState<number | null>(null);
  const [answered, setAnswered] = useState(false);
  const [hintUsed, setHintUsed] = useState(false);
  const [practice, setPractice] = useState(false); // retry / review re-queue
  const [results, setResults] = useState<DrillResult[]>([]);
  const [analyzeText, setAnalyzeText] = useState<string | null>(null);
  const genTokenRef = useRef(0);
  const analyzeTokenRef = useRef(0);
  const requeuedRef = useRef<Set<string>>(new Set());
  const [saveError, setSaveError] = useState(false);

  // Stop generation/analysis searches when leaving the training screen.
  useEffect(
    () => () => {
      genTokenRef.current++;
      analyzeTokenRef.current++;
    },
    [],
  );
  const initialCountRef = useRef(0);

  const savedQuery = useQuery({
    queryKey: ["saved-analyses"],
    queryFn: () => api.listSavedAnalyses({ version: ANALYSIS_VERSION, limit: 30 }),
  });
  const historyQuery = useQuery({
    queryKey: ["history"],
    queryFn: () => api.getHistory({ limit: 30 }),
  });
  const statsQuery = useQuery({
    queryKey: ["training-stats"],
    queryFn: () => {
      const midnight = new Date();
      midnight.setHours(0, 0, 0, 0);
      return api.getTrainingStats({ dayStart: midnight.toISOString() });
    },
  });

  const recordAttempt = useMutation({
    mutationFn: (args: Parameters<typeof api.recordTrainingAttempt>[0]) =>
      api.recordTrainingAttempt(args),
    onSuccess: () => {
      setSaveError(false);
      void queryClient.invalidateQueries({ queryKey: ["training-stats"] });
    },
    onError: () => setSaveError(true),
  });

  const savedGames: SavedGame[] = useMemo(() => {
    if (!savedQuery.data) return [];
    return savedQuery.data.items.flatMap((item) => {
      try {
        const parsed = JSON.parse(item.data) as MoveAnalysis[];
        if (!Array.isArray(parsed) || parsed.length === 0) return [];
        return [{
          kifu: item.kifu.split(" ").filter(Boolean),
          playerColor: (item.playerColor === "black" ? BLACK : WHITE) as Color,
          analyses: parsed,
        }];
      } catch {
        return [];
      }
    });
  }, [savedQuery.data]);

  const diagnosis: Diagnosis = useMemo(() => diagnose(savedGames), [savedGames]);
  const reviewKeys = useMemo(
    () => new Set(statsQuery.data?.reviewKeys ?? []),
    [statsQuery.data],
  );
  const statsByCategory = useMemo(() => {
    const map = new Map<string, { attempts: number; correct: number; avgLossDiscs: number | null }>();
    for (const c of statsQuery.data?.categories ?? []) map.set(c.category, c);
    return map;
  }, [statsQuery.data]);

  const unanalyzedGames = useMemo(() => {
    const savedKeys = new Set(
      (savedQuery.data?.items ?? []).map((i) => `${i.kifu}|${i.playerColor}`),
    );
    return (historyQuery.data?.games ?? []).filter(
      // Human-vs-human games are not the user's own record (see
      // listSavedAnalyses), so they are never offered for diagnosis.
      (g) => g.kifu && g.source !== "pvp" && !savedKeys.has(`${g.kifu}|${g.playerColor}`),
    );
  }, [savedQuery.data, historyQuery.data]);

  // ---- Session construction -------------------------------------------------

  function pickOwn(pool: Drill[], count: number, exclude: Set<string>): Drill[] {
    const severity = new Map(diagnosis.categories.map((c) => [c.key, c.severity]));
    const sorted = pool
      .filter((d) => !exclude.has(d.id))
      .sort((x, y) => {
        const rx = reviewKeys.has(x.id) ? 0 : 1;
        const ry = reviewKeys.has(y.id) ? 0 : 1;
        if (rx !== ry) return rx - ry;
        const sx = severity.get(x.category) ?? 0;
        const sy = severity.get(y.category) ?? 0;
        if (sy !== sx) return sy - sx;
        return (y.playedLoss ?? 0) - (x.playedLoss ?? 0);
      });
    const picked: Drill[] = [];
    const perCategory = new Map<CategoryKey, number>();
    const cap = Math.max(2, Math.ceil(count / 2));
    for (const d of sorted) {
      if (picked.length >= count) break;
      if ((perCategory.get(d.category) ?? 0) >= cap) continue;
      picked.push(d);
      perCategory.set(d.category, (perCategory.get(d.category) ?? 0) + 1);
      exclude.add(d.id);
    }
    for (const d of sorted) {
      if (picked.length >= count) break;
      if (exclude.has(d.id)) continue;
      picked.push(d);
      exclude.add(d.id);
    }
    return picked;
  }

  async function buildSession(kind: SessionKind) {
    const token = ++genTokenRef.current;
    const cancelled = () => genTokenRef.current !== token;
    setSessionKind(kind);
    setView("generating");
    setGenText("問題を用意しています…");
    const exclude = new Set<string>();
    const collected: Drill[] = [];
    const weakCategories = diagnosis.categories.filter((c) => c.count > 0).map((c) => c.key);

    // Leitner review items whose interval has elapsed come first in the menu.
    async function addDueReviews(max: number) {
      const items = statsQuery.data?.reviewItems ?? [];
      let added = 0;
      for (const item of items) {
        if (cancelled() || added >= max) return;
        if (exclude.has(item.key)) continue;
        setGenText("復習期日の局面を用意しています…");
        const drill = await drillFromReviewItem(
          {
            key: item.key,
            category: (CATEGORY_KEYS as string[]).includes(item.category)
              ? (item.category as CategoryKey)
              : "reading",
            source: item.source,
            box: item.box,
          },
          diagnosis,
          cancelled,
        );
        if (drill) {
          collected.push(drill);
          exclude.add(drill.id);
          added++;
        }
      }
    }

    if (kind.type === "category") {
      const key = kind.key;
      setSessionLabel(`${CATEGORIES[key].label} 集中訓練`);
      if (key === "joseki") {
        collected.push(...pickOwn(diagnosis.ownDrills.filter((d) => d.category === "joseki"), 2, exclude));
        collected.push(...josekiDrills(5 - collected.length, exclude));
      } else if (key === "endgame") {
        // Own endgame positions first, generated positions fill the rest.
        collected.push(...pickOwn(diagnosis.ownEndgameDrills, 3, exclude));
        if (collected.length < 5 && !cancelled()) {
          collected.push(...await generatedDrills("endgame", 5 - collected.length, exclude, setGenText, cancelled));
        }
      } else {
        collected.push(...pickOwn(diagnosis.ownDrills.filter((d) => d.category === key), 3, exclude));
        if (collected.length < 5 && !cancelled()) {
          collected.push(...await generatedDrills(key, 5 - collected.length, exclude, setGenText, cancelled));
        }
      }
      if (collected.length < 5 && !cancelled() && key !== "joseki") {
        // Retry generation once with fresh self-play games rather than
        // filling a theme session with unrelated joseki drills.
        collected.push(...await generatedDrills(key, 5 - collected.length, exclude, setGenText, cancelled));
      }
      if (collected.length === 0 && !cancelled()) {
        collected.push(...josekiDrills(5, exclude));
      }
    } else if (kind.type === "phase") {
      const phase = kind.phase;
      setSessionLabel(`${PHASE_LABEL[phase]} 集中訓練`);
      if (phase === "opening") {
        collected.push(...pickOwn(diagnosis.ownDrills.filter((d) => d.phase === "opening"), 2, exclude));
        collected.push(...josekiDrills(5 - collected.length, exclude));
      } else if (phase === "endgame") {
        collected.push(...pickOwn(diagnosis.ownEndgameDrills, 3, exclude));
        if (collected.length < 5 && !cancelled()) {
          collected.push(...await generatedDrills("endgame", 5 - collected.length, exclude, setGenText, cancelled));
        }
      } else {
        collected.push(...pickOwn(diagnosis.ownDrills.filter((d) => d.phase === "middlegame"), 3, exclude));
        if (collected.length < 5 && !cancelled()) {
          const midWeak = weakCategories.find((k) => k !== "joseki" && k !== "endgame") ?? "reading";
          collected.push(...await generatedDrills(midWeak, 5 - collected.length, exclude, setGenText, cancelled));
        }
      }
      if (collected.length === 0 && !cancelled()) {
        collected.push(...josekiDrills(5, exclude));
      }
    } else {
      setSessionLabel(diagnosis.games > 0 ? "今日のおすすめセット（弱点重み付け）" : "基礎メニュー");
      await addDueReviews(Math.min(3, Math.ceil(menuSize / 3)));
      // Own-mistake drills are weighted toward weak themes (pickOwn sorts by
      // category severity); generated drills split across the top two themes.
      const ownTarget = diagnosis.ownDrills.length > 0
        ? Math.max(0, Math.round(menuSize * 0.6) - collected.length)
        : 0;
      collected.push(...pickOwn(diagnosis.ownDrills, ownTarget, exclude));
      const josekiTarget = menuSize >= 20 ? 4 : menuSize >= 10 ? 2 : 1;
      collected.push(...josekiDrills(Math.min(josekiTarget, menuSize - collected.length), exclude));
      if (!cancelled() && collected.length < menuSize) {
        const genThemes = weakCategories.filter((k) => k !== "joseki").slice(0, 2);
        const themes: CategoryKey[] = genThemes.length > 0 ? genThemes : ["endgame"];
        let remaining = Math.min(menuSize - collected.length, menuSize >= 20 ? 5 : 3);
        for (const theme of themes) {
          if (remaining <= 0 || cancelled()) break;
          const n = themes.length === 1 ? remaining : Math.ceil(remaining / themes.length);
          const made = theme === "endgame"
            ? [...pickOwn(diagnosis.ownEndgameDrills, Math.min(1, n), exclude),
               ...await generatedDrills("endgame", Math.max(0, n - 1), exclude, setGenText, cancelled)]
            : await generatedDrills(theme, n, exclude, setGenText, cancelled);
          collected.push(...made);
          remaining -= made.length;
        }
      }
      if (!cancelled() && collected.length < menuSize) {
        collected.push(...pickOwn(diagnosis.ownDrills, menuSize - collected.length, exclude));
      }
      if (!cancelled() && collected.length < menuSize) {
        collected.push(...await generatedDrills("endgame", menuSize - collected.length, exclude, setGenText, cancelled));
      }
      if (collected.length < menuSize && !cancelled()) {
        collected.push(...josekiDrills(menuSize - collected.length, exclude));
      }
    }

    if (cancelled()) return;
    if (collected.length === 0) {
      setGenText("問題を用意できませんでした。もう一度お試しください");
      return;
    }
    // Interleave sources so the same type does not run consecutively, but
    // keep due Leitner reviews near the front.
    const reviews = collected.filter((d) => d.isReview);
    const rest = collected.filter((d) => !d.isReview).sort(() => Math.random() - 0.5);
    const ordered = [...reviews, ...rest];
    initialCountRef.current = ordered.length;
    requeuedRef.current = new Set();
    setDrills(ordered);
    setIndex(0);
    setChosen(null);
    setAnswered(false);
    setHintUsed(false);
    setPractice(false);
    setResults([]);
    setView("session");
  }

  // ---- Answering --------------------------------------------------------------

  const drill = drills[index] ?? null;

  function judge(d: Drill, sq: number): { correct: boolean; close: boolean; loss: number | null } {
    if (d.bookMoves) {
      const correct = d.bookMoves.includes(sq);
      return { correct, close: false, loss: null };
    }
    const best = d.candidates?.[0]?.scoreDiscs ?? 0;
    const mine = d.candidates?.find((c) => c.move === sq)?.scoreDiscs ?? best;
    const loss = Math.max(0, best - mine);
    return { correct: loss < 0.5, close: loss >= 0.5 && loss <= 2, loss };
  }

  function onCell(sq: number) {
    if (!drill || answered) return;
    if (!legalMoves(Int8Array.from(drill.board), drill.color).includes(sq)) return;
    const verdict = judge(drill, sq);
    const correct = verdict.correct && !hintUsed;
    setChosen(sq);
    setAnswered(true);
    if (practice) return;
    setResults((r) => [...r, { drill, correct, loss: verdict.loss }]);
    recordAttempt.mutate({
      category: drill.category,
      source: drill.source,
      positionKey: drill.id,
      correct,
      lossDiscs: verdict.loss,
      chosen: squareName(sq),
      best: drill.bookMoves
        ? drill.bookMoves.map(squareName).join(" ")
        : drill.bestMove != null
          ? squareName(drill.bestMove)
          : squareName(sq),
    });
    // Missed drills come back once at the end of the session (復習).
    if (!correct && !requeuedRef.current.has(drill.id) && drills.length < initialCountRef.current + 5) {
      requeuedRef.current.add(drill.id);
      setDrills((ds) => [...ds, { ...drill, isReview: true, isRequeue: true }]);
    }
  }

  function nextDrill() {
    if (index + 1 >= drills.length) {
      setView("summary");
      return;
    }
    const next = drills[index + 1]!;
    setIndex(index + 1);
    setChosen(null);
    setAnswered(false);
    setHintUsed(false);
    setPractice(next.isRequeue === true);
  }

  function retryDrill() {
    setChosen(null);
    setAnswered(false);
    setHintUsed(false);
    setPractice(true);
  }

  // ---- Analyze unanalyzed history games ---------------------------------------

  async function analyzeHistory() {
    const token = ++analyzeTokenRef.current;
    const cancelled = () => analyzeTokenRef.current !== token;
    const targets = unanalyzedGames.slice(0, 3);
    for (let i = 0; i < targets.length; i++) {
      if (cancelled()) break;
      const game = targets[i]!;
      const kifu = game.kifu.split(" ").filter(Boolean);
      const playerColor = (game.playerColor === "black" ? BLACK : WHITE) as Color;
      setAnalyzeText(`対局を解析中… ${i + 1}/${targets.length}局`);
      const analyses = await analyzeGame(
        kifu,
        playerColor,
        (done, total) => {
          if (!cancelled()) setAnalyzeText(`対局を解析中… ${i + 1}/${targets.length}局（${done}/${total}手）`);
        },
        cancelled,
      );
      if (cancelled()) break;
      if (analyses.length > 0) {
        try {
          await api.saveAnalysis({
            kifu: game.kifu,
            playerColor: game.playerColor,
            version: ANALYSIS_VERSION,
            data: JSON.stringify(analyses),
          });
        } catch {
          // Save failure: the diagnosis just will not include this game.
        }
      }
    }
    setAnalyzeText(null);
    void queryClient.invalidateQueries({ queryKey: ["saved-analyses"] });
  }

  // ---- Render -------------------------------------------------------------------

  if (view === "generating") {
    return (
      <div className="mx-auto w-full max-w-xl">
        <TrainingHeader onClose={() => { genTokenRef.current++; setView("home"); }} closeLabel="訓練トップへ戻る" />
        <section className="rounded-2xl bg-[var(--surface)] p-6 text-center shadow-sm" aria-live="polite">
          <span
            aria-hidden="true"
            className="mx-auto block h-8 w-8 animate-spin rounded-full border-[3px] border-[var(--border)] border-t-[var(--accent)]"
          />
          <p className="mt-3 text-sm">{genText}</p>
          <p className="mt-1 text-xs text-[var(--dim)]">
            自分の悪手局面と、テーマの罠を含むことを解析で確認した生成局面から出題します
          </p>
          <button
            type="button"
            onClick={() => { genTokenRef.current++; setView("home"); }}
            className="mt-4 min-h-11 rounded-xl bg-[var(--bg)] px-4 text-sm font-medium"
          >
            キャンセル
          </button>
        </section>
      </div>
    );
  }

  if (view === "session" && drill) {
    const verdict = chosen != null ? judge(drill, chosen) : null;
    const correct = verdict != null && verdict.correct && !hintUsed;
    const legal = legalMoves(Int8Array.from(drill.board), drill.color);
    const bestScore = drill.candidates?.[0]?.scoreDiscs ?? null;
    const chosenScore = chosen != null
      ? drill.candidates?.find((c) => c.move === chosen)?.scoreDiscs ?? null
      : null;
    const scores: Record<number, { label: string; loss: number; isBest?: boolean; isPlayed?: boolean; selected?: boolean }> = {};
    if (answered && drill.candidates && bestScore != null) {
      for (const c of drill.candidates) {
        const loss = Math.max(0, bestScore - c.scoreDiscs);
        scores[c.move] = {
          label: loss < 0.05 ? "0" : `-${drill.exact ? Math.round(loss) : f1(loss)}`,
          loss,
          isBest: c.move === drill.bestMove,
          isPlayed: drill.playedMove === c.move,
          selected: chosen === c.move,
        };
      }
    }
    const markers: Record<number, { label: string; kind: "candidate" | "joseki" | "best" }> = {};
    if (!answered && hintUsed) {
      const hintSq = drill.bookMoves?.[0] ?? drill.bestMove;
      if (hintSq != null) markers[hintSq] = { label: "ヒ", kind: "candidate" };
    }
    if (answered && drill.bookMoves) {
      for (const sq of drill.bookMoves) markers[sq] = { label: "定", kind: "joseki" };
    }
    const sessionCorrect = results.filter((r) => r.correct).length;

    return (
      <div className="mx-auto w-full max-w-xl lg:max-w-5xl">
        <TrainingHeader
          onClose={() => setView(results.length > 0 ? "summary" : "home")}
          closeLabel="訓練を終了する"
        />
        <div className="flex flex-col gap-2.5 lg:grid lg:grid-cols-[minmax(0,560px)_minmax(320px,1fr)] lg:items-start lg:gap-x-5">
          <div
            className="mx-auto w-full max-w-[560px] lg:mx-0"
            style={{ containerType: "inline-size" }}
          >
            <Board
              board={drill.board}
              legal={answered ? [] : legal}
              showLegalDots={!answered}
              lastMove={null}
              flipped={[]}
              hintSq={null}
              moveCount={0}
              playerColor={drill.color}
              interactive={!answered}
              onCell={onCell}
              markers={markers}
              scores={answered && drill.candidates ? scores : undefined}
              selectedSq={answered ? chosen : null}
            />
          </div>

          <div className="min-w-0">
            <section className="rounded-2xl bg-[var(--surface)] p-3 shadow-sm sm:p-4" aria-label="問題">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="rounded-full bg-[var(--bg)] px-2 py-1 font-bold">{sessionLabel}</span>
                <span className="tabular-nums text-[var(--dim)]">
                  第{index + 1}問 / 全{drills.length}問
                </span>
                <span className="tabular-nums text-[var(--dim)]">
                  正解 {sessionCorrect}/{results.length}
                </span>
                {drill.isReview && (
                  <span className="rounded-full bg-amber-100 px-2 py-1 font-bold text-amber-900 dark:bg-amber-900/50 dark:text-amber-300">
                    復習問題
                  </span>
                )}
              </div>
              <div
                className="mt-2 h-1.5 overflow-hidden rounded-full bg-[var(--bg)]"
                role="progressbar"
                aria-valuenow={index + 1}
                aria-valuemin={1}
                aria-valuemax={drills.length}
                aria-label={`進捗 第${index + 1}問 全${drills.length}問`}
              >
                <div
                  className="h-full bg-[var(--accent)] transition-[width]"
                  style={{ width: `${((index + 1) / drills.length) * 100}%` }}
                />
              </div>
              {saveError && (
                <p className="mt-2 text-xs text-red-600" role="alert">
                  訓練結果の保存に失敗しました（この問題は成績・復習に記録されていません）
                </p>
              )}
              <p className="mt-2.5 text-sm">
                <span className="font-bold">{CATEGORIES[drill.category].label}</span>
                <span className="ml-2 text-[var(--dim)]">{drill.context}</span>
              </p>
              <p className="mt-1 text-sm">
                <span className={`${drill.color === BLACK ? "stone-black" : "stone-white"} mr-1.5 inline-block h-4 w-4 rounded-full align-[-2px]`} aria-hidden="true" />
                あなたは{drill.color === BLACK ? "黒" : "白"}番です。{drill.prompt}
              </p>
              <p className="mt-1 text-xs text-[var(--dim)]">{CATEGORIES[drill.category].advice}</p>

              {!answered && (
                <button
                  type="button"
                  disabled={hintUsed}
                  onClick={() => setHintUsed(true)}
                  className="mt-2 min-h-11 rounded-xl bg-[var(--bg)] px-4 text-sm font-medium disabled:opacity-40"
                >
                  {hintUsed ? "ヒント表示中（不正解扱い）" : "ヒント（不正解扱い）"}
                </button>
              )}

              {answered && verdict && chosen != null && (
                <div aria-live="polite">
                  <p className="mt-3 text-base font-bold">
                    {correct ? (
                      <span className="text-emerald-700 dark:text-emerald-400">○ 正解</span>
                    ) : verdict.close && !hintUsed ? (
                      <span className="text-amber-700 dark:text-amber-400">△ 惜しい</span>
                    ) : (
                      <span className="text-red-700 dark:text-red-400">× 不正解</span>
                    )}
                    <span className="ml-2 font-mono">{squareName(chosen)}</span>
                    {verdict.loss != null && (
                      <span className="ml-2 text-sm font-medium text-[var(--dim)]">
                        {verdict.loss < 0.05
                          ? "最善手です"
                          : `約${drill.exact ? Math.round(verdict.loss) : f1(verdict.loss)}石損（最善は ${drill.bestMove != null ? squareName(drill.bestMove) : "—"}）`}
                        {drill.exact ? "・完全読み" : "・推定"}
                      </span>
                    )}
                    {hintUsed && <span className="ml-2 text-sm font-medium text-[var(--dim)]">ヒント使用のため不正解扱いです</span>}
                    {practice && <span className="ml-2 text-sm font-medium text-[var(--dim)]">（練習・記録されません）</span>}
                  </p>

                  {drill.bookMoves ? (
                    <p className="mt-1.5 text-sm">
                      {drill.josekiName && <>この局面は「{drill.josekiName}」。定石手は </>}
                      <span className="font-mono font-bold text-emerald-700 dark:text-emerald-400">
                        {drill.bookMoves.map(squareName).join(" ")}
                      </span>
                      {drill.continuation && drill.continuation.length > 1 && (
                        <>
                          。このラインは{" "}
                          <span className="font-mono">{drill.continuation.join(" ")}</span> と続きます
                        </>
                      )}
                      {drill.bookMoves.length > 1 && <>（いずれも定石手で正解です）</>}。
                    </p>
                  ) : (
                    <>
                      {bestScore != null && (
                        <div className="mt-2">
                          <EvalBar evalUserDiscs={bestScore} exact={drill.exact} label={`最善手の評価 ${formatDiscs(bestScore, drill.exact)}石`} />
                        </div>
                      )}
                      {chosenScore != null && bestScore != null && (
                        <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">
                          {explainMove({
                            board: drill.board,
                            color: drill.color,
                            sq: chosen,
                            scoreDiscs: chosenScore,
                            bestScoreDiscs: bestScore,
                            bestSq: drill.bestMove,
                            exact: drill.exact,
                          }).map((reason, i) => (
                            <li key={i}>{reason}</li>
                          ))}
                        </ul>
                      )}
                      {drill.bestMove != null && drill.bestMove !== chosen && bestScore != null && (
                        <div className="mt-2 text-sm">
                          <p className="font-bold">
                            最善手 <span className="font-mono">{squareName(drill.bestMove)}</span> の理由
                          </p>
                          <ul className="mt-1 list-disc space-y-1 pl-5">
                            {explainMove({
                              board: drill.board,
                              color: drill.color,
                              sq: drill.bestMove,
                              scoreDiscs: bestScore,
                              bestScoreDiscs: bestScore,
                              bestSq: drill.bestMove,
                              exact: drill.exact,
                            }).slice(0, 2).map((reason, i) => (
                              <li key={i}>{reason}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                      <p className="mt-2 text-xs text-[var(--dim)]">
                        盤面の数字は最善手との差（石損）です。緑が最善、赤いほど損が大きい手です。
                      </p>
                    </>
                  )}

                  {drill.source === "own" && drill.playedMove != null && (
                    <p className="mt-1.5 text-sm text-[var(--dim)]">
                      実戦では <span className="font-mono font-bold text-[var(--text)]">{squareName(drill.playedMove)}</span>
                      {drill.playedLoss != null && <> と打って約{f1(drill.playedLoss)}石損していました</>}
                      {chosen === drill.playedMove && !correct ? "。同じ手を選んでしまいました" : ""}
                      。
                    </p>
                  )}

                  {!drill.bookMoves && drill.pv && drill.pv.length > 0 && (
                    <p className="mt-2 text-sm text-[var(--dim)]">
                      読み筋（最善手から）:{" "}
                      <span className="font-mono font-bold text-[var(--text)]">
                        {drill.pv.join(" ")}
                      </span>
                      {drill.exact ? "（完全読み）" : drill.bookMoves ? "（定石ライン）" : "（推定）"}
                    </p>
                  )}

                  <button
                    type="button"
                    onClick={() =>
                      onRetryGame({
                        board: drill.board,
                        color: drill.color,
                        kifuPrefix: drill.kifuPrefix,
                      })
                    }
                    className="mt-3 min-h-11 w-full rounded-xl border-2 border-[var(--accent)] px-3 text-sm font-bold text-[var(--accent)] active:opacity-80"
                  >
                    この局面からAIと対戦（{levelDisplayName(level)}・リトライ対局）
                  </button>
                  <div className="mt-2 grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      onClick={retryDrill}
                      className="min-h-11 rounded-xl bg-[var(--bg)] px-3 text-sm font-bold"
                    >
                      もう一度挑戦
                    </button>
                    <button
                      type="button"
                      onClick={nextDrill}
                      className="min-h-11 rounded-xl bg-[var(--accent)] px-3 text-sm font-bold text-[var(--on-accent)] active:opacity-80"
                    >
                      {index + 1 >= drills.length ? "結果を見る" : "次の問題へ"}
                    </button>
                  </div>
                </div>
              )}
            </section>
          </div>
        </div>
      </div>
    );
  }

  if (view === "summary") {
    const correctCount = results.filter((r) => r.correct).length;
    const byCategory = new Map<CategoryKey, { total: number; correct: number }>();
    for (const r of results) {
      const entry = byCategory.get(r.drill.category) ?? { total: 0, correct: 0 };
      entry.total++;
      if (r.correct) entry.correct++;
      byCategory.set(r.drill.category, entry);
    }
    const missed = results.filter((r) => !r.correct);
    return (
      <div className="mx-auto w-full max-w-xl">
        <TrainingHeader onClose={onClose} closeLabel="対局画面へ戻る" />
        <section className="rounded-2xl bg-[var(--surface)] p-4 shadow-sm" aria-label="訓練結果">
          <h2 className="text-base font-bold">{sessionLabel} の結果</h2>
          <p className="mt-2 text-3xl font-bold tabular-nums">
            {correctCount}<span className="text-lg text-[var(--dim)]"> / {results.length}問正解</span>
            {results.length > 0 && (
              <span className="ml-2 text-lg text-[var(--accent)]">
                {Math.round((correctCount / results.length) * 100)}%
              </span>
            )}
          </p>
          <p className="mt-1 text-sm text-[var(--dim)]">
            {results.length > 0 && correctCount === results.length
              ? "全問正解です。この調子で難易度を上げた対局でも同じ判断ができるか試してください。"
              : missed.length > 0
                ? "間違えた局面は復習待ちに登録され、次回のメニューで優先的に出題されます。"
                : ""}
          </p>
          {byCategory.size > 0 && (
            <ul className="mt-3 divide-y divide-[var(--border)]">
              {[...byCategory.entries()].map(([key, v]) => (
                <li key={key} className="flex items-center justify-between py-2 text-sm">
                  <span className="font-medium">{CATEGORIES[key].label}</span>
                  <span className="tabular-nums text-[var(--dim)]">{v.correct}/{v.total}問正解</span>
                </li>
              ))}
            </ul>
          )}
          {missed.length > 0 && (
            <>
              <h3 className="mt-3 text-sm font-bold">間違えた問題</h3>
              <ul className="mt-1 space-y-1 text-sm text-[var(--dim)]">
                {missed.map((r, i) => (
                  <li key={i}>
                    {CATEGORIES[r.drill.category].label}・{r.drill.context}
                    {r.loss != null && <>（約{f1(r.loss)}石損）</>}
                    {r.drill.bestMove != null && (
                      <> — 最善は <span className="font-mono font-bold text-[var(--text)]">{squareName(r.drill.bestMove)}</span></>
                    )}
                  </li>
                ))}
              </ul>
            </>
          )}
          <div className="mt-4 grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={() => void buildSession(sessionKind)}
              className="min-h-11 rounded-xl bg-[var(--accent)] px-3 text-sm font-bold text-[var(--on-accent)] active:opacity-80"
            >
              もう1セット
            </button>
            <button
              type="button"
              onClick={() => setView("home")}
              className="min-h-11 rounded-xl bg-[var(--bg)] px-3 text-sm font-bold"
            >
              訓練トップへ
            </button>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="mt-2 min-h-11 w-full rounded-xl border border-[var(--border)] px-3 text-sm font-medium"
          >
            対局画面へ戻る
          </button>
        </section>
      </div>
    );
  }

  // ---- Home ---------------------------------------------------------------------
  const stats = statsQuery.data;
  const topWeaknesses = diagnosis.categories.filter((c) => c.count > 0).slice(0, 5);
  const maxSeverity = Math.max(1, ...diagnosis.categories.map((c) => c.severity));
  const menuComposition = diagnosis.ownDrills.length > 0
    ? `自分の悪手再現 ${Math.round(menuSize * 0.6)}問を中心に、定石暗記と${topWeaknesses[0] ? CATEGORIES[topWeaknesses[0].key].label : "終盤"}の生成問題を混ぜた${menuSize}問`
    : `定石暗記・終盤詰め・中盤の最善手探しを混ぜた基礎${menuSize}問（対局の解析がたまると自分の弱点中心に変わります）`;

  return (
    <div className="mx-auto w-full max-w-xl lg:max-w-3xl">
      <TrainingHeader onClose={onClose} closeLabel="対局画面へ戻る" />

      {/* Daily menu */}
      <section className="rounded-2xl bg-[var(--surface)] p-3 shadow-sm sm:p-4" aria-label="今日のメニュー">
        <h2 className="text-sm font-bold">{diagnosis.games > 0 ? "今日のおすすめセット（弱点重み付け）" : "基礎メニュー"}</h2>
        <p className="mt-1 text-sm text-[var(--dim)]">{menuComposition}</p>
        {(statsQuery.data?.leitner.due ?? 0) > 0 && (
          <p className="mt-1 text-sm text-amber-700 dark:text-amber-400">
            Leitner方式の復習期日が来た局面が{statsQuery.data!.leitner.due}問あります。セットの冒頭で優先出題されます。
          </p>
        )}
        <div className="mt-2.5 flex items-center gap-2" role="group" aria-label="問題数">
          {([5, 10, 20] as const).map((size) => (
            <button
              key={size}
              type="button"
              aria-pressed={menuSize === size}
              onClick={() => setMenuSize(size)}
              className={`min-h-11 flex-1 rounded-xl border-2 px-3 text-sm ${
                menuSize === size
                  ? "border-[var(--accent)] bg-[#e7f1ea] font-bold dark:bg-[#1e3328]"
                  : "border-[var(--border)]"
              }`}
            >
              {size}問
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => void buildSession({ type: "menu" })}
          className="mt-2.5 w-full rounded-xl bg-[var(--accent)] py-3 text-base font-bold text-[var(--on-accent)] active:opacity-80"
        >
          訓練開始
        </button>
        <p className="mt-1.5 text-xs text-[var(--dim)]">
          判定は最善手との石損で行います（正解: 0.5石未満／惜しい: 2石以下／不正解: 2石超。定石ドリルは定石手で正解）。
          中盤以前の石損は推定、空き16マス以下の終盤は完全読みで正確です。
          間違えた問題はその場で再出題され、Leitner方式で間隔を空けて復習に出ます。
        </p>
      </section>

      {/* Weakness diagnosis */}
      <section className="mt-2.5 rounded-2xl bg-[var(--surface)] p-3 shadow-sm sm:p-4" aria-label="弱点診断">
        <h2 className="flex items-center gap-2 text-sm font-bold">
          弱点プロファイル
          {diagnosis.games > 0 && diagnosis.games < 3 && (
            <span className="rounded-md bg-amber-100 px-1.5 py-0.5 text-[11px] font-bold text-amber-900 dark:bg-amber-900/50 dark:text-amber-300">
              データ不足
            </span>
          )}
        </h2>
        {savedQuery.isPending ? (
          <p className="mt-2 text-sm text-[var(--dim)]">保存済み解析を読み込み中…</p>
        ) : savedQuery.isError ? (
          <p className="mt-2 text-sm text-red-600">保存済み解析の読み込みに失敗しました</p>
        ) : diagnosis.games === 0 ? (
          <div className="mt-2 text-sm">
            <p className="text-[var(--dim)]">
              まだ解析済みの対局がありません。対局後に感想戦を開くと全手解析が保存され、
              ここにあなたの弱点（角の献上・定石外れ・終盤の取りこぼしなど）が表示されます。
            </p>
            {unanalyzedGames.length > 0 && (
              <p className="mt-1.5">
                履歴に未解析の対局が{unanalyzedGames.length}局あります。今すぐ解析して診断できます。
              </p>
            )}
          </div>
        ) : (
          <>
            <p className="mt-1.5 text-sm text-[var(--dim)]">
              解析済み{diagnosis.games}局・あなたの{diagnosis.userMoves}手から診断
              （平均石損{diagnosis.avgLoss.toFixed(2)}石/手、最善手率{Math.round(diagnosis.bestRate * 100)}%）
              {diagnosis.games < 3 && "。解析済み対局が少ないためデータ不足で、弱点の断定はできません（参考値）"}
            </p>
            {topWeaknesses.length === 0 ? (
              <p className="mt-2 text-sm">
                疑問手以上の大きな弱点は検出されませんでした。基礎メニューで正確さを維持しましょう。
              </p>
            ) : (
              <ol className="mt-2 space-y-2.5">
                {topWeaknesses.map((c, i) => (
                  <li key={c.key}>
                    <div className="flex flex-wrap items-baseline gap-x-2 text-sm">
                      <span className="font-bold">
                        {i + 1}. {CATEGORIES[c.key].label}
                      </span>
                      <span className="tabular-nums text-[var(--dim)]">
                        該当{c.count}回・石損合計約{f1(c.totalLoss)}石・平均{f1(c.totalLoss / Math.max(1, c.count))}石/回・{c.games}局で発生
                      </span>
                    </div>
                    <div className="mt-1 h-2 overflow-hidden rounded-full bg-[var(--bg)]" aria-hidden="true">
                      <div
                        className="h-full rounded-full bg-red-500/80"
                        style={{ width: `${Math.max(6, (c.severity / maxSeverity) * 100)}%` }}
                      />
                    </div>
                  </li>
                ))}
              </ol>
            )}
            <div className="mt-3 grid grid-cols-3 gap-2 text-center text-sm">
              <PhaseStat label="序盤" value={diagnosis.phaseAvgLoss.opening} />
              <PhaseStat label="中盤" value={diagnosis.phaseAvgLoss.middlegame} />
              <PhaseStat label="終盤" value={diagnosis.phaseAvgLoss.endgame} />
            </div>
            <p className="mt-2 text-xs leading-snug text-[var(--dim)]">
              フェーズ別は1手あたりの平均石損（中盤以前は推定）。
              {diagnosis.exactMoves > 0 && (
                <>完全読み範囲の取りこぼしは合計約{f1(diagnosis.exactLoss)}石（正確な値）。</>
              )}
              {diagnosis.josekiDeviations > 0 && (
                <>定石から外れた手は{diagnosis.josekiDeviations}回で約{f1(diagnosis.josekiDeviationLoss)}石損（推定）。</>
              )}
            </p>
          </>
        )}

        {unanalyzedGames.length > 0 && (
          <div className="mt-3">
            {analyzeText ? (
              <div className="flex items-center gap-2 text-sm" aria-live="polite">
                <span
                  aria-hidden="true"
                  className="h-4 w-4 shrink-0 animate-spin rounded-full border-2 border-[var(--border)] border-t-[var(--accent)]"
                />
                <span className="flex-1">{analyzeText}</span>
                <button
                  type="button"
                  onClick={() => { analyzeTokenRef.current++; setAnalyzeText(null); }}
                  className="min-h-11 rounded-lg bg-[var(--bg)] px-3 text-sm font-medium"
                >
                  中止
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => void analyzeHistory()}
                className="min-h-11 w-full rounded-xl bg-[var(--bg)] px-3 text-sm font-bold"
              >
                未解析の対局を解析して診断を更新（最大3局・1局あたり数十秒かかる場合があります）
              </button>
            )}
          </div>
        )}
      </section>

      {/* Phase training */}
      <section className="mt-2.5 rounded-2xl bg-[var(--surface)] p-3 shadow-sm sm:p-4" aria-label="フェーズ別訓練">
        <h2 className="text-sm font-bold">フェーズ別訓練（各5問）</h2>
        <div className="mt-2 grid grid-cols-3 gap-2">
          {(
            [
              ["opening", "定石・序盤の判断"],
              ["middlegame", "着手数と形の判断"],
              ["endgame", "完全読みの詰め"],
            ] as Array<[PhaseKey, string]>
          ).map(([phase, desc]) => (
            <button
              key={phase}
              type="button"
              onClick={() => void buildSession({ type: "phase", phase })}
              aria-label={`${PHASE_LABEL[phase]}の訓練を開始`}
              className="min-h-11 rounded-xl border border-[var(--border)] px-2 py-2.5 text-center active:bg-[var(--bg)]"
            >
              <span className="block text-sm font-bold">{PHASE_LABEL[phase]}</span>
              <span className="mt-0.5 block text-[11px] text-[var(--dim)]">{desc}</span>
            </button>
          ))}
        </div>
      </section>

      {/* Theme training */}
      <section className="mt-2.5 rounded-2xl bg-[var(--surface)] p-3 shadow-sm sm:p-4" aria-label="テーマ別訓練">
        <h2 className="text-sm font-bold">テーマ別訓練（各5問）</h2>
        <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2">
          {CATEGORY_KEYS.map((key) => {
            const diag = diagnosis.categories.find((c) => c.key === key);
            const stat = statsByCategory.get(key);
            return (
              <button
                key={key}
                type="button"
                onClick={() => void buildSession({ type: "category", key })}
                aria-label={`${CATEGORIES[key].label}の訓練を開始`}
                className="min-h-11 rounded-xl border border-[var(--border)] px-3 py-2.5 text-left active:bg-[var(--bg)]"
              >
                <span className="flex items-baseline justify-between gap-2">
                  <span className="text-sm font-bold">{CATEGORIES[key].label}</span>
                  {diag && diag.count > 0 ? (
                    <span className="shrink-0 rounded-md bg-red-100 px-1.5 py-0.5 text-[11px] font-bold text-red-800 dark:bg-red-900/50 dark:text-red-300">
                      弱点 約{f1(diag.totalLoss)}石損
                    </span>
                  ) : diagnosis.games > 0 ? (
                    <span className="shrink-0 rounded-md bg-emerald-100 px-1.5 py-0.5 text-[11px] font-bold text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-300">
                      該当なし
                    </span>
                  ) : null}
                </span>
                <span className="mt-0.5 block text-xs text-[var(--dim)]">{CATEGORIES[key].desc}</span>
                {stat && stat.attempts > 0 && (
                  <span className="mt-1 block text-xs tabular-nums text-[var(--dim)]">
                    訓練成績 {stat.correct}/{stat.attempts}問正解（{Math.round((stat.correct / stat.attempts) * 100)}%）
                    {stat.avgLossDiscs != null && <>・平均{stat.avgLossDiscs.toFixed(2)}石損</>}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      </section>

      {/* Training stats */}
      <section className="mt-2.5 rounded-2xl bg-[var(--surface)] p-3 shadow-sm sm:p-4" aria-label="訓練成績">
        <h2 className="text-sm font-bold">訓練成績</h2>
        {statsQuery.isPending ? (
          <p className="mt-2 text-sm text-[var(--dim)]">読み込み中…</p>
        ) : !stats || stats.total === 0 ? (
          <p className="mt-2 text-sm text-[var(--dim)]">
            まだ訓練記録がありません。最初の1セットを終えると、ここに正解率と復習待ちが表示されます。
          </p>
        ) : (
          <>
            <div className="mt-2 grid grid-cols-4 gap-2 text-center">
              <StatBox label="今日の達成" value={`${stats.today.attempts}問`} />
              <StatBox
                label="今日の正解率"
                value={stats.today.attempts > 0 ? `${Math.round((stats.today.correct / stats.today.attempts) * 100)}%` : "—"}
              />
              <StatBox label="累計正解率" value={`${Math.round((stats.correct / stats.total) * 100)}%`} />
              <StatBox label="連続正解" value={`${stats.streak}問`} />
            </div>
            <p className="mt-2 text-sm tabular-nums text-[var(--dim)]">
              累計{stats.total}問・復習期日到来{stats.leitner.due}問
            </p>
            <div className="mt-1.5 flex items-end gap-1.5" aria-label="Leitner方式の箱の分布">
              {stats.leitner.boxes.map((count, i) => (
                <div key={i} className="flex-1 text-center">
                  <div
                    className="mx-auto w-full rounded-t bg-[var(--accent)]/70"
                    style={{ height: `${6 + Math.min(34, count * 4)}px` }}
                    aria-hidden="true"
                  />
                  <div className="mt-0.5 text-[10px] tabular-nums text-[var(--dim)]">
                    箱{i + 1}・{count}問
                  </div>
                </div>
              ))}
            </div>
            <p className="mt-1 text-xs text-[var(--dim)]">
              Leitner方式: 正解で箱が上がり出題間隔が空きます（箱2=1日後、箱3=3日後、箱4=7日後、箱5=14日後）。
              不正解は箱1に戻り、次回すぐ復習に出ます。
            </p>
          </>
        )}
        {stats?.lastTrainedAt && (
          <p className="mt-2 text-xs text-[var(--dim)]">
            最終訓練:{" "}
            {new Date(stats.lastTrainedAt).toLocaleString("ja-JP", {
              month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit",
            })}
          </p>
        )}
      </section>
    </div>
  );
}

function TrainingHeader({ onClose, closeLabel }: { onClose: () => void; closeLabel: string }) {
  return (
    <div className="flex items-center gap-2 pb-2 pt-1">
      <button
        type="button"
        onClick={onClose}
        aria-label={closeLabel}
        className="flex min-h-11 items-center gap-1 rounded-full bg-[var(--surface)] px-3 text-sm font-bold shadow-sm"
      >
        <span aria-hidden="true">←</span> 戻る
      </button>
      <h1 className="text-base font-bold">訓練モード</h1>
      <span className="text-xs text-[var(--dim)]">自分の弱点を強化</span>
    </div>
  );
}

function PhaseStat({ label, value }: { label: string; value: number | null }) {
  return (
    <div className="rounded-xl bg-[var(--bg)] px-1 py-2">
      <div className="text-xs font-bold">{label}</div>
      <div className="mt-0.5 tabular-nums">
        {value == null ? "—" : `${value.toFixed(2)}石/手`}
      </div>
    </div>
  );
}

function StatBox({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl bg-[var(--bg)] px-1 py-2">
      <div className="text-xs font-bold text-[var(--dim)]">{label}</div>
      <div className="mt-0.5 text-base font-bold tabular-nums">{value}</div>
    </div>
  );
}
