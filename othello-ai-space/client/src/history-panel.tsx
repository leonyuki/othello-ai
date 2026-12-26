// Past games list: AI games, imported kifu, and Othello Quest games
// (imported with source='import' and quest details recorded in the memo, or
// source='quest' with structured columns). Filters by source / quest mode,
// opponent search, and each row opens the post-game review (感想戦).
//
// Outcome display: for quest games that ended by resignation / timeout /
// disconnect the stone counts do not decide the winner, so the memo's
// recorded outcome (e.g. "投了（白）で勝利") takes priority over `result`,
// which for those rows was derived from the mid-game counts at import.

import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, type ApiResponse } from "./api";
import { BLACK, WHITE, levelDisplayName, type Color } from "./othello";
import { KifuImportPanel } from "./kifu-import-panel";
import {
  COMMENTARY_VERSION,
  buildAnalysisCommentary,
  buildLightCommentary,
  type CommentaryContext,
} from "./commentary";
import { ANALYSIS_VERSION, type MoveAnalysis } from "./analysis";
import type { ReviewGame } from "./review";

type HistoryGame = ApiResponse<typeof api, "getHistory">["games"][number];
type SourceFilter = "all" | "quest" | "ai" | "import" | "pvp";
type ModeFilter = "all" | "5min" | "1min" | "xot";
type Outcome = "win" | "lose" | "draw" | "unfinished";

const MODE_LABEL: Record<string, string> = { "5min": "5分", "1min": "1分", xot: "XOT" };
const REASON_LABEL: Record<string, string> = {
  resign: "投了",
  timeup: "時間切れ",
  timeout: "時間切れ",
  disconnect: "切断",
};

interface QuestMemo {
  mode: "5min" | "1min" | "xot";
  date: string; // YYYY-MM-DD
  gameId: string;
  opponentRating: number;
  playerRatingBefore: number;
  playerRatingAfter: number;
  endReason: string | null; // 投了 / 時間切れ / 切断
  loserColor: "black" | "white" | null;
  outcome: "win" | "lose" | null;
}

// Memo format examples (fictional values):
// オセロクエスト5分 2026-01-01 abcdefghijkl 相手R1800 自分R1780→1775
// オセロクエスト1分 2026-01-02 mnopqrstuvwx 相手R1700 自分R1650→1660 投了（白）で勝利
const QUEST_MEMO_RE =
  /^オセロクエスト(5分|1分|XOT)\s+(\d{4}-\d{2}-\d{2})\s+(\S+)\s+相手R(\d+)\s+自分R(\d+)→(\d+)(?:\s+(投了|時間切れ|切断)（(黒|白)）で(勝利|敗北))?/;

function parseQuestMemo(memo: string | null): QuestMemo | null {
  if (!memo) return null;
  const m = QUEST_MEMO_RE.exec(memo);
  if (!m) return null;
  return {
    mode: m[1] === "5分" ? "5min" : m[1] === "1分" ? "1min" : "xot",
    date: m[2]!,
    gameId: m[3]!,
    opponentRating: Number(m[4]),
    playerRatingBefore: Number(m[5]),
    playerRatingAfter: Number(m[6]),
    endReason: m[7] ?? null,
    loserColor: m[8] ? (m[8] === "黒" ? "black" : "white") : null,
    outcome: m[9] ? (m[9] === "勝利" ? "win" : "lose") : null,
  };
}

const PVP_MEMO_RE = /^人対人（同じ端末） 黒: (.*) \/ 白: (.*)$/;

interface GameView {
  /** Human-vs-human names from the memo (source='pvp'). */
  pvpNames: { black: string; white: string } | null;
  game: HistoryGame;
  isQuest: boolean;
  mode: "5min" | "1min" | "xot" | null;
  /** Sort/display date (ms). Quest memo dates are JST calendar dates. */
  dateMs: number;
  dateLabel: string;
  outcome: Outcome;
  /** e.g. 相手投了 / 時間切れ / 投了 — why the game ended early. */
  endLabel: string | null;
  opponentRating: number | null;
  playerRatingLabel: string | null;
  playerRatingBefore: number | null;
}

function toView(game: HistoryGame): GameView {
  const memo = parseQuestMemo(game.memo);
  const isQuest = game.source === "quest" || memo != null;
  const pvpMatch = game.source === "pvp" ? PVP_MEMO_RE.exec(game.memo ?? "") : null;
  const pvpNames = pvpMatch
    ? { black: pvpMatch[1]!, white: pvpMatch[2]! }
    : game.source === "pvp"
      ? { black: "黒", white: game.opponentName ?? "白" }
      : null;
  const mode = game.mode ?? memo?.mode ?? null;

  let dateMs = new Date(game.createdAt).getTime();
  let dateLabel = new Date(game.createdAt).toLocaleString("ja-JP", {
    month: "numeric",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
  if (game.playedAt) {
    dateMs = new Date(game.playedAt).getTime();
    dateLabel = new Date(game.playedAt).toLocaleString("ja-JP", {
      year: "numeric",
      month: "numeric",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } else if (memo) {
    // Memo date is the JST calendar date; anchor at noon JST for sorting.
    dateMs = new Date(`${memo.date}T12:00:00+09:00`).getTime();
    const [y, mo, d] = memo.date.split("-").map(Number);
    dateLabel = `${y}/${mo}/${d}`;
  }

  // Outcome: memo (quest resign/timeout/disconnect) > structured endReason
  // > result for finished games; unfinished imports stay 途中.
  let outcome: Outcome;
  let endLabel: string | null = null;
  if (memo?.outcome) {
    outcome = memo.outcome;
    // A win by early ending means the opponent resigned / timed out /
    // disconnected; derive the label from the outcome so it can never
    // contradict the badge.
    endLabel = memo.endReason
      ? outcome === "win"
        ? `相手${memo.endReason}`
        : memo.endReason
      : null;
  } else if (game.endReason && game.endReason !== "score") {
    outcome = game.result;
    const reason = REASON_LABEL[game.endReason] ?? game.endReason;
    endLabel = outcome === "win" ? `相手${reason}` : reason;
  } else if (game.finished) {
    outcome = game.result;
    if (game.resigned) {
      endLabel =
        game.source === "pvp"
          ? outcome === "win"
            ? "白投了"
            : "黒投了"
          : "投了";
    }
  } else {
    outcome = "unfinished";
  }

  return {
    game,
    pvpNames,
    isQuest,
    mode,
    dateMs,
    dateLabel,
    outcome,
    endLabel,
    opponentRating: game.opponentRating ?? memo?.opponentRating ?? null,
    playerRatingLabel: memo
      ? `自分R${memo.playerRatingBefore}→${memo.playerRatingAfter}`
      : game.playerRating != null
        ? `自分R${game.playerRating}`
        : null,
    playerRatingBefore: memo?.playerRatingBefore ?? game.playerRating ?? null,
  };
}

/** Context the one-sentence commentary is generated from. */
function commentaryContext(view: GameView): CommentaryContext {
  const g = view.game;
  return {
    playerColor: (g.playerColor === "black" ? BLACK : WHITE) as Color,
    outcome: view.outcome,
    endLabel: view.endLabel,
    blackCount: g.blackCount,
    whiteCount: g.whiteCount,
    opponentRating: view.opponentRating,
    playerRating: view.playerRatingBefore,
    level: g.source === "ai" ? g.level : null,
    modeLabel: view.mode ? MODE_LABEL[view.mode] : null,
    finished: g.finished && view.endLabel == null,
  };
}

const OUTCOME_BADGE: Record<Outcome, { text: string; className: string }> = {
  win: { text: "勝ち", className: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-300" },
  lose: { text: "負け", className: "bg-red-100 text-red-800 dark:bg-red-900/50 dark:text-red-300" },
  draw: { text: "引き分け", className: "bg-neutral-200 text-neutral-700 dark:bg-neutral-700 dark:text-neutral-200" },
  unfinished: { text: "途中（結果未確定）", className: "bg-amber-100 text-amber-900 dark:bg-amber-900/50 dark:text-amber-300" },
};

function pairKifu(kifu: string[]): string[] {
  const pairs: string[] = [];
  for (let i = 0; i < kifu.length; i += 2) {
    pairs.push(kifu[i + 1] ? `${kifu[i]} ${kifu[i + 1]}` : kifu[i]!);
  }
  return pairs;
}

const PAGE_SIZE = 10;

export function HistoryPanel({
  onOpenReview,
}: {
  onOpenReview: (game: ReviewGame) => void;
}) {
  const queryClient = useQueryClient();
  const open = true;
  const [importOpen, setImportOpen] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [sourceFilter, setSourceFilter] = useState<SourceFilter>("all");
  const [modeFilter, setModeFilter] = useState<ModeFilter>("all");
  const [search, setSearch] = useState("");
  const [visibleCount, setVisibleCount] = useState(PAGE_SIZE);
  const [copiedId, setCopiedId] = useState<number | null>(null);
  // One-sentence commentaries generated in this session (id -> text), shown
  // immediately and saved to the DB so they are not recomputed. Stored
  // commentaries arrive with the history query itself.
  const [generated, setGenerated] = useState<
    Record<number, { text: string; source: "light" | "analysis" }>
  >({});
  const [generatingId, setGeneratingId] = useState<number | null>(null);
  const attemptedRef = useRef(new Set<number>());

  // Keep the board and controls in view while playing: start folded.

  const history = useQuery({
    queryKey: ["history"],
    queryFn: () => api.getHistory({ limit: 500 }),
  });
  const clearHistory = useMutation({
    mutationFn: () => api.clearHistory({}),
    onSuccess: () => {
      setGenerated({});
      attemptedRef.current.clear();
      void queryClient.invalidateQueries({ queryKey: ["history"] });
    },
    onError: () => {},
  });

  const views = useMemo(
    () =>
      (history.data?.games ?? [])
        .map(toView)
        .sort((a, b) => b.dateMs - a.dateMs || b.game.id - a.game.id),
    [history.data],
  );

  const counts = useMemo(
    () => ({
      all: views.length,
      quest: views.filter((v) => v.isQuest).length,
      ai: views.filter((v) => v.game.source === "ai").length,
      import: views.filter((v) => v.game.source === "import" && !v.isQuest).length,
      pvp: views.filter((v) => v.game.source === "pvp").length,
    }),
    [views],
  );

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return views.filter((v) => {
      if (sourceFilter === "quest" && !v.isQuest) return false;
      if (sourceFilter === "ai" && v.game.source !== "ai") return false;
      if (sourceFilter === "import" && !(v.game.source === "import" && !v.isQuest)) return false;
      if (sourceFilter === "pvp" && v.game.source !== "pvp") return false;
      if (modeFilter !== "all" && v.mode !== modeFilter) return false;
      if (
        q &&
        !(v.game.opponentName ?? "").toLowerCase().includes(q) &&
        !(v.game.memo ?? "").toLowerCase().includes(q)
      )
        return false;
      return true;
    });
  }, [views, sourceFilter, modeFilter, search]);

  const questSummary = useMemo(() => {
    const quest = views.filter((v) => v.isQuest);
    const byMode = (["5min", "1min", "xot"] as const)
      .map((mode) => {
        const games = quest.filter((v) => v.mode === mode);
        return {
          mode,
          total: games.length,
          wins: games.filter((v) => v.outcome === "win").length,
          losses: games.filter((v) => v.outcome === "lose").length,
          draws: games.filter((v) => v.outcome === "draw").length,
        };
      })
      .filter((s) => s.total > 0);
    return { total: quest.length, byMode };
  }, [views]);

  // Generate missing commentaries for the rows actually on screen, one at a
  // time in idle gaps, and cache each in the DB. Rows beyond the visible
  // page wait until they are shown, so opening the list never triggers a
  // bulk analysis of the whole history. A game with a saved review analysis
  // gets its commentary from that analysis (a JSON read + aggregation, no
  // search); otherwise a light estimate is generated. Stored commentaries
  // are regenerated only when the generator version moved on, or when a
  // light estimate can now be upgraded from a saved analysis.
  useEffect(() => {
    if (!open) return;
    const pending = filtered
      .slice(0, visibleCount)
      .filter((view) => {
        const g = view.game;
        if (attemptedRef.current.has(g.id)) return false;
        const hasSavedAnalysis = g.savedAnalysisVersion === ANALYSIS_VERSION;
        if (!g.commentary) return true;
        // Never replace an analysis-based commentary with a light estimate
        // just because the generator version moved on; it is regenerated
        // from the new analysis once that exists (see below).
        if ((g.commentaryVersion ?? 0) < COMMENTARY_VERSION) {
          return g.commentarySource !== "analysis" || hasSavedAnalysis;
        }
        return g.commentarySource === "light" && hasSavedAnalysis;
      });
    if (pending.length === 0) return;
    let cancelled = false;
    // Rows this run actually generated; cleanup releases the rest from
    // attemptedRef synchronously so the next effect run re-queues them
    // (an in-flight set would strand them: the new effect runs before the
    // old loop's finally).
    const generatedIds = new Set<number>();
    void (async () => {
      for (const view of pending) {
        if (cancelled) return;
        const g = view.game;
        attemptedRef.current.add(g.id);
        setGeneratingId(g.id);
        // Yield so the list paints (with 講評を作成中…) before any work.
        await new Promise((r) => setTimeout(r, 0));
        if (cancelled) return;
        const kifu = g.kifu.split(" ").filter(Boolean);
        const ctx = commentaryContext(view);
        let text: string | null = null;
        let source: "light" | "analysis" = "light";
        let analysisFetchFailed = false;
        if (g.savedAnalysisVersion === ANALYSIS_VERSION) {
          try {
            const cached = await api.getAnalysis({
              kifu: g.kifu,
              playerColor: g.playerColor,
              version: ANALYSIS_VERSION,
            });
            if (cancelled) return;
            if (cached.data) {
              const parsed = JSON.parse(cached.data) as MoveAnalysis[];
              if (Array.isArray(parsed) && parsed.length > 0) {
                text = buildAnalysisCommentary(parsed, kifu, ctx);
                source = "analysis";
              }
            }
          } catch {
            // Show the light estimate locally, but do not save it over a
            // stored analysis commentary on a transient fetch failure.
            analysisFetchFailed = true;
          }
        }
        if (text == null) {
          try {
            text = buildLightCommentary(kifu, ctx);
            source = "light";
          } catch {
            continue;
          }
        }
        generatedIds.add(g.id);
        if (cancelled) return;
        setGenerated((prev) => ({ ...prev, [g.id]: { text: text!, source } }));
        if (analysisFetchFailed) continue;
        try {
          const saved = await api.saveCommentary({
            gameId: g.id,
            text,
            source,
            version: COMMENTARY_VERSION,
          });
          // The server may keep an analysis-based commentary instead.
          if (!cancelled && saved.text && saved.text !== text) {
            setGenerated((prev) => ({
              ...prev,
              [g.id]: { text: saved.text!, source: saved.source ?? source },
            }));
          }
        } catch {
          // Shown from local state for this session; the stored copy is
          // retried on the next visit (attemptedRef resets on remount).
        }
      }
      if (!cancelled) setGeneratingId(null);
    })();
    return () => {
      cancelled = true;
      for (const view of pending) {
        if (!generatedIds.has(view.game.id)) {
          attemptedRef.current.delete(view.game.id);
        }
      }
      setGeneratingId(null);
    };
  }, [open, filtered, visibleCount]);

  function commentaryOf(view: GameView): string | null {
    return generated[view.game.id]?.text ?? view.game.commentary;
  }

  function resetList() {
    setVisibleCount(PAGE_SIZE);
  }

  async function copyKifu(view: GameView) {
    try {
      await navigator.clipboard.writeText(view.game.kifu);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = view.game.kifu;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    setCopiedId(view.game.id);
    setTimeout(() => setCopiedId(null), 2000);
  }

  function openReview(view: GameView) {
    const g = view.game;
    const badge = OUTCOME_BADGE[view.outcome].text;
    onOpenReview({
      kifu: g.kifu.split(" ").filter(Boolean),
      playerColor: (g.playerColor === "black" ? BLACK : WHITE) as Color,
      finished: g.finished,
      level: g.source === "ai" ? g.level : undefined,
      gameId: g.id,
      pvp: g.source === "pvp",
      commentary: commentaryOf(view) ?? undefined,
      commentarySource:
        generated[g.id]?.source ?? g.commentarySource ?? undefined,
      commentaryContext: commentaryContext(view),
      resultLabel: view.isQuest
        ? `オセロクエスト${view.mode ? MODE_LABEL[view.mode] : ""} ${view.dateLabel} vs ${g.opponentName ?? "相手"} ${badge}${view.endLabel ? `（${view.endLabel}）` : ""} 黒${g.blackCount}-白${g.whiteCount}`
        : g.source === "pvp"
          ? `人対人 黒: ${view.pvpNames?.black ?? "黒"} / 白: ${view.pvpNames?.white ?? "白"} ${badge}${view.endLabel ? `（${view.endLabel}）` : ""} 黒${g.blackCount}-白${g.whiteCount}`
          : g.source === "import"
            ? `インポート${g.opponentName ? ` vs ${g.opponentName}` : ""} 黒${g.blackCount}-白${g.whiteCount}${g.finished ? "" : "（途中棋譜）"}`
          : `${g.result === "win" ? "あなたの勝ち" : g.result === "lose" ? "AIの勝ち" : "引き分け"} 黒${g.blackCount}-白${g.whiteCount}${g.resigned ? "（投了）" : ""}`,
    });
  }

  const sourceChips: Array<{ key: SourceFilter; label: string }> = [
    { key: "all", label: `すべて（${counts.all}）` },
    { key: "quest", label: `オセロクエスト（${counts.quest}）` },
    { key: "ai", label: `AI対戦（${counts.ai}）` },
    { key: "import", label: `インポート（${counts.import}）` },
    { key: "pvp", label: `人対人（${counts.pvp}）` },
  ];
  const modeChips: Array<{ key: ModeFilter; label: string }> = [
    { key: "all", label: "全モード" },
    { key: "5min", label: "5分" },
    { key: "1min", label: "1分" },
    { key: "xot", label: "XOT" },
  ];

  return (
    <section
      className="min-w-0 rounded-2xl bg-[var(--surface)] p-3 shadow-sm sm:p-4"
      aria-label="成績と過去の対戦一覧"
    >
      <div className="flex items-center justify-between gap-2">
        <h2 className="flex min-h-11 shrink-0 items-center gap-1.5 whitespace-nowrap text-sm font-bold">
          過去の対戦一覧
          {history.data && (
            <span className="whitespace-nowrap text-xs font-medium tabular-nums text-[var(--dim)]">
              全{history.data.totalGames}局
            </span>
          )}
        </h2>
        {open && (
          <button
            type="button"
            aria-expanded={importOpen}
            onClick={() => setImportOpen((o) => !o)}
            className="ml-auto min-h-11 shrink-0 whitespace-nowrap rounded-lg bg-[var(--bg)] px-2.5 text-xs font-bold text-[var(--accent)]"
          >
            棋譜インポート
          </button>
        )}
        {open && (history.data?.games.length ?? 0) > 0 && (
          <button
            type="button"
            onClick={() => {
              if (confirmClear) {
                clearHistory.mutate();
                setConfirmClear(false);
              } else {
                setConfirmClear(true);
              }
            }}
            className={`min-h-11 shrink-0 whitespace-nowrap rounded-lg px-2 text-xs font-medium ${
              confirmClear ? "bg-red-600 text-white" : "text-[var(--dim)]"
            }`}
          >
            {confirmClear ? "本当に削除？" : "履歴を削除"}
          </button>
        )}
      </div>

      {open && importOpen && (
        <KifuImportPanel
          onOpenReview={(game) =>
            onOpenReview({
              kifu: game.kifu,
              playerColor: game.playerColor,
              finished: game.finished,
              gameId: game.gameId,
              commentaryContext: {
                playerColor: game.playerColor,
                outcome: game.finished
                  ? (game.playerColor === BLACK ? game.black : game.white) >
                    (game.playerColor === BLACK ? game.white : game.black)
                    ? "win"
                    : (game.playerColor === BLACK ? game.black : game.white) <
                        (game.playerColor === BLACK ? game.white : game.black)
                      ? "lose"
                      : "draw"
                  : "unfinished",
                blackCount: game.black,
                whiteCount: game.white,
                finished: game.finished,
              },
              resultLabel: `インポート${game.opponentName ? ` vs ${game.opponentName}` : ""} 黒${game.black}-白${game.white}${game.finished ? "" : "（途中棋譜）"}`,
            })
          }
        />
      )}

      {open &&
        (history.isPending ? (
          <p className="mt-2 text-sm text-[var(--dim)]">読み込み中…</p>
        ) : history.isError ? (
          <p className="mt-2 text-sm text-red-600">履歴の読み込みに失敗しました</p>
        ) : (
          <>
            {/* Summary: quest record by mode + AI record by level */}
            {questSummary.total > 0 && (
              <p className="mt-1 text-sm tabular-nums text-[var(--dim)]">
                オセロクエスト{" "}
                <span className="font-bold text-[var(--text)]">{questSummary.total}局</span>
                {questSummary.byMode.map((s) => (
                  <span key={s.mode}>
                    <span className="mx-1.5" aria-hidden="true">・</span>
                    {MODE_LABEL[s.mode]} {s.wins}勝{s.losses}敗{s.draws}分
                  </span>
                ))}
              </p>
            )}
            <div className="mt-2 grid grid-cols-5 gap-1.5 text-center" aria-label="AI対戦の難易度別成績">
              {history.data.stats.map((s) => (
                <div key={s.level} className="rounded-xl bg-[var(--bg)] px-1 py-2">
                  <div className="text-[11px] font-bold leading-tight">{s.level === 5 ? "同じレベル" : `AI Lv${s.level}`}</div>
                  <div className="mt-0.5 text-[13px] tabular-nums">
                    {s.wins}勝{s.losses}敗{s.draws}分
                  </div>
                </div>
              ))}
            </div>

            {/* Filters */}
            <div className="mt-3 flex flex-wrap gap-1.5" role="group" aria-label="対局の種類で絞り込み">
              {sourceChips.map((chip) => (
                <button
                  key={chip.key}
                  type="button"
                  aria-pressed={sourceFilter === chip.key}
                  onClick={() => {
                    setSourceFilter(chip.key);
                    resetList();
                  }}
                  className={`min-h-11 rounded-full px-3 text-xs font-bold ${
                    sourceFilter === chip.key
                      ? "bg-[var(--accent)] text-[var(--on-accent)]"
                      : "bg-[var(--bg)] text-[var(--dim)]"
                  }`}
                >
                  {chip.label}
                </button>
              ))}
            </div>
            {(sourceFilter === "all" || sourceFilter === "quest") && questSummary.total > 0 && (
              <div className="mt-1.5 flex flex-wrap items-center gap-1.5" role="group" aria-label="クエストのモードで絞り込み">
                <span className="text-xs text-[var(--dim)]">モード</span>
                {modeChips.map((chip) => (
                  <button
                    key={chip.key}
                    type="button"
                    aria-pressed={modeFilter === chip.key}
                    onClick={() => {
                      setModeFilter(chip.key);
                      resetList();
                    }}
                    className={`min-h-11 rounded-full px-3 text-xs font-bold ${
                      modeFilter === chip.key
                        ? "bg-[var(--accent)] text-[var(--on-accent)]"
                        : "bg-[var(--bg)] text-[var(--dim)]"
                    }`}
                  >
                    {chip.label}
                  </button>
                ))}
              </div>
            )}
            <div className="mt-1.5">
              <label htmlFor="history-search" className="sr-only">
                対戦相手名で検索
              </label>
              <input
                id="history-search"
                type="search"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  resetList();
                }}
                placeholder="対戦相手名で検索"
                className="min-h-12 w-full rounded-xl border border-[var(--border)] bg-[var(--bg)] px-3 text-base"
              />
            </div>

            {views.length === 0 ? (
              <p className="mt-3 text-sm text-[var(--dim)]">
                まだ対局履歴がありません。終局した対局がここに残ります。
              </p>
            ) : filtered.length === 0 ? (
              <p className="mt-3 text-sm text-[var(--dim)]">
                条件に合う対局がありません。フィルタや検索語を変えてください。
              </p>
            ) : (
              <>
                <p className="mt-2 text-xs tabular-nums text-[var(--dim)]" aria-live="polite">
                  {filtered.length}局中 {Math.min(visibleCount, filtered.length)}局を表示（新しい順）
                </p>
                <ul className="mt-1 divide-y divide-[var(--border)]">
                  {filtered.slice(0, visibleCount).map((view) => {
                    const g = view.game;
                    const badge =
                      g.source === "pvp" && view.outcome !== "unfinished"
                        ? {
                            text:
                              view.outcome === "win"
                                ? "黒勝ち"
                                : view.outcome === "lose"
                                  ? "白勝ち"
                                  : "引き分け",
                            className: OUTCOME_BADGE[view.outcome].className,
                          }
                        : OUTCOME_BADGE[view.outcome];
                    const commentary = commentaryOf(view);
                    const commentaryIsEstimate =
                      (generated[g.id]?.source ?? g.commentarySource) !== "analysis";
                    return (
                      <li key={g.id} className="py-1">
                        <button
                          type="button"
                          onClick={() => openReview(view)}
                          aria-label={`${view.dateLabel} ${g.source === "pvp" ? `人対人 黒${view.pvpNames?.black ?? ""} 白${view.pvpNames?.white ?? ""}` : (g.opponentName ?? (g.source === "ai" ? levelDisplayName(g.level) : "対局"))} ${badge.text}${commentary ? ` 講評: ${commentary}` : ""} 感想戦を開く`}
                          className="block w-full rounded-xl px-2 py-2.5 text-left active:bg-[var(--bg)]"
                        >
                          <span className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm">
                            <span className={`rounded-md px-1.5 py-0.5 text-xs font-bold ${badge.className}`}>
                              {badge.text}
                              {view.endLabel ? `（${view.endLabel}）` : ""}
                            </span>
                            {view.isQuest ? (
                              <span className="rounded-md bg-violet-100 px-1.5 py-0.5 text-xs font-bold text-violet-800 dark:bg-violet-900/50 dark:text-violet-300">
                                クエスト{view.mode ? ` ${MODE_LABEL[view.mode]}` : ""}
                              </span>
                            ) : g.source === "pvp" ? (
                              <>
                                <span className="rounded-md bg-amber-100 px-1.5 py-0.5 text-xs font-bold text-amber-900 dark:bg-amber-900/50 dark:text-amber-300">
                                  人対人
                                </span>
                                <span className="font-medium">
                                  黒: {view.pvpNames?.black ?? "黒"} / 白: {view.pvpNames?.white ?? "白"}
                                </span>
                              </>
                            ) : g.source === "import" ? (
                              <span className="rounded-md bg-sky-100 px-1.5 py-0.5 text-xs font-bold text-sky-800 dark:bg-sky-900/50 dark:text-sky-300">
                                インポート
                              </span>
                            ) : (
                              <span className="font-medium">{g.level === 5 ? "あなたと同じレベル" : `AI Lv${g.level}`}</span>
                            )}
                            {g.opponentName && g.source !== "pvp" && (
                              <span className="font-medium">
                                vs {g.opponentName}
                                {view.opponentRating != null && (
                                  <span className="ml-1 text-xs tabular-nums text-[var(--dim)]">
                                    R{view.opponentRating}
                                  </span>
                                )}
                              </span>
                            )}
                            <span className="ml-auto text-xs tabular-nums text-[var(--dim)]">
                              {view.dateLabel}
                            </span>
                          </span>
                          <span className="mt-0.5 flex flex-wrap items-center gap-x-2 text-xs tabular-nums text-[var(--dim)]">
                            <span
                              className={`${g.playerColor === "black" ? "stone-black" : "stone-white"} inline-block h-3 w-3 rounded-full align-[-1px]`}
                              aria-hidden="true"
                            />
                            <span>{g.playerColor === "black" ? "先手（黒）" : "後手（白）"}</span>
                            <span>
                              黒{g.blackCount} − 白{g.whiteCount}
                            </span>
                            {view.playerRatingLabel && <span>{view.playerRatingLabel}</span>}
                            <span className="ml-auto font-bold text-[var(--accent)]">感想戦 ›</span>
                          </span>
                          <span className="mt-1 block text-[13px] leading-snug">
                            <span className="mr-1.5 rounded bg-[var(--bg)] px-1 py-0.5 text-[11px] font-bold text-[var(--accent)]">
                              一文講評{commentaryIsEstimate ? "（推定）" : ""}
                            </span>
                            {commentary ?? (
                              <span className="text-[var(--dim)]">
                                {generatingId === g.id
                                  ? "講評を作成中…"
                                  : "講評はまもなく表示されます"}
                              </span>
                            )}
                          </span>
                        </button>
                        {g.memo && g.source !== "pvp" && (
                          <p className="px-1 text-[11px] leading-snug text-[var(--dim)]">{g.memo}</p>
                        )}
                        <details className="px-1">
                          <summary className="flex min-h-11 cursor-pointer items-center text-xs text-[var(--accent)]">
                            棋譜を見る
                          </summary>
                          {g.kifu ? (
                            <ol className="mt-1 grid grid-cols-3 gap-x-3 gap-y-1 font-mono text-xs tabular-nums text-[var(--dim)] sm:grid-cols-4 lg:grid-cols-3">
                              {pairKifu(g.kifu.split(" ").filter(Boolean)).map((pair, i) => (
                                <li key={i} className="whitespace-nowrap">
                                  <span className="mr-1">{i + 1}.</span>
                                  {pair}
                                </li>
                              ))}
                            </ol>
                          ) : (
                            <p className="mt-1 text-xs text-[var(--dim)]">（着手なし）</p>
                          )}
                          <button
                            type="button"
                            onClick={() => void copyKifu(view)}
                            className="mt-1 min-h-11 rounded-lg bg-[var(--bg)] px-3 text-xs font-medium"
                          >
                            {copiedId === g.id ? "コピーしました" : "この棋譜をコピー"}
                          </button>
                        </details>
                      </li>
                    );
                  })}
                </ul>
                {filtered.length > visibleCount && (
                  <button
                    type="button"
                    onClick={() => setVisibleCount((c) => c + PAGE_SIZE * 2)}
                    className="mt-1 min-h-11 w-full rounded-lg text-sm font-medium text-[var(--accent)] active:bg-[var(--bg)]"
                  >
                    もっと見る（残り{filtered.length - visibleCount}局）
                  </button>
                )}
                {visibleCount > PAGE_SIZE && filtered.length > PAGE_SIZE && (
                  <button
                    type="button"
                    onClick={() => setVisibleCount(PAGE_SIZE)}
                    className="min-h-11 w-full rounded-lg text-sm font-medium text-[var(--dim)] active:bg-[var(--bg)]"
                  >
                    直近{PAGE_SIZE}件だけ表示
                  </button>
                )}
              </>
            )}
          </>
        ))}
    </section>
  );
}
