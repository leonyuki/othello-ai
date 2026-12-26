// Human-vs-human on the same device (pass & play): Black and White take
// turns tapping moves on one board. No assists — no hint, no thinking
// display, no joseki markers — so neither player can peek at engine help.
// Finished games are saved to the history (source='pvp') and can be opened
// in the review （感想戦） like any other game.

import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { api } from "./api";
import {
  BLACK,
  WHITE,
  applyMove,
  countStones,
  initialBoard,
  legalMoves,
  opponent,
  squareName,
  type Color,
} from "./othello";
import { Board } from "./board";
import type { ReviewGame } from "./review";

interface Snapshot {
  board: number[];
  turn: Color;
  lastMove: number | null;
  kifu: string[];
}

interface PvpResult {
  /** Winning color, or null for a draw. */
  winner: Color | null;
  black: number;
  white: number;
  resignedBy: Color | null;
}

const colorLabel = (c: Color) => (c === BLACK ? "黒" : "白");
/** 「レオン（黒）」, or just 「黒」 when the default name is in use. */
const nameLabel = (name: string, c: Color) =>
  name === colorLabel(c) ? colorLabel(c) : `${name}（${colorLabel(c)}）`;

function newClientId(): string {
  try {
    return crypto.randomUUID();
  } catch {
    return `${Date.now()}-${Math.random().toString(36).slice(2, 12)}`;
  }
}

export function PvpGame({
  initialBlackName,
  initialWhiteName,
  onExit,
  onOpenReview,
  onActiveChange,
}: {
  initialBlackName: string;
  initialWhiteName: string;
  /** Back to the setup screen (対局設定）. */
  onExit: () => void;
  onOpenReview: (game: ReviewGame) => void;
  /** True while an unfinished game with moves on the board would be lost. */
  onActiveChange?: (active: boolean) => void;
}) {
  const queryClient = useQueryClient();
  // Raw names; "" means unnamed and displays as 黒/白 for that color, so a
  // color-swap rematch never inverts the defaults.
  const [names, setNames] = useState({
    black: initialBlackName.trim().slice(0, 20),
    white: initialWhiteName.trim().slice(0, 20),
  });
  const [board, setBoard] = useState<number[]>(() => Array.from(initialBoard()));
  const [turn, setTurn] = useState<Color>(BLACK);
  const [lastMove, setLastMove] = useState<number | null>(null);
  const [flipped, setFlipped] = useState<number[]>([]);
  const [kifu, setKifu] = useState<string[]>([]);
  const [past, setPast] = useState<Snapshot[]>([]);
  const [notice, setNotice] = useState("");
  const [result, setResult] = useState<PvpResult | null>(null);
  const [showLegal, setShowLegal] = useState(true);
  const [confirmResign, setConfirmResign] = useState(false);
  const [confirmRestart, setConfirmRestart] = useState(false);
  const [confirmExit, setConfirmExit] = useState(false);
  const [copied, setCopied] = useState(false);
  const [recordError, setRecordError] = useState(false);
  const [recordedGameId, setRecordedGameId] = useState<number | null>(null);
  const clientIdRef = useRef(newClientId());
  const recordedRef = useRef(false);

  const nameOf = (c: Color) =>
    (c === BLACK ? names.black : names.white) || colorLabel(c);
  const counts = useMemo(() => countStones(Int8Array.from(board)), [board]);
  const legal = useMemo(
    () => (result ? [] : legalMoves(Int8Array.from(board), turn)),
    [board, turn, result],
  );
  const playedMoves = kifu.filter((k) => k !== "pass");

  const recordGame = useMutation({
    mutationFn: (args: Parameters<typeof api.recordPvpGame>[0]) => api.recordPvpGame(args),
    onSuccess: (data, variables) => {
      void queryClient.invalidateQueries({ queryKey: ["history"] });
      // A rematch may already have started; don't leak this game's id/error.
      if (variables.clientId !== clientIdRef.current) return;
      setRecordError(false);
      setRecordedGameId(data.id);
    },
    onError: (_err, variables) => {
      if (variables.clientId !== clientIdRef.current) return;
      recordedRef.current = false;
      setRecordError(true);
    },
  });

  // Save the finished game to history exactly once (server dedupes on
  // clientId, so a retry after a network error cannot double-record).
  function saveResult(r: PvpResult) {
    recordedRef.current = true;
    recordGame.mutate({
      clientId: clientIdRef.current,
      blackName: names.black,
      whiteName: names.white,
      kifu: kifu.join(" "),
      resignedBy: r.resignedBy ? (r.resignedBy === BLACK ? "black" : "white") : null,
    });
  }
  useEffect(() => {
    if (result && !recordedRef.current) saveResult(result);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result]);

  const hasUnsavedGame = !result && playedMoves.length > 0;
  useEffect(() => {
    onActiveChange?.(hasUnsavedGame);
    return () => onActiveChange?.(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hasUnsavedGame]);

  // Two-step confirmations expire after 3 seconds.
  useEffect(() => {
    if (!confirmResign && !confirmRestart && !confirmExit) return;
    const t = setTimeout(() => {
      setConfirmResign(false);
      setConfirmRestart(false);
      setConfirmExit(false);
    }, 3000);
    return () => clearTimeout(t);
  }, [confirmResign, confirmRestart, confirmExit]);

  function resetGame(nextNames: { black: string; white: string }) {
    clientIdRef.current = newClientId();
    recordedRef.current = false;
    setRecordedGameId(null);
    setRecordError(false);
    setNames(nextNames);
    setBoard(Array.from(initialBoard()));
    setTurn(BLACK);
    setLastMove(null);
    setFlipped([]);
    setKifu([]);
    setPast([]);
    setNotice("");
    setResult(null);
    setConfirmResign(false);
    setConfirmRestart(false);
    setConfirmExit(false);
  }

  function onCellClick(sq: number) {
    if (result || !legal.includes(sq)) return;
    const mover = turn;
    const { board: nextBoard, flipped: flips } = applyMove(Int8Array.from(board), sq, mover);
    const nextKifu = [...kifu, squareName(sq)];
    setPast((p) => [...p, { board, turn, lastMove, kifu }]);
    setBoard(Array.from(nextBoard));
    setLastMove(sq);
    setFlipped(flips);
    setConfirmResign(false);
    setConfirmRestart(false);
    setConfirmExit(false);

    const opp = opponent(mover);
    const oppMoves = legalMoves(nextBoard, opp);
    const moverMoves = legalMoves(nextBoard, mover);
    const c = countStones(nextBoard);
    if (oppMoves.length === 0 && moverMoves.length === 0) {
      setKifu(nextKifu);
      setTurn(opp);
      setNotice("");
      setResult({
        winner: c.black > c.white ? BLACK : c.white > c.black ? WHITE : null,
        black: c.black,
        white: c.white,
        resignedBy: null,
      });
      return;
    }
    if (oppMoves.length === 0) {
      // Opponent passes; the same player moves again.
      setKifu([...nextKifu, "pass"]);
      setTurn(mover);
      setNotice(
        `${nameLabel(nameOf(opp), opp)}は打てる場所がないためパスです。${nameLabel(nameOf(mover), mover)}の番です`,
      );
      return;
    }
    setKifu(nextKifu);
    setTurn(opp);
    setNotice("");
  }

  /** 待った: take back exactly one move (by mutual agreement). */
  function undo() {
    if (result || past.length === 0) return;
    const snap = past[past.length - 1]!;
    setBoard(snap.board);
    setTurn(snap.turn);
    setLastMove(snap.lastMove);
    setFlipped([]);
    setKifu(snap.kifu);
    setPast(past.slice(0, -1));
    setNotice(`1手戻しました。${nameLabel(nameOf(snap.turn), snap.turn)}の番です`);
    setConfirmResign(false);
    setConfirmRestart(false);
    setConfirmExit(false);
  }

  function resign() {
    if (result) return;
    if (!confirmResign) {
      setConfirmResign(true);
      setConfirmRestart(false);
      setConfirmExit(false);
      return;
    }
    setConfirmResign(false);
    setNotice("");
    setResult({
      winner: opponent(turn),
      black: counts.black,
      white: counts.white,
      resignedBy: turn,
    });
  }

  function restart(swap: boolean) {
    if (!result && playedMoves.length >= 1 && !confirmRestart) {
      setConfirmRestart(true);
      setConfirmResign(false);
      setConfirmExit(false);
      return;
    }
    resetGame(swap ? { black: names.white, white: names.black } : names);
  }

  function exit() {
    if (!result && playedMoves.length >= 1 && !confirmExit) {
      setConfirmExit(true);
      setConfirmResign(false);
      setConfirmRestart(false);
      return;
    }
    onExit();
  }

  async function copyKifu() {
    const text = kifu.join(" ");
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
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  }

  const resultText = result
    ? result.resignedBy
      ? `${nameLabel(nameOf(result.resignedBy), result.resignedBy)}の投了 — ${nameLabel(nameOf(result.winner!), result.winner!)}の勝ち`
      : result.winner
        ? `${nameLabel(nameOf(result.winner), result.winner)}の勝ち！ 黒${result.black} − 白${result.white}（${Math.abs(result.black - result.white)}石差）`
        : `引き分け 黒${result.black} − 白${result.white}`
    : null;

  return (
    <div>
      {/* Score + status, pinned like the AI game screen. */}
      <div className="sticky top-0 z-20 -mx-3 bg-[var(--bg)]/95 px-3 pb-0.5 pt-2 backdrop-blur sm:-mx-4 sm:px-4">
        <div
          className="flex items-center justify-between gap-1 rounded-full bg-[var(--surface)] px-1 py-1 shadow-sm"
          aria-label={`人対人 石数 黒${counts.black} 白${counts.white}`}
        >
          <div className="flex min-w-0 items-center gap-1">
            <ScoreSide color="black" count={counts.black} label={nameOf(BLACK)} active={!result && turn === BLACK} />
            <span className="shrink-0 text-sm text-[var(--dim)]" aria-hidden="true">−</span>
            <ScoreSide color="white" count={counts.white} label={nameOf(WHITE)} active={!result && turn === WHITE} flip />
          </div>
          <span className="shrink-0 whitespace-nowrap rounded-full bg-[var(--bg)] px-2 py-1 text-[11px] font-semibold text-[var(--dim)]">
            人対人
          </span>
        </div>
        <div className="flex min-h-8 items-center justify-center py-0.5 text-center" role="status" aria-live="polite">
          {result ? (
            <p className="text-base font-bold">{resultText}</p>
          ) : (
            <p className="text-sm font-medium">
              {notice || `${nameLabel(nameOf(turn), turn)}の番です`}
              {playedMoves.length > 0 && (
                <span className="font-normal text-[var(--dim)]"> ・ {playedMoves.length}手目まで</span>
              )}
            </p>
          )}
        </div>
      </div>
      {recordError && result && (
        <p className="pb-1 text-center text-xs text-red-600">
          対局履歴の保存に失敗しました{" "}
          <button
            type="button"
            disabled={recordGame.isPending}
            className="min-h-11 font-bold underline disabled:opacity-40"
            onClick={() => {
              setRecordError(false);
              saveResult(result);
            }}
          >
            再保存する
          </button>
        </p>
      )}

      <div className="flex flex-col gap-2.5 lg:grid lg:grid-cols-[minmax(0,560px)_minmax(320px,1fr)] lg:items-start lg:gap-x-5 lg:gap-y-3">
        <div
          className="mx-auto w-full max-w-[560px] lg:sticky lg:top-[92px] lg:mx-0 lg:self-start"
          style={{ containerType: "inline-size" }}
        >
          <Board
            board={board}
            legal={legal}
            showLegalDots={showLegal}
            lastMove={lastMove}
            flipped={flipped}
            hintSq={null}
            moveCount={kifu.length}
            playerColor={turn}
            interactive={!result}
            onCell={onCellClick}
          />
        </div>

        <div className="min-w-0">
          {!result ? (
            <>
              <div className="grid grid-cols-3 gap-2">
                <ControlButton label="待った" ariaLabel="待った（1手戻し）" onClick={undo} disabled={past.length === 0} />
                <ControlButton
                  label={confirmResign ? `本当に投了？` : `投了（${nameOf(turn)}）`}
                  onClick={resign}
                  danger={confirmResign}
                  quiet
                />
                <ControlButton
                  label={confirmRestart ? "本当に再対局？" : "再対局"}
                  onClick={() => restart(false)}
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
                <span className="text-xs text-[var(--dim)]">ヒント・思考表示は使えません</span>
                <button
                  type="button"
                  onClick={exit}
                  aria-label="設定に戻る"
                  className={`min-h-11 rounded-lg px-2 text-sm active:bg-[var(--surface)] ${
                    confirmExit ? "bg-red-600 font-bold text-white" : "text-[var(--dim)]"
                  }`}
                >
                  {confirmExit ? "本当に設定へ？" : "設定へ"}
                </button>
              </div>
            </>
          ) : (
            <>
              <button
                type="button"
                disabled={recordGame.isPending}
                onClick={() =>
                  onOpenReview({
                    kifu: [...kifu],
                    playerColor: BLACK,
                    gameId: recordedGameId ?? undefined,
                    pvp: true,
                    commentaryContext: {
                      playerColor: BLACK,
                      outcome:
                        result.winner === BLACK ? "win" : result.winner === WHITE ? "lose" : "draw",
                      endLabel: result.resignedBy
                        ? `${colorLabel(result.resignedBy)}投了`
                        : null,
                      blackCount: result.black,
                      whiteCount: result.white,
                      finished: !result.resignedBy,
                    },
                    resultLabel: `人対人 黒: ${nameOf(BLACK)} / 白: ${nameOf(WHITE)} ${resultText}`,
                  })
                }
                className="min-h-[52px] w-full rounded-xl bg-[var(--accent)] text-base font-bold text-[var(--on-accent)] active:opacity-80 disabled:opacity-50"
              >
                {recordGame.isPending ? "履歴に保存中…" : "感想戦を開く"}
              </button>
              <div className="mt-2 grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => restart(false)}
                  className="min-h-[52px] rounded-xl bg-[var(--surface)] text-base font-bold shadow-sm active:opacity-80"
                >
                  再対局
                </button>
                <button
                  type="button"
                  onClick={() => restart(true)}
                  className="min-h-[52px] rounded-xl bg-[var(--surface)] text-base font-bold shadow-sm active:opacity-80"
                >
                  先後入替で再対局
                </button>
              </div>
              <button
                type="button"
                onClick={exit}
                className="mt-2 min-h-[52px] w-full rounded-xl bg-[var(--surface)] text-base font-bold shadow-sm active:opacity-80"
              >
                設定へ
              </button>
            </>
          )}

          {/* Kifu */}
          <section className="mt-1.5 rounded-2xl bg-[var(--surface)] p-3 shadow-sm sm:p-4" aria-label="棋譜">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-bold">棋譜（{playedMoves.length}手）</h2>
              <button
                type="button"
                disabled={kifu.length === 0}
                onClick={() => void copyKifu()}
                className="min-h-11 rounded-lg bg-[var(--bg)] px-3 text-sm font-medium disabled:opacity-40"
              >
                {copied ? "コピーしました" : "棋譜をコピー"}
              </button>
            </div>
            {kifu.length === 0 ? (
              <p className="mt-2 text-sm text-[var(--dim)]">
                {nameLabel(nameOf(BLACK), BLACK)}から打ち始めます。端末を交代で使ってください。
              </p>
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
        </div>
      </div>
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
  flip?: boolean;
}) {
  const stone = (
    <span
      className={`${color === "black" ? "stone-black" : "stone-white"} h-[18px] w-[18px] shrink-0 rounded-full`}
      aria-hidden="true"
    />
  );
  const name = (
    <span className={`max-w-[24vw] truncate whitespace-nowrap text-sm sm:max-w-24 ${active ? "font-bold" : "font-medium text-[var(--dim)]"}`}>
      {label}
    </span>
  );
  const num = <span className="text-lg font-bold tabular-nums leading-none">{count}</span>;
  return (
    <div
      aria-current={active ? "true" : undefined}
      className={`flex min-w-0 items-center gap-1.5 rounded-full px-2.5 py-1.5 transition-colors ${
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

function ControlButton({
  label,
  ariaLabel,
  onClick,
  disabled,
  danger,
  quiet,
}: {
  label: string;
  ariaLabel?: string;
  onClick: () => void;
  disabled?: boolean;
  danger?: boolean;
  quiet?: boolean;
}) {
  return (
    <button
      type="button"
      aria-label={ariaLabel ?? label}
      onClick={onClick}
      disabled={disabled}
      className={`h-[52px] truncate rounded-xl px-1 text-[15px] disabled:opacity-40 ${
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
