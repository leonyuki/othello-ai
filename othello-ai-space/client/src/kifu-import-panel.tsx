// Kifu import panel: paste a game record in any common format, choose the
// user's color, optionally name the opponent / add a memo, validate every
// move's legality, and save it into the history (marked as an import).
// Imported games open in the review and feed the training weakness profile
// exactly like AI games once analyzed.

import { useMemo, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { api } from "./api";
import { actionFields } from "@hatch/space-sdk/fields" with { type: "macro" };
import type { Actions } from "../../server/src/actions";

const FIELDS = actionFields<typeof Actions>();
import { parseKifuText, type ParsedKifu } from "./kifu-import";
import { BLACK, WHITE, type Color } from "./othello";

export interface ImportedGameInfo {
  gameId?: number;
  kifu: string[];
  playerColor: Color;
  finished: boolean;
  black: number;
  white: number;
  opponentName?: string;
}

export function KifuImportPanel({
  onOpenReview,
}: {
  onOpenReview: (game: ImportedGameInfo) => void;
}) {
  const queryClient = useQueryClient();
  const [text, setText] = useState("");
  const [playerColor, setPlayerColor] = useState<Color>(BLACK);
  const [opponentName, setOpponentName] = useState("");
  const [memo, setMemo] = useState("");
  const [notice, setNotice] = useState<{ kind: "ok" | "dup" | "err"; text: string } | null>(null);
  const [imported, setImported] = useState<ImportedGameInfo | null>(null);

  const result = useMemo(() => (text.trim() ? parseKifuText(text) : null), [text]);

  const importGame = useMutation({
    mutationFn: (args: Parameters<typeof api.importGame>[0]) => api.importGame(args),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["history"] }),
    onError: () => setNotice({ kind: "err", text: "取り込みに失敗しました。もう一度お試しください" }),
  });

  async function doImport(parsed: ParsedKifu) {
    setNotice(null);
    setImported(null);
    try {
      const res = await importGame.mutateAsync({
        kifu: parsed.entries.join(" "),
        playerColor: playerColor === BLACK ? "black" : "white",
        blackCount: parsed.black,
        whiteCount: parsed.white,
        finished: parsed.finished,
        opponentName: opponentName.trim() || undefined,
        memo: memo.trim() || undefined,
      });
      if (res.duplicate) {
        setNotice({
          kind: "dup",
          text: "同じ棋譜（同じ手番）がすでに履歴にあります。重複のため取り込みませんでした。",
        });
        return;
      }
      const info: ImportedGameInfo = {
        gameId: res.id ?? undefined,
        kifu: parsed.entries,
        playerColor,
        finished: parsed.finished,
        black: parsed.black,
        white: parsed.white,
        opponentName: opponentName.trim() || undefined,
      };
      setImported(info);
      setNotice({
        kind: "ok",
        text: `取り込みました（${parsed.moveCount}手・黒${parsed.black}−白${parsed.white}${parsed.finished ? "・終局" : "・途中棋譜"}）。履歴に「インポート」として保存され、感想戦と訓練モードの弱点集計の対象になります。`,
      });
      setText("");
    } catch {
      // onError already set the notice.
    }
  }

  const preview = result?.ok ? result.parsed : null;
  const partial = result && !result.ok ? result.partial : undefined;

  return (
    <div className="mt-2 rounded-xl bg-[var(--bg)] p-3" aria-label="棋譜インポート">
      <label htmlFor="kifu-import-text" className="text-sm font-bold">
        棋譜を貼り付け
      </label>
      <p className="mt-0.5 text-xs leading-relaxed text-[var(--dim)]">
        空白区切り（f5 d6 e6）、空白なし（f5d6e6）、大文字、改行、手数番号付き（1. f5 2. d6）、
        パス表記（pass / -- / パス）に対応しています。途中棋譜も取り込めます。
      </p>
      <textarea
        id="kifu-import-text"
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          setNotice(null);
          setImported(null);
        }}
        rows={4}
        placeholder="例: f5d6c3d3c4f4... / 1. f5 2. d6 3. c3 ..."
        className="mt-2 w-full rounded-xl border border-[var(--border)] bg-[var(--surface)] px-3 py-2 font-mono text-base"
      />

      <div className="mt-2 grid grid-cols-2 gap-2" role="group" aria-label="自分の色">
        {(
          [
            [BLACK, "自分は黒（先手）"],
            [WHITE, "自分は白（後手）"],
          ] as Array<[Color, string]>
        ).map(([color, label]) => (
          <button
            key={color}
            type="button"
            aria-pressed={playerColor === color}
            onClick={() => setPlayerColor(color)}
            className={`min-h-11 rounded-xl border-2 px-3 text-sm ${
              playerColor === color
                ? "border-[var(--accent)] bg-[#e7f1ea] font-bold dark:bg-[#1e3328]"
                : "border-[var(--border)] bg-[var(--surface)]"
            }`}
          >
            <span
              className={`${color === BLACK ? "stone-black" : "stone-white"} mr-2 inline-block h-4 w-4 rounded-full align-[-2px]`}
              aria-hidden="true"
            />
            {label}
          </button>
        ))}
      </div>

      <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2">
        <div>
          <label htmlFor="kifu-import-opponent" className="text-xs font-bold text-[var(--dim)]">
            対局相手名（任意）
          </label>
          <input
            id="kifu-import-opponent"
            type="text"
            value={opponentName}
            {...FIELDS.importGame.opponentName}
            onChange={(e) => setOpponentName(e.target.value)}
            placeholder="例: オセロクエスト ○○さん"
            className="mt-1 min-h-11 w-full rounded-xl border border-[var(--border)] bg-[var(--surface)] px-3 text-base"
          />
        </div>
        <div>
          <label htmlFor="kifu-import-memo" className="text-xs font-bold text-[var(--dim)]">
            メモ（任意）
          </label>
          <input
            id="kifu-import-memo"
            type="text"
            value={memo}
            {...FIELDS.importGame.memo}
            onChange={(e) => setMemo(e.target.value)}
            placeholder="例: 2026-12-22 ランク戦"
            className="mt-1 min-h-11 w-full rounded-xl border border-[var(--border)] bg-[var(--surface)] px-3 text-base"
          />
        </div>
      </div>

      {preview && (
        <p className="mt-2 text-sm" aria-live="polite">
          <span className="font-bold text-emerald-700 dark:text-emerald-400">合法な棋譜です</span>
          <span className="ml-2 tabular-nums text-[var(--dim)]">
            {preview.moveCount}手・黒{preview.black}−白{preview.white}
            {preview.finished
              ? "・終局"
              : `・途中棋譜（次は${preview.nextTurn === BLACK ? "黒" : "白"}番）`}
          </span>
          <span className="mt-1 block break-all font-mono text-xs text-[var(--dim)]">
            {preview.entries.join(" ")}
          </span>
        </p>
      )}

      {result && !result.ok && (
        <div className="mt-2 rounded-xl bg-red-50 p-3 text-sm dark:bg-red-900/30" role="alert">
          <p className="font-bold text-red-700 dark:text-red-300">{result.error}</p>
          {partial && (
            <p className="mt-1 text-[var(--dim)]">
              違法手の直前までは合法です（{partial.moveCount}手・黒{partial.black}−白{partial.white}）。
              途中まで取り込むこともできます。
            </p>
          )}
        </div>
      )}

      {notice && (
        <p
          className={`mt-2 text-sm ${
            notice.kind === "ok"
              ? "text-emerald-700 dark:text-emerald-400"
              : notice.kind === "dup"
                ? "text-amber-700 dark:text-amber-400"
                : "text-red-600"
          }`}
          role="status"
        >
          {notice.text}
        </p>
      )}

      <div className="mt-3 flex flex-wrap gap-2">
        <button
          type="button"
          disabled={!preview || importGame.isPending}
          onClick={() => preview && void doImport(preview)}
          className="min-h-11 flex-1 rounded-xl bg-[var(--accent)] px-4 text-sm font-bold text-[var(--on-accent)] disabled:opacity-40"
        >
          {importGame.isPending ? "取り込み中…" : "履歴に取り込む"}
        </button>
        {partial && (
          <button
            type="button"
            disabled={importGame.isPending}
            onClick={() => void doImport(partial)}
            className="min-h-11 flex-1 rounded-xl border-2 border-[var(--accent)] px-4 text-sm font-bold text-[var(--accent)] disabled:opacity-40"
          >
            途中まで取り込む（{partial.moveCount}手）
          </button>
        )}
        {imported && (
          <button
            type="button"
            onClick={() => onOpenReview(imported)}
            className="min-h-11 flex-1 rounded-xl bg-[var(--surface)] px-4 text-sm font-bold shadow-sm"
          >
            感想戦を開く
          </button>
        )}
      </div>
    </div>
  );
}
