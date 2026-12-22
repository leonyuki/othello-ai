import { BLACK, WHITE, squareName, type Color } from "./othello";

export function Board({
  board,
  legal,
  showLegalDots,
  lastMove,
  flipped,
  hintSq,
  moveCount,
  playerColor,
  interactive,
  onCell,
  markers,
  scores,
  selectedSq,
}: {
  board: number[];
  legal: number[];
  /** Dots only; legal moves stay clickable when dots are hidden. */
  showLegalDots: boolean;
  lastMove: number | null;
  flipped: number[];
  hintSq: number | null;
  moveCount: number;
  playerColor: Color;
  interactive: boolean;
  onCell: (sq: number) => void;
  /** Small badges on squares (candidate rank, 定 for a book move, 最善). */
  markers?: Record<number, { label: string; kind: "candidate" | "joseki" | "best" }>;
  /**
   * Per-square gain/loss pills for every legal move (review board).
   * `loss` is discs lost vs the best move (>= 0) and drives the colour:
   * best = solid green, larger loss = redder. `label` is the text shown.
   */
  scores?: Record<
    number,
    { label: string; loss: number; isBest?: boolean; isPlayed?: boolean; selected?: boolean }
  >;
  /** Selected square ring (visible even when score pills are hidden). */
  selectedSq?: number | null;
}) {
  const legalSet = new Set(legal);
  const flippedSet = new Set(flipped);
  const files = "abcdefgh".split("");
  /*
   * Slim, uniform frame: the same coordinate band on all four sides (labels
   * top/left, blank right/bottom), small corner radius. The playfield itself
   * is aspect-square with an 8x8 grid of 1fr rows/columns, so every cell is
   * a true square; stones are width-based with aspect-ratio 1 and centred
   * by flex, so nothing can stretch them into ellipses.
   */
  const band = "clamp(15px, 4cqw, 20px)";
  const lineGap = "1px";
  const labelFont = "clamp(10px, 2.7cqw, 12px)";
  return (
    <div
      className="othello-frame grid w-full select-none"
      style={{
        padding: 5,
        borderRadius: 12,
        gridTemplateColumns: `${band} minmax(0, 1fr) ${band}`,
        gridTemplateRows: `${band} auto ${band}`,
      }}
    >
      <div aria-hidden="true" />
      {/* File coordinates, lowercase to match the kifu. */}
      <div className="grid grid-cols-8" style={{ gap: lineGap }} aria-hidden="true">
        {files.map((f) => (
          <span
            key={f}
            className="othello-label flex items-center justify-center leading-none"
            style={{ fontSize: labelFont }}
          >
            {f}
          </span>
        ))}
      </div>
      <div aria-hidden="true" />
      {/* Rank coordinates. */}
      <div className="grid grid-rows-8" style={{ gap: lineGap }} aria-hidden="true">
        {Array.from({ length: 8 }, (_, row) => (
          <span
            key={row}
            className="othello-label flex items-center justify-center leading-none"
            style={{ fontSize: labelFont }}
          >
            {row + 1}
          </span>
        ))}
      </div>
      <div
        className="othello-playfield relative aspect-square w-full overflow-hidden"
        style={{ borderRadius: 4 }}
      >
        <div
          className="absolute inset-0 grid grid-cols-8 grid-rows-8"
          style={{ gap: lineGap }}
        >
          {Array.from({ length: 64 }, (_, sq) => {
            const v = board[sq]!;
            const isLegal = legalSet.has(sq);
            const isLast = sq === lastMove;
            const isHint = sq === hintSq;
            const isFlipped = flippedSet.has(sq);
            const score = v === 0 ? scores?.[sq] : undefined;
            return (
              <button
                key={sq}
                type="button"
                data-cell={squareName(sq)}
                aria-label={`${squareName(sq)}${v === BLACK ? " 黒石" : v === WHITE ? " 白石" : isLegal ? " 着手可能" : ""}${score ? ` 損得 ${score.label}${score.isBest ? " 最善手" : ""}${score.isPlayed ? " 実戦手" : ""}` : ""}`}
                disabled={!interactive || !isLegal}
                onClick={() => onCell(sq)}
                className="othello-cell relative flex h-full w-full touch-manipulation items-center justify-center disabled:cursor-default enabled:active:brightness-125"
                style={{ minHeight: 0, minWidth: 0 }}
              >
                {markers?.[sq] && (
                  <span
                    aria-hidden="true"
                    className="absolute left-[3%] top-[3%] z-20 flex aspect-square w-[34%] items-center justify-center rounded-full text-[10px] font-bold leading-none text-white shadow"
                    style={{
                      background:
                        markers[sq]!.kind === "joseki"
                          ? "#2e7d4f"
                          : markers[sq]!.kind === "best"
                            ? "#b45309"
                            : "#2e6f8e",
                    }}
                  >
                    {markers[sq]!.label}
                  </span>
                )}
                {sq === selectedSq && !score && (
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-[4%] z-10 rounded-full"
                    style={{ boxShadow: "0 0 0 2px #fff, 0 0 0 4px #2563eb" }}
                  />
                )}
                {score?.isPlayed && (
                  <span
                    aria-hidden="true"
                    className="absolute right-[3%] top-[3%] z-20 flex aspect-square w-[34%] items-center justify-center rounded-full bg-[#3a2c1c] text-[10px] font-bold leading-none text-amber-100 shadow ring-1 ring-amber-200/70"
                  >
                    実
                  </span>
                )}
                {score ? (
                  /* Gain/loss pill on every legal square (review). */
                  <span
                    aria-hidden="true"
                    data-score={squareName(sq)}
                    className="z-10 flex items-center justify-center rounded-full font-bold leading-none tabular-nums"
                    style={{
                      minWidth: "82%",
                      padding: "0.32em 0.1em",
                      fontSize: "clamp(9px, 2.8cqw, 13px)",
                      color: score.isBest || score.loss >= 3 ? "#fff" : "#17301f",
                      background: score.isBest
                        ? "#15803d"
                        : score.loss < 0.5
                          ? "rgba(187, 247, 208, 0.92)"
                          : score.loss < 1.5
                            ? "rgba(153, 246, 228, 0.92)"
                            : score.loss < 3
                              ? "rgba(253, 230, 138, 0.95)"
                              : score.loss < 6
                                ? "rgba(249, 115, 22, 0.92)"
                                : "rgba(220, 38, 38, 0.94)",
                      boxShadow: score.selected
                        ? "0 0 0 2px #fff, 0 0 0 4px #2563eb"
                        : score.isPlayed
                          ? "0 0 0 2px rgba(255,255,255,0.9), 0 0 0 4px #b45309"
                          : "0 1px 2px rgba(0,0,0,0.35)",
                    }}
                  >
                    {score.label}
                  </span>
                ) : v !== 0 ? (
                  <span
                    key={`${sq}-${v}-${isFlipped || isLast ? moveCount : 0}`}
                    data-stone={squareName(sq)}
                    className={`relative block aspect-square w-[80%] shrink-0 rounded-full ${
                      v === BLACK ? "stone-black" : "stone-white"
                    } ${isFlipped ? "stone-flipped" : isLast ? "stone-in" : ""}`}
                  >
                    {/* Last move: a small muted-brass dot at the stone's centre. */}
                    {isLast && (
                      <span
                        className="absolute left-1/2 top-1/2 aspect-square w-[20%] -translate-x-1/2 -translate-y-1/2 rounded-full"
                        style={{
                          background: v === BLACK ? "#e6c37a" : "#a8742c",
                          boxShadow: "0 0 0 1px rgba(0, 0, 0, 0.15)",
                        }}
                      />
                    )}
                  </span>
                ) : isHint ? (
                  /* Hint: a thin diamond outline — distinct in shape, not just colour. */
                  <span
                    className="block aspect-square w-[44%] shrink-0 rotate-45 rounded-[18%]"
                    style={{
                      border: "2px solid rgba(150, 205, 230, 0.95)",
                      background: "rgba(110, 180, 215, 0.14)",
                    }}
                  />
                ) : isLegal && showLegalDots ? (
                  /* Legal move: one translucent dot in the player's stone colour. */
                  <span
                    className="block aspect-square w-[26%] shrink-0 rounded-full"
                    style={{
                      background:
                        playerColor === BLACK ? "rgba(6, 14, 9, 0.5)" : "rgba(255, 255, 255, 0.6)",
                      boxShadow: "inset 0 1px 2px rgba(0, 0, 0, 0.18)",
                    }}
                  />
                ) : null}
              </button>
            );
          })}
        </div>
        {/* Bevel: inner border + inset shadow so the field sits in the frame. */}
        <div
          className="othello-playfield-overlay pointer-events-none absolute inset-0 z-10"
          style={{ borderRadius: 4 }}
          aria-hidden="true"
        />
      </div>
      <div aria-hidden="true" />
      <div aria-hidden="true" />
      <div aria-hidden="true" />
      <div aria-hidden="true" />
    </div>
  );
}

/** Signed disc value, e.g. +6.0 / -4.0 (one decimal, or integer when exact). */
export function formatDiscs(v: number, exact = false): string {
  const s = exact ? String(Math.round(v)) : v.toFixed(1);
  return v > 0 ? `+${s}` : s;
}

/**
 * Advantage bar from the user's perspective: right/green = user ahead,
 * left/red = AI ahead. Scale is compressed so endgame swings stay readable.
 */
export function EvalBar({
  evalUserDiscs,
  exact,
  label,
}: {
  evalUserDiscs: number;
  exact: boolean;
  label?: string;
}) {
  const clamped = Math.max(-32, Math.min(32, evalUserDiscs));
  const frac = (Math.sign(clamped) * Math.log1p(Math.abs(clamped))) / Math.log1p(32); // -1..1
  const pct = 50 + frac * 50;
  const ahead = evalUserDiscs > 0.25;
  const behind = evalUserDiscs < -0.25;
  return (
    <div>
      <div className="flex items-baseline justify-between gap-2 text-xs">
        <span className="font-bold">
          形勢（あなた視点）{" "}
          <span className={ahead ? "text-emerald-700 dark:text-emerald-400" : behind ? "text-red-700 dark:text-red-400" : ""}>
            {formatDiscs(evalUserDiscs, exact)}石
          </span>
          <span className="ml-1 font-normal text-[var(--dim)]">
            {ahead ? "あなた有利" : behind ? "AI有利" : "互角"}
          </span>
        </span>
        <span className="shrink-0 rounded-full bg-[var(--bg)] px-2 py-0.5 font-medium text-[var(--dim)]">
          {exact ? "完全読み" : "推定"}
        </span>
      </div>
      <div
        className="relative mt-1 h-2.5 overflow-hidden rounded-full bg-red-200/70 dark:bg-red-900/50"
        role="img"
        aria-label={label ?? `形勢 あなた視点 ${formatDiscs(evalUserDiscs, exact)}石 ${exact ? "完全読み" : "推定"}`}
      >
        <div
          className="absolute inset-y-0 left-0 bg-emerald-500/80 transition-[width] duration-300"
          style={{ width: `${pct}%` }}
        />
        <div className="absolute inset-y-0 left-1/2 w-px bg-[var(--surface)]" aria-hidden="true" />
      </div>
      <div className="mt-0.5 flex justify-between text-[10px] text-[var(--dim)]" aria-hidden="true">
        <span>AI有利</span>
        <span>互角</span>
        <span>あなた有利</span>
      </div>
    </div>
  );
}

export interface EvalPoint {
  ply: number;
  evalUserDiscs: number;
}

/**
 * Advantage-over-time graph (user perspective, compressed scale).
 * Tap/click jumps to the nearest ply when onSelectPly is given.
 */
export function EvalGraph({
  points,
  currentPly,
  deviationPly,
  onSelectPly,
  height = 84,
}: {
  points: EvalPoint[];
  currentPly?: number;
  deviationPly?: number | null;
  onSelectPly?: (ply: number) => void;
  height?: number;
}) {
  const W = 340;
  const H = 96;
  const padX = 8;
  const padY = 8;
  const maxPly = Math.max(10, ...points.map((p) => p.ply));
  const x = (ply: number) => padX + (ply / maxPly) * (W - padX * 2);
  const y = (v: number) => {
    const clamped = Math.max(-40, Math.min(40, v));
    const frac = (Math.sign(clamped) * Math.log1p(Math.abs(clamped))) / Math.log1p(40);
    return H / 2 - frac * (H / 2 - padY);
  };
  const sorted = [...points].sort((a, b) => a.ply - b.ply);
  const line = sorted.map((p) => `${x(p.ply).toFixed(1)},${y(p.evalUserDiscs).toFixed(1)}`).join(" ");
  const current = currentPly != null ? sorted.find((p) => p.ply === currentPly) : undefined;
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      style={{ height, width: "100%" }}
      role="img"
      aria-label="形勢の推移グラフ（あなた視点、上ほどあなた有利）"
      className={onSelectPly ? "cursor-pointer touch-manipulation" : undefined}
      onClick={
        onSelectPly
          ? (e) => {
              const rect = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
              const ratio = (e.clientX - rect.left) / rect.width;
              const ply = Math.round(((ratio * W - padX) / (W - padX * 2)) * maxPly);
              onSelectPly(Math.max(0, Math.min(maxPly, ply)));
            }
          : undefined
      }
    >
      <rect x={0} y={0} width={W} height={H / 2} fill="rgba(16,185,129,0.07)" />
      <rect x={0} y={H / 2} width={W} height={H / 2} fill="rgba(239,68,68,0.07)" />
      <line x1={padX} x2={W - padX} y1={H / 2} y2={H / 2} stroke="currentColor" strokeOpacity={0.35} strokeDasharray="3 3" />
      {deviationPly != null && (
        <g>
          <line x1={x(deviationPly)} x2={x(deviationPly)} y1={padY} y2={H - padY} stroke="#b45309" strokeWidth={1.5} strokeDasharray="2 2" />
          <text x={Math.min(W - 34, x(deviationPly) + 3)} y={padY + 9} fontSize={9} fill="#b45309" fontWeight={700}>
            定石外れ
          </text>
        </g>
      )}
      {sorted.length > 1 && <polyline points={line} fill="none" stroke="#2e6f8e" strokeWidth={2} strokeLinejoin="round" />}
      {sorted.map((p) => (
        <circle key={p.ply} cx={x(p.ply)} cy={y(p.evalUserDiscs)} r={p.ply === currentPly ? 4 : 1.6} fill={p.ply === currentPly ? "#b45309" : "#2e6f8e"} />
      ))}
      {current && (
        <text
          x={Math.max(14, Math.min(W - 14, x(current.ply)))}
          y={current.evalUserDiscs >= 0 ? y(current.evalUserDiscs) + 14 : y(current.evalUserDiscs) - 7}
          fontSize={10}
          fontWeight={700}
          textAnchor="middle"
          fill="currentColor"
        >
          {formatDiscs(current.evalUserDiscs)}
        </text>
      )}
    </svg>
  );
}
