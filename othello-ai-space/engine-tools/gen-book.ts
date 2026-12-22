// Generate the AI opening book: deep fixed-depth analysis of joseki-line
// positions plus one-ply deviations (and, in round 2, replies to the book's
// own best moves). Entries are canonicalised under board symmetries.
// Usage:
//   bun engine-tools/gen-book.ts collect            -> data/book-positions.json
//   bun engine-tools/gen-book.ts analyze <shard> <shards> <depth>
//   bun engine-tools/gen-book.ts emit <info>        -> client/src/book-data.ts
import {
  BLACK, applyMove, countStones, initialBoard, legalMoves, opponent,
  analyzePosition, type Color,
} from "../client/src/othello";
import { JOSEKI_LINES, parseSquare } from "../client/src/joseki";
import { canonicalPosition, mapSquare } from "../client/src/book";

interface BookPos {
  board: number[];
  color: number;
  hash: number;
  transform: number;
}

const MAX_DISCS = 22;

function collect(): Map<number, BookPos> {
  const map = new Map<number, BookPos>();
  const add = (board: Int8Array, color: Color) => {
    if (countStones(board).empty < 64 - MAX_DISCS) return;
    if (legalMoves(board, color).length === 0) return;
    const { hash, transform } = canonicalPosition(board, color);
    if (!map.has(hash)) {
      map.set(hash, { board: [...board], color, hash, transform });
    }
  };
  for (const line of JOSEKI_LINES) {
    let board = initialBoard();
    let color: Color = BLACK;
    add(board, color);
    const lineMoves: number[] = [];
    for (let i = 0; i + 1 < line.kifu.length; i += 2) {
      lineMoves.push(parseSquare(line.kifu.slice(i, i + 2)));
    }
    for (const sq of lineMoves) {
      if (legalMoves(board, color).length === 0) color = opponent(color);
      // One-ply deviations from the book line.
      for (const mv of legalMoves(board, color)) {
        const next = applyMove(board, mv, color).board;
        add(next, opponent(color));
      }
      board = applyMove(board, sq, color).board;
      color = opponent(color);
      add(board, color);
      if (countStones(board).empty < 64 - MAX_DISCS) break;
    }
  }
  return map;
}

const cmd = process.argv[2] ?? "collect";
if (cmd === "collect") {
  const map = collect();
  const positions = [...map.values()];
  await Bun.write("engine-tools/data/book-positions.json", JSON.stringify(positions));
  console.log(`collected ${positions.length} canonical positions (discs<=${MAX_DISCS})`);
} else if (cmd === "collect2") {
  // Round 2: positions reached after the book's best move + any opponent
  // reply, so coverage continues past the first deviation.
  const positions: BookPos[] = await Bun.file("engine-tools/data/book-positions.json").json();
  const entries = new Map<number, Array<[number, number]>>();
  for (let shard = 0; ; shard++) {
    const file = Bun.file(`engine-tools/data/book-entries-${shard}.json`);
    if (!(await file.exists())) break;
    for (const e of await file.json() as Array<{ hash: number; moves: Array<[number, number]> }>) {
      entries.set(e.hash, e.moves);
    }
  }
  const known = new Set(positions.map((p) => p.hash));
  const map = new Map<number, BookPos>();
  const add = (board: Int8Array, color: Color) => {
    if (countStones(board).empty < 64 - MAX_DISCS) return;
    if (legalMoves(board, color).length === 0) return;
    const { hash, transform } = canonicalPosition(board, color);
    if (!known.has(hash) && !map.has(hash)) {
      map.set(hash, { board: [...board], color, hash, transform });
    }
  };
  const { unmapSquare } = await import("../client/src/book");
  for (const pos of positions) {
    const moves = entries.get(pos.hash);
    if (!moves?.length) continue;
    const board = Int8Array.from(pos.board);
    const color = pos.color as Color;
    const best = unmapSquare(moves[0]![0], pos.transform);
    if (!legalMoves(board, color).includes(best)) continue;
    const after = applyMove(board, best, color).board;
    const opp = opponent(color);
    if (legalMoves(after, opp).length === 0) {
      add(after, color);
      continue;
    }
    for (const reply of legalMoves(after, opp)) {
      add(applyMove(after, reply, opp).board, color);
    }
  }
  const out = [...map.values()];
  await Bun.write("engine-tools/data/book-positions2.json", JSON.stringify(out));
  console.log(`collected ${out.length} round-2 positions`);
} else if (cmd === "analyze") {
  const shard = Number(process.argv[3] ?? 0);
  const shards = Number(process.argv[4] ?? 1);
  const depth = Number(process.argv[5] ?? 12);
  const posFile = process.argv[6] ?? "engine-tools/data/book-positions.json";
  const entryPrefix = process.argv[7] ?? "book-entries";
  const positions: BookPos[] = await Bun.file(posFile).json();
  const mine = positions.filter((_, i) => i % shards === shard);
  const out: Array<{ hash: number; moves: Array<[number, number]> }> = [];
  const t0 = performance.now();
  // `depth` argument is a per-position time budget in ms (iterative
  // deepening, full candidate scores); fixed-depth full-window analysis is
  // far too slow at these disc counts.
  mine.forEach((pos, i) => {
    const board = Int8Array.from(pos.board);
    const res = analyzePosition(board, pos.color as Color, {
      budgetMs: depth, maxDepth: 16, exactEmpties: 0, pvExtend: false,
    });
    const moves = res.candidates.slice(0, 3).map((c) => [
      mapSquare(c.move, pos.transform),
      Math.max(-127, Math.min(127, Math.round(c.score / 25))),
    ] as [number, number]);
    out.push({ hash: pos.hash, moves });
    if ((i + 1) % 50 === 0) {
      console.error(`shard ${shard}: ${i + 1}/${mine.length} ${((performance.now() - t0) / 1000).toFixed(0)}s`);
    }
  });
  await Bun.write(`engine-tools/data/${entryPrefix}-${shard}.json`, JSON.stringify(out));
  console.log(`shard ${shard}: wrote ${out.length} entries in ${((performance.now() - t0) / 1000).toFixed(0)}s`);
} else if (cmd === "emit") {
  const info = process.argv[3] ?? "";
  const byHash = new Map<number, { hash: number; moves: Array<[number, number]> }>();
  for (const prefix of ["book-entries", "book-entries2"]) {
    for (let shard = 0; ; shard++) {
      const file = Bun.file(`engine-tools/data/${prefix}-${shard}.json`);
      if (!(await file.exists())) break;
      for (const e of await file.json() as Array<{ hash: number; moves: Array<[number, number]> }>) {
        if (!byHash.has(e.hash)) byHash.set(e.hash, e);
      }
    }
  }
  const entries = [...byHash.values()].sort((a, b) => a.hash - b.hash);
  const bytes: number[] = [];
  for (const e of entries) {
    bytes.push(e.hash & 0xff, (e.hash >> 8) & 0xff, (e.hash >> 16) & 0xff, (e.hash >> 24) & 0xff);
    for (let i = 0; i < 3; i++) {
      const m = e.moves[i];
      if (m) bytes.push(m[0], m[1] & 0xff);
      else bytes.push(0xff, 0);
    }
  }
  const b64 = Buffer.from(bytes).toString("base64");
  console.log(`entries=${entries.length} rawBytes=${bytes.length} base64=${b64.length} chars`);
  const out = `// AI opening-book data. GENERATED by engine-tools/gen-book.ts — do not edit.
// Entry layout (10 bytes): hash u32 LE, 3 x (move u8, score i8 quarter-discs).

export const BOOK_B64 = [
${b64.match(/.{1,100}/g)!.map((chunk) => `  "${chunk}",`).join("\n")}
].join("");
export const BOOK_ENTRIES = ${entries.length};
export const BOOK_INFO = ${JSON.stringify(info)};
`;
  await Bun.write("client/src/book-data.ts", out);
  console.log("wrote client/src/book-data.ts");
}
