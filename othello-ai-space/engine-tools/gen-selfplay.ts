// Self-play training data for train-wthor.cpp (AlphaZero-style improvement
// loop): the current engine plays itself from random openings, and every
// position met is labelled with a deeper search of the same engine (exact at
// <= EXACT empties). Retrain on the result, then adopt the new weights only if
// sprt.ts says they win.
// Usage: bun engine-tools/gen-selfplay.ts <out.bin> <seconds> <shard> [playDepth=4] [labelDepth=8]
import { openSync, writeSync, closeSync } from "node:fs";
import {
  applyMove, chooseFixedDepth, clearTranspositionTable, countStones,
  initialBoard, legalMoves, opponent, scoreToDiscs, BLACK, type Color,
} from "../client/src/othello";
import { mulberry32, randomOpening } from "./common";

const out = process.argv[2]!;
const seconds = Number(process.argv[3] ?? 60);
const shard = Number(process.argv[4] ?? 0);
const playDepth = Number(process.argv[5] ?? 4);
const labelDepth = Number(process.argv[6] ?? 8);
const EXACT = 14;
const rng = mulberry32(0x51f + shard * 1_000_003);
const fd = openSync(out, "w");
const record = new DataView(new ArrayBuffer(24)); // Rec in train-wthor.cpp
let positions = 0, games = 0;
const until = performance.now() + seconds * 1000;

function write(board: Int8Array, color: Color, target: number, meta: number): void {
  let pLo = 0, pHi = 0, oLo = 0, oHi = 0;
  for (let sq = 0; sq < 64; sq++) {
    if (board[sq] === 0) continue;
    const bit = 1 << (sq & 31);
    if (board[sq] === color) { if (sq < 32) pLo |= bit; else pHi |= bit; }
    else if (sq < 32) oLo |= bit; else oHi |= bit;
  }
  record.setUint32(0, pLo >>> 0, true); record.setUint32(4, pHi >>> 0, true);
  record.setUint32(8, oLo >>> 0, true); record.setUint32(12, oHi >>> 0, true);
  record.setFloat32(16, Math.max(-64, Math.min(64, target)), true);
  record.setUint32(20, meta >>> 0, true);
  writeSync(fd, new Uint8Array(record.buffer));
  positions++;
}

while (performance.now() < until) {
  // Whole games are held out, never single positions.
  const id = (shard << 18) | games;
  const meta = (games % 20 === 0 ? 0x80000000 : 0) | id;
  games++;
  let board = initialBoard();
  let color: Color = BLACK;
  for (const move of randomOpening(4 + Math.floor(rng() * 13), rng)) {
    if (legalMoves(board, color).length === 0) color = opponent(color);
    board = applyMove(board, move, color).board;
    color = opponent(color);
  }
  // Some games keep making odd moves, so punishing them is learned too.
  const noise = rng() < 0.5 ? 0.02 : 0.12;
  clearTranspositionTable();
  while (performance.now() < until) {
    let moves = legalMoves(board, color);
    if (moves.length === 0) {
      color = opponent(color);
      moves = legalMoves(board, color);
      if (moves.length === 0) break;
    }
    const empties = countStones(board).empty;
    if (empties < 4) break;
    const label = chooseFixedDepth(board, color, labelDepth, EXACT);
    write(board, color, scoreToDiscs(label.score, label.exact), meta);
    const move = rng() < noise
      ? moves[Math.floor(rng() * moves.length)]!
      : playDepth >= labelDepth || label.exact
        ? label.move
        : chooseFixedDepth(board, color, playDepth).move;
    board = applyMove(board, move, color).board;
    color = opponent(color);
  }
}
closeSync(fd);
console.log(`shard ${shard}: ${games} games, ${positions} positions`);
