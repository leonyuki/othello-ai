// Kifu (game record) import parsing and legality validation.
//
// Accepted formats (mixed freely):
//   space separated      f5 d6 e6 ...
//   concatenated         f5d6e6...        (オセロクエスト etc.)
//   uppercase            F5D6...
//   newlines / commas    f5, d6\ne6
//   move numbers         1. f5 2. d6 / 1) f5 / 1 f5
//   passes               pass / PASS / -- / パス  (also auto-inserted when
//                        the side to move has no legal move and the record
//                        simply continues with the opponent's move)
// Full-width alphanumerics are normalized. Every move is replayed and
// checked for legality; an illegal move reports its move number and square,
// and the valid prefix is returned so the user can import up to that point.

import { parseSquare } from "./joseki";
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

export interface ParsedKifu {
  /** Normalized entries ("f5", "pass", ...), passes included. */
  entries: string[];
  /** Played moves excluding passes. */
  moveCount: number;
  black: number;
  white: number;
  empty: number;
  /** True when neither side can move. */
  finished: boolean;
  /** Side to move next (when not finished). */
  nextTurn: Color;
}

export type KifuParseResult =
  | { ok: true; parsed: ParsedKifu }
  | {
      ok: false;
      error: string;
      /** 1-based played-move number of the illegal move, when applicable. */
      errorMoveNo?: number;
      errorSquare?: string;
      /** Valid prefix before the error, importable as a partial kifu. */
      partial?: ParsedKifu;
    };

function normalize(text: string): string {
  let out = "";
  for (const ch of text) {
    const code = ch.codePointAt(0)!;
    if (code >= 0xff21 && code <= 0xff3a) out += String.fromCharCode(code - 0xff21 + 65);
    else if (code >= 0xff41 && code <= 0xff5a) out += String.fromCharCode(code - 0xff41 + 97);
    else if (code >= 0xff10 && code <= 0xff19) out += String.fromCharCode(code - 0xff10 + 48);
    else if (ch === "．" || ch === "。") out += ".";
    else if (ch === "）") out += ")";
    else if (ch === "－" || ch === "ー") out += "-";
    else out += ch;
  }
  return out;
}

interface TokenizeResult {
  entries: string[];
  error?: string;
}

function tokenize(rawText: string): TokenizeResult {
  const text = normalize(rawText);
  const entries: string[] = [];
  let i = 0;
  const isSep = (ch: string) => /[\s,、;；|/・:：_]/.test(ch);
  while (i < text.length) {
    const ch = text[i]!;
    if (isSep(ch)) {
      i++;
      continue;
    }
    const rest = text.slice(i);
    // Pass notations.
    if (/^pass/i.test(rest)) {
      entries.push("pass");
      i += 4;
      continue;
    }
    if (rest.startsWith("パス")) {
      entries.push("pass");
      i += 2;
      continue;
    }
    if (rest.startsWith("--")) {
      entries.push("pass");
      i += 2;
      continue;
    }
    if (ch === "-") {
      // Single hyphen as a separator (f5-d6).
      i++;
      continue;
    }
    // Coordinate.
    const coord = /^[a-hA-H][1-8]/.exec(rest);
    if (coord) {
      entries.push(coord[0].toLowerCase());
      i += 2;
      continue;
    }
    // Move numbers: "1." / "12)" / standalone "1" before a move.
    const num = /^\d+/.exec(rest);
    if (num) {
      const after = rest.slice(num[0].length);
      if (/^[.)]/.test(after)) {
        i += num[0].length + 1;
        continue;
      }
      if (after === "" || /^[\s,、;；|/・:：_-]/.test(after)) {
        i += num[0].length;
        continue;
      }
    }
    return {
      entries,
      error: `解釈できない文字「${ch}」があります（${entries.length + 1}手目付近）。棋譜の形式を確認してください`,
    };
  }
  return { entries };
}

function validate(entries: string[]): KifuParseResult {
  let board = initialBoard();
  let turn: Color = BLACK;
  const normalized: string[] = [];
  let moveCount = 0;

  const snapshot = (): ParsedKifu => {
    const counts = countStones(board);
    const finished =
      legalMoves(board, BLACK).length === 0 && legalMoves(board, WHITE).length === 0;
    return {
      entries: [...normalized],
      moveCount,
      black: counts.black,
      white: counts.white,
      empty: counts.empty,
      finished,
      nextTurn: turn,
    };
  };

  for (const entry of entries) {
    const legal = legalMoves(board, turn);
    const oppLegal = legalMoves(board, opponent(turn));
    if (legal.length === 0 && oppLegal.length === 0) {
      return {
        ok: false,
        error: `終局後に余分な手「${entry}」があります`,
        errorMoveNo: moveCount + 1,
        errorSquare: entry,
        partial: normalized.length > 0 ? snapshot() : undefined,
      };
    }
    if (entry === "pass") {
      if (legal.length > 0) {
        return {
          ok: false,
          error: `${moveCount + 1}手目のパスは違法です（${turn === BLACK ? "黒" : "白"}には合法手があります）`,
          errorMoveNo: moveCount + 1,
          errorSquare: "pass",
          partial: normalized.length > 0 ? snapshot() : undefined,
        };
      }
      normalized.push("pass");
      turn = opponent(turn);
      continue;
    }
    const sq = parseSquare(entry);
    if (legal.length === 0) {
      // Record omits the pass: insert it automatically, but only once the
      // following move is confirmed legal (else the partial kifu would end
      // with a dangling pass).
      if (sq < 0 || !legalMoves(board, opponent(turn)).includes(sq)) {
        const occupied = sq >= 0 && board[sq] !== 0;
        return {
          ok: false,
          error: `${moveCount + 1}手目 ${squareName(Math.max(0, sq))} は違法手です（${
            occupied ? "すでに石があります" : "相手の石を返せません"
          }）`,
          errorMoveNo: moveCount + 1,
          errorSquare: entry,
          partial: normalized.length > 0 ? snapshot() : undefined,
        };
      }
      normalized.push("pass");
      turn = opponent(turn);
    }
    if (sq < 0 || !legalMoves(board, turn).includes(sq)) {
      const occupied = sq >= 0 && board[sq] !== 0;
      return {
        ok: false,
        error: `${moveCount + 1}手目 ${squareName(Math.max(0, sq))} は違法手です（${
          occupied ? "すでに石があります" : "相手の石を返せません"
        }）`,
        errorMoveNo: moveCount + 1,
        errorSquare: entry,
        partial: normalized.length > 0 ? snapshot() : undefined,
      };
    }
    board = applyMove(board, sq, turn).board;
    normalized.push(entry);
    moveCount++;
    turn = opponent(turn);
  }

  if (moveCount === 0) {
    return { ok: false, error: "棋譜に着手が見つかりませんでした" };
  }
  return { ok: true, parsed: snapshot() };
}

export function parseKifuText(text: string): KifuParseResult {
  if (!text.trim()) return { ok: false, error: "棋譜を貼り付けてください" };
  const { entries, error } = tokenize(text);
  if (entries.length === 0) {
    return { ok: false, error: error ?? "棋譜に着手が見つかりませんでした" };
  }
  const validated = validate(entries);
  if (!validated.ok) return validated;
  if (error) {
    // Valid moves followed by unparseable text: offer the valid prefix.
    return { ok: false, error, partial: validated.parsed };
  }
  return validated;
}
