import { defineAction, z, type ActionsModule } from "@hatch/space-sdk";
import { and, desc, eq, sql } from "drizzle-orm";
import * as schema from "./schema";

const gameShape = z.object({
  id: z.number(),
  level: z.number(),
  source: z.enum(["ai", "import", "quest", "pvp"]),
  opponentName: z.string().nullable(),
  memo: z.string().nullable(),
  finished: z.boolean(),
  externalId: z.string().nullable(),
  mode: z.enum(["5min", "1min", "xot"]).nullable(),
  playedAt: z.string().nullable(),
  opponentRating: z.number().nullable(),
  playerRating: z.number().nullable(),
  endReason: z.string().nullable(),
  playerColor: z.enum(["black", "white"]),
  result: z.enum(["win", "lose", "draw"]),
  blackCount: z.number(),
  whiteCount: z.number(),
  kifu: z.string(),
  resigned: z.boolean(),
  createdAt: z.string(),
  commentary: z.string().nullable(),
  commentarySource: z.enum(["light", "analysis"]).nullable(),
  commentaryVersion: z.number().nullable(),
  /** Version of the saved review analysis for this kifu, if one exists. */
  savedAnalysisVersion: z.number().nullable(),
});

const levelStatsShape = z.object({
  level: z.number(),
  wins: z.number(),
  losses: z.number(),
  draws: z.number(),
});

/**
 * Minimal Othello replay used to validate a human-vs-human kifu before it
 * enters the history: every move must be legal for the side to move, a
 * "pass" entry is accepted only when that side truly has no legal move,
 * and a game recorded without resignation must be terminal. Returns the
 * final stone counts, or null when the kifu is not a legal game record.
 */
function replayKifuCounts(kifu: string): { black: number; white: number; terminal: boolean } | null {
  const board = new Int8Array(64); // 0 empty, 1 black, 2 white
  board[27] = 2; board[28] = 1; board[35] = 1; board[36] = 2;
  const dirs = [-9, -8, -7, -1, 1, 7, 8, 9];
  const flipsFor = (sq: number, color: number): number[] => {
    if (board[sq] !== 0) return [];
    const opp = color === 1 ? 2 : 1;
    const flips: number[] = [];
    for (const d of dirs) {
      const line: number[] = [];
      let cur = sq + d;
      while (cur >= 0 && cur < 64) {
        // Stop at the board edge: a step must change row by at most 1.
        if (Math.abs((cur % 8) - ((cur - d) % 8)) > 1) break;
        if (board[cur] === opp) line.push(cur);
        else if (board[cur] === color) {
          if (line.length > 0) flips.push(...line);
          break;
        } else break;
        cur += d;
      }
    }
    return flips;
  };
  const hasLegal = (color: number) => {
    for (let sq = 0; sq < 64; sq++) if (flipsFor(sq, color).length > 0) return true;
    return false;
  };
  const entries = kifu.split(" ").filter(Boolean);
  let turn = 1; // black moves first
  for (const entry of entries) {
    if (entry === "pass") {
      // A pass is legal only when the mover is stuck but the opponent is not.
      if (hasLegal(turn) || !hasLegal(turn === 1 ? 2 : 1)) return null;
      turn = turn === 1 ? 2 : 1;
      continue;
    }
    const file = "abcdefgh".indexOf(entry[0] ?? "");
    const rank = Number(entry[1]);
    if (entry.length !== 2 || file < 0 || !(rank >= 1 && rank <= 8)) return null;
    const sq = (rank - 1) * 8 + file;
    const flips = flipsFor(sq, turn);
    if (flips.length === 0) return null;
    board[sq] = turn;
    for (const f of flips) board[f] = turn;
    turn = turn === 1 ? 2 : 1;
  }
  let black = 0;
  let white = 0;
  for (const v of board) {
    if (v === 1) black++;
    else if (v === 2) white++;
  }
  return { black, white, terminal: !hasLegal(1) && !hasLegal(2) };
}

/**
 * True for a saved analysis whose kifu exists in the history only as a
 * human-vs-human game. Those rows are stored as player_color='black'
 * regardless of who the user was, so they must not count toward the user's
 * own tendencies. If the same kifu also exists as an AI / imported / quest
 * game, the analysis still counts.
 */
const isPvpOnlyAnalysis = sql`(
  exists (
    select 1 from ${schema.games}
    where ${schema.games.kifu} = ${schema.reviewAnalyses.kifu}
      and ${schema.games.playerColor} = ${schema.reviewAnalyses.playerColor}
      and ${schema.games.source} = 'pvp'
  ) and not exists (
    select 1 from ${schema.games}
    where ${schema.games.kifu} = ${schema.reviewAnalyses.kifu}
      and ${schema.games.playerColor} = ${schema.reviewAnalyses.playerColor}
      and ${schema.games.source} != 'pvp'
  )
)`;

export const Actions = {
  recordGame: defineAction({
    description: "Records one finished Othello game (result, stone counts, kifu) into the history.",
    request: z.object({
      level: z.number().int().min(1).max(5),
      playerColor: z.enum(["black", "white"]),
      result: z.enum(["win", "lose", "draw"]),
      blackCount: z.number().int().min(0).max(64),
      whiteCount: z.number().int().min(0).max(64),
      kifu: z.string().max(400),
      resigned: z.boolean(),
    }),
    response: z.object({ id: z.number() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const [inserted] = await db
        .insert(schema.games)
        .values({
          level: args.level,
          playerColor: args.playerColor,
          result: args.result,
          blackCount: args.blackCount,
          whiteCount: args.whiteCount,
          kifu: args.kifu,
          resigned: args.resigned ? 1 : 0,
        })
        .returning();
      if (!inserted) throw new Error("recordGame: insert returned no rows");
      ctx.invalidateQueries();
      return { id: inserted.id };
    },
  }),

  getHistory: defineAction({
    description: "Returns past games (AI, imported, Othello Quest) newest first by played date, plus per-level totals.",
    request: z.object({ limit: z.number().int().positive().max(500).default(200) }),
    response: z.object({
      games: z.array(gameShape),
      stats: z.array(levelStatsShape),
      totalGames: z.number(),
      importGames: z.number(),
      questGames: z.number(),
      pvpGames: z.number(),
    }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const all = await db.select().from(schema.games);
      const commentaryRows = await db.select().from(schema.gameCommentaries);
      const commentaryByGame = new Map(commentaryRows.map((c) => [c.gameId, c]));
      // Which games already have a saved review analysis (so the list can
      // build their commentary from it instead of the light estimate).
      const analysisRows = await db
        .select({
          kifu: schema.reviewAnalyses.kifu,
          playerColor: schema.reviewAnalyses.playerColor,
          version: schema.reviewAnalyses.version,
        })
        .from(schema.reviewAnalyses);
      const analysisVersionByKey = new Map<string, number>();
      for (const r of analysisRows) {
        const key = `${r.kifu}|${r.playerColor}`;
        analysisVersionByKey.set(
          key,
          Math.max(analysisVersionByKey.get(key) ?? 0, r.version),
        );
      }
      // Newest first by when the game was played (quest) or recorded.
      all.sort(
        (a, b) =>
          (b.playedAt?.getTime() ?? b.createdAt.getTime()) -
            (a.playedAt?.getTime() ?? a.createdAt.getTime()) || b.id - a.id,
      );
      const stats = [1, 2, 3, 4, 5].map((level) => {
        const rows = all.filter((g) => g.level === level);
        return {
          level,
          wins: rows.filter((g) => g.result === "win").length,
          losses: rows.filter((g) => g.result === "lose").length,
          draws: rows.filter((g) => g.result === "draw").length,
        };
      });
      return {
        games: all.slice(0, args.limit).map((g) => ({
          id: g.id,
          level: g.level,
          source: g.source,
          opponentName: g.opponentName,
          memo: g.memo,
          finished: g.finished === 1,
          externalId: g.externalId,
          mode: g.mode,
          playedAt: g.playedAt ? g.playedAt.toISOString() : null,
          opponentRating: g.opponentRating,
          playerRating: g.playerRating,
          endReason: g.endReason,
          playerColor: g.playerColor,
          result: g.result,
          blackCount: g.blackCount,
          whiteCount: g.whiteCount,
          kifu: g.kifu,
          resigned: g.resigned === 1,
          createdAt: g.createdAt.toISOString(),
          commentary: commentaryByGame.get(g.id)?.text ?? null,
          commentarySource: commentaryByGame.get(g.id)?.source ?? null,
          commentaryVersion: commentaryByGame.get(g.id)?.version ?? null,
          savedAnalysisVersion:
            analysisVersionByKey.get(`${g.kifu}|${g.playerColor}`) ?? null,
        })),
        stats,
        totalGames: all.length,
        importGames: all.filter((g) => g.source === "import").length,
        questGames: all.filter((g) => g.source === "quest").length,
        pvpGames: all.filter((g) => g.source === "pvp").length,
      };
    },
  }),

  importGame: defineAction({
    description: "Imports a pasted kifu into the history after client-side legality validation; reports duplicates instead of inserting.",
    request: z.object({
      kifu: z.string().min(2).max(400),
      playerColor: z.enum(["black", "white"]),
      blackCount: z.number().int().min(0).max(64),
      whiteCount: z.number().int().min(0).max(64),
      finished: z.boolean(),
      opponentName: z.string().trim().max(60).optional(),
      memo: z.string().trim().max(200).optional(),
    }),
    response: z.object({
      ok: z.boolean(),
      duplicate: z.boolean(),
      id: z.number().nullable(),
    }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const existing = await db
        .select()
        .from(schema.games)
        .where(
          and(
            eq(schema.games.kifu, args.kifu),
            eq(schema.games.playerColor, args.playerColor),
          ),
        )
        .limit(1);
      if (existing[0]) {
        return { ok: false, duplicate: true, id: existing[0].id };
      }
      const playerCount = args.playerColor === "black" ? args.blackCount : args.whiteCount;
      const oppCount = args.playerColor === "black" ? args.whiteCount : args.blackCount;
      const [inserted] = await db
        .insert(schema.games)
        .values({
          level: 0,
          source: "import",
          opponentName: args.opponentName ? args.opponentName : null,
          memo: args.memo ? args.memo : null,
          finished: args.finished ? 1 : 0,
          playerColor: args.playerColor,
          result: playerCount > oppCount ? "win" : playerCount < oppCount ? "lose" : "draw",
          blackCount: args.blackCount,
          whiteCount: args.whiteCount,
          kifu: args.kifu,
          resigned: 0,
        })
        .returning();
      if (!inserted) throw new Error("importGame: insert returned no rows");
      ctx.invalidateQueries();
      return { ok: true, duplicate: false, id: inserted.id };
    },
  }),

  recordPvpGame: defineAction({
    description: "Records a finished human-vs-human game played on the same device, after server-side kifu validation; duplicate submissions return the existing row.",
    request: z.object({
      // Client-generated idempotency key (one per game), stored as external_id.
      clientId: z.string().trim().min(8).max(64),
      blackName: z.string().trim().max(20),
      whiteName: z.string().trim().max(20),
      kifu: z.string().max(512),
      resignedBy: z.enum(["black", "white"]).nullable(),
    }),
    response: z.object({ id: z.number(), duplicate: z.boolean() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const externalId = `pvp-${args.clientId}`;
      const existing = await db
        .select({ id: schema.games.id })
        .from(schema.games)
        .where(eq(schema.games.externalId, externalId))
        .limit(1);
      if (existing[0]) return { id: existing[0].id, duplicate: true };

      const replay = replayKifuCounts(args.kifu);
      if (!replay) throw new Error("棋譜が不正なため保存できませんでした");
      if (!args.resignedBy && !replay.terminal) {
        throw new Error("終局していない対局は保存できません");
      }
      if (args.resignedBy && replay.terminal) {
        throw new Error("終局済みの対局に投了は記録できません");
      }
      const blackName = args.blackName || "黒";
      const whiteName = args.whiteName || "白";
      // Stored from Black's perspective (player_color='black'); the history
      // list labels pvp rows 黒勝ち/白勝ち so the badge stays unambiguous.
      const result = args.resignedBy
        ? args.resignedBy === "black"
          ? "lose"
          : "win"
        : replay.black > replay.white
          ? "win"
          : replay.black < replay.white
            ? "lose"
            : "draw";
      const [inserted] = await db
        .insert(schema.games)
        .values({
          level: 0,
          source: "pvp",
          opponentName: whiteName,
          memo: `人対人（同じ端末） 黒: ${blackName} / 白: ${whiteName}`,
          finished: 1,
          externalId,
          playerColor: "black",
          result,
          blackCount: replay.black,
          whiteCount: replay.white,
          kifu: args.kifu,
          resigned: args.resignedBy ? 1 : 0,
        })
        // Atomic dedupe on the unique external_id index: a concurrent
        // duplicate submission inserts nothing and returns the first row.
        .onConflictDoNothing()
        .returning();
      if (!inserted) {
        const winner = await db
          .select({ id: schema.games.id })
          .from(schema.games)
          .where(eq(schema.games.externalId, externalId))
          .limit(1);
        if (winner[0]) return { id: winner[0].id, duplicate: true };
        throw new Error("recordPvpGame: insert returned no rows");
      }
      ctx.invalidateQueries();
      return { id: inserted.id, duplicate: false };
    },
  }),

  clearHistory: defineAction({
    description: "Deletes all recorded games and statistics.",
    request: z.object({}),
    response: z.object({ ok: z.boolean() }),
    async handler(ctx) {
      const db = ctx.db<typeof schema>();
      await db.batch([
        // Must run before games are deleted: without the game row a pvp
        // analysis is indistinguishable from the user's own and would start
        // counting toward the weakness statistics.
        db.delete(schema.reviewAnalyses).where(isPvpOnlyAnalysis),
        db.delete(schema.gameCommentaries),
        db.delete(schema.games),
      ]);
      ctx.invalidateQueries();
      return { ok: true };
    },
  }),

  saveCommentary: defineAction({
    description: "Saves the one-sentence commentary for a history game; an analysis-based commentary is never replaced by a light estimate.",
    request: z.object({
      gameId: z.number().int().positive(),
      text: z.string().trim().min(1).max(200),
      source: z.enum(["light", "analysis"]),
      version: z.number().int().min(1).max(100),
    }),
    response: z.object({
      ok: z.boolean(),
      text: z.string().nullable(),
      source: z.enum(["light", "analysis"]).nullable(),
    }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const game = await db
        .select({ id: schema.games.id })
        .from(schema.games)
        .where(eq(schema.games.id, args.gameId))
        .limit(1);
      if (!game[0]) return { ok: false, text: null, source: null };
      // A commentary from the full review analysis outranks a light
      // estimate from the list at the same generator version; a newer
      // generator version may replace an older analysis commentary (it
      // regenerates from the saved analysis when one exists, else falls
      // back to a light estimate rather than keeping stale wording).
      // The guard is in the upsert's WHERE so a concurrent analysis save
      // cannot be overwritten by a light save that started earlier.
      await db
        .insert(schema.gameCommentaries)
        .values({
          gameId: args.gameId,
          text: args.text,
          source: args.source,
          version: args.version,
          updatedAt: new Date(),
        })
        .onConflictDoUpdate({
          target: schema.gameCommentaries.gameId,
          set: {
            text: args.text,
            source: args.source,
            version: args.version,
            updatedAt: new Date(),
          },
          setWhere: sql`${schema.gameCommentaries.source} != 'analysis' OR excluded.source = 'analysis'`,
        });
      const stored = await db
        .select()
        .from(schema.gameCommentaries)
        .where(eq(schema.gameCommentaries.gameId, args.gameId))
        .limit(1);
      // No invalidateQueries: the list generates commentaries one by one and
      // shows them from local state; invalidating here would refetch the
      // history after every row. A fresh mount reads the stored text.
      const row = stored[0];
      return {
        ok: true,
        text: row?.text ?? args.text,
        source: row?.source ?? args.source,
      };
    },
  }),

  getAnalysis: defineAction({
    description: "Returns the cached post-game review analysis for a game, if one was saved.",
    request: z.object({
      kifu: z.string().max(400),
      playerColor: z.enum(["black", "white"]),
      version: z.number().int().min(1).max(100),
    }),
    response: z.object({ data: z.string().nullable() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const rows = await db
        .select()
        .from(schema.reviewAnalyses)
        .where(
          and(
            eq(schema.reviewAnalyses.kifu, args.kifu),
            eq(schema.reviewAnalyses.playerColor, args.playerColor),
            eq(schema.reviewAnalyses.version, args.version),
          ),
        )
        .limit(1);
      return { data: rows[0]?.data ?? null };
    },
  }),

  listSavedAnalyses: defineAction({
    description:
      "Returns recent saved post-game review analyses (kifu, player color, per-move JSON) so the improvement report and training diagnosis can compare the user's tendencies across games; human-vs-human games are excluded.",
    request: z.object({
      version: z.number().int().min(1).max(100),
      limit: z.number().int().positive().max(30).default(20),
    }),
    response: z.object({
      items: z.array(
        z.object({
          kifu: z.string(),
          playerColor: z.enum(["black", "white"]),
          data: z.string(),
          createdAt: z.string(),
        }),
      ),
    }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const rows = await db
        .select()
        .from(schema.reviewAnalyses)
        .where(and(eq(schema.reviewAnalyses.version, args.version), sql`not ${isPvpOnlyAnalysis}`))
        .orderBy(desc(schema.reviewAnalyses.createdAt))
        .limit(args.limit);
      return {
        items: rows.map((r) => ({
          kifu: r.kifu,
          playerColor: r.playerColor,
          data: r.data,
          createdAt: r.createdAt.toISOString(),
        })),
      };
    },
  }),

  recordTrainingAttempt: defineAction({
    description: "Records one first-try answer in training mode (category, correctness, discs lost) for weakness tracking.",
    request: z.object({
      category: z.enum([
        "joseki", "corner", "xc", "mobility", "wing",
        "frontier", "overtake", "parity", "endgame", "reading",
      ]),
      source: z.enum(["own", "joseki", "generated"]),
      positionKey: z.string().min(1).max(420),
      correct: z.boolean(),
      lossDiscs: z.number().min(0).max(200).nullable(),
      chosen: z.string().min(1).max(10),
      best: z.string().min(1).max(40),
    }),
    response: z.object({ ok: z.boolean() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      await db.insert(schema.trainingAttempts).values({
        category: args.category,
        source: args.source,
        positionKey: args.positionKey,
        correct: args.correct ? 1 : 0,
        lossMilli: args.lossDiscs == null ? null : Math.round(args.lossDiscs * 1000),
        chosen: args.chosen,
        best: args.best,
      });
      ctx.invalidateQueries();
      return { ok: true };
    },
  }),

  getTrainingStats: defineAction({
    description: "Returns training totals, per-category accuracy, streak, today's progress, and Leitner review items whose interval has elapsed.",
    request: z.object({
      // Client-local midnight (ISO) so "today" follows the user's timezone.
      dayStart: z.string().max(40).optional(),
    }),
    response: z.object({
      total: z.number(),
      correct: z.number(),
      streak: z.number(),
      lastTrainedAt: z.string().nullable(),
      today: z.object({ attempts: z.number(), correct: z.number() }),
      categories: z.array(
        z.object({
          category: z.string(),
          attempts: z.number(),
          correct: z.number(),
          avgLossDiscs: z.number().nullable(),
        }),
      ),
      // Leitner boxes 1..5: position counts per box, and due review items.
      leitner: z.object({
        boxes: z.array(z.number()),
        due: z.number(),
      }),
      reviewItems: z.array(
        z.object({
          key: z.string(),
          category: z.string(),
          source: z.enum(["own", "joseki", "generated"]),
          box: z.number(),
          dueAt: z.string(),
        }),
      ),
      reviewKeys: z.array(z.string()),
    }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const rows = await db
        .select()
        .from(schema.trainingAttempts)
        .orderBy(desc(schema.trainingAttempts.id))
        .limit(5000);
      const byCategory = new Map<string, { attempts: number; correct: number; lossSum: number; lossCount: number }>();
      for (const r of rows) {
        const entry = byCategory.get(r.category) ?? { attempts: 0, correct: 0, lossSum: 0, lossCount: 0 };
        entry.attempts++;
        if (r.correct === 1) entry.correct++;
        if (r.lossMilli != null) {
          entry.lossSum += r.lossMilli / 1000;
          entry.lossCount++;
        }
        byCategory.set(r.category, entry);
      }
      let streak = 0;
      for (const r of rows) {
        if (r.correct === 1) streak++;
        else break;
      }
      const dayStartMs = args.dayStart ? Date.parse(args.dayStart) : NaN;
      const todayRows = Number.isNaN(dayStartMs)
        ? []
        : rows.filter((r) => r.createdAt.getTime() >= dayStartMs);

      // Leitner system: each position lives in box 1..5. A correct answer
      // promotes it (longer interval), a wrong answer returns it to box 1.
      // Intervals by box: 0 / 1 / 3 / 7 / 14 days since the last attempt.
      const INTERVAL_DAYS = [0, 1, 3, 7, 14];
      interface LeitnerState {
        box: number;
        lastAt: number;
        category: string;
        source: "own" | "joseki" | "generated";
      }
      const states = new Map<string, LeitnerState>();
      for (const r of [...rows].reverse()) {
        const state = states.get(r.positionKey) ?? {
          box: 1, lastAt: 0, category: r.category, source: r.source,
        };
        state.box = r.correct === 1 ? Math.min(5, state.box + 1) : 1;
        state.lastAt = r.createdAt.getTime();
        state.category = r.category;
        state.source = r.source;
        states.set(r.positionKey, state);
      }
      const now = Date.now();
      const boxes = [0, 0, 0, 0, 0];
      const reviewItems: Array<{
        key: string; category: string;
        source: "own" | "joseki" | "generated"; box: number; dueAt: string;
      }> = [];
      for (const [key, state] of states.entries()) {
        boxes[state.box - 1] = (boxes[state.box - 1] ?? 0) + 1;
        const dueAtMs = state.lastAt + (INTERVAL_DAYS[state.box - 1] ?? 0) * 86_400_000;
        if (now >= dueAtMs) {
          reviewItems.push({
            key,
            category: state.category,
            source: state.source,
            box: state.box,
            dueAt: new Date(dueAtMs).toISOString(),
          });
        }
      }
      reviewItems.sort((a, b) => a.box - b.box || a.dueAt.localeCompare(b.dueAt));
      const dueItems = reviewItems.slice(0, 50);
      return {
        total: rows.length,
        correct: rows.filter((r) => r.correct === 1).length,
        streak,
        lastTrainedAt: rows[0] ? rows[0].createdAt.toISOString() : null,
        today: {
          attempts: todayRows.length,
          correct: todayRows.filter((r) => r.correct === 1).length,
        },
        categories: [...byCategory.entries()].map(([category, v]) => ({
          category,
          attempts: v.attempts,
          correct: v.correct,
          avgLossDiscs: v.lossCount ? v.lossSum / v.lossCount : null,
        })),
        leitner: { boxes, due: reviewItems.length },
        reviewItems: dueItems,
        reviewKeys: dueItems.map((i) => i.key),
      };
    },
  }),

  saveAnalysis: defineAction({
    description: "Saves a post-game review analysis so reopening the review does not recompute it.",
    request: z.object({
      kifu: z.string().max(400),
      playerColor: z.enum(["black", "white"]),
      version: z.number().int().min(1).max(100),
      data: z.string().max(200_000),
    }),
    response: z.object({ ok: z.boolean() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      await db
        .insert(schema.reviewAnalyses)
        .values({
          kifu: args.kifu,
          playerColor: args.playerColor,
          version: args.version,
          data: args.data,
        })
        .onConflictDoUpdate({
          target: [
            schema.reviewAnalyses.kifu,
            schema.reviewAnalyses.playerColor,
            schema.reviewAnalyses.version,
          ],
          set: { data: args.data },
        });
      return { ok: true };
    },
  }),
} satisfies ActionsModule;
