import { integer, sqliteTable, text } from "drizzle-orm/sqlite-core";

// One game in the history: against the AI (recorded when it ends), an
// imported kifu (source='import', level=0, possibly unfinished), an
// Othello Quest game synced from the public game list (source='quest'),
// or a human-vs-human game on the same device (source='pvp', level=0,
// player_color='black' so result is from Black's perspective; both names
// are in the memo, White's name also in opponent_name).
export const games = sqliteTable("games", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  level: integer("level").notNull(), // 1..4 AI levels, 5 = same-level AI, 0 for imports/quest
  source: text("source", { enum: ["ai", "import", "quest", "pvp"] }).notNull().default("ai"),
  opponentName: text("opponent_name"),
  memo: text("memo"),
  finished: integer("finished").notNull().default(1), // 0 = 途中棋譜 (import)
  externalId: text("external_id"), // Othello Quest game id (dedupe key)
  mode: text("mode", { enum: ["5min", "1min", "xot"] }), // quest only
  playedAt: integer("played_at", { mode: "timestamp_ms" }), // quest game start
  opponentRating: integer("opponent_rating"), // quest, at game start
  playerRating: integer("player_rating"), // quest, at game start
  endReason: text("end_reason"), // score / resign / timeup / disconnect
  playerColor: text("player_color", { enum: ["black", "white"] }).notNull(),
  result: text("result", { enum: ["win", "lose", "draw"] }).notNull(), // from player's perspective
  blackCount: integer("black_count").notNull(),
  whiteCount: integer("white_count").notNull(),
  kifu: text("kifu").notNull(), // space-separated coordinates, e.g. "f5 d6 c3"
  resigned: integer("resigned").notNull().default(0),
  createdAt: integer("created_at", { mode: "timestamp_ms" })
    .notNull()
    .$defaultFn(() => new Date()),
});

// One first-try answer in training mode (弱点強化ドリル). Retries of the same
// drill are practice only and are not recorded, so accuracy stays honest.
export const trainingAttempts = sqliteTable("training_attempts", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  category: text("category").notNull(), // joseki / corner / xc / mobility / wing / frontier / overtake / parity / endgame / reading
  source: text("source", { enum: ["own", "joseki", "generated"] }).notNull(),
  positionKey: text("position_key").notNull(), // stable id of the drill position (for review scheduling)
  correct: integer("correct").notNull(), // 1 = correct on first try
  lossMilli: integer("loss_milli"), // discs lost vs best * 1000; null when not measurable (joseki recall)
  chosen: text("chosen").notNull(), // square name the user picked
  best: text("best").notNull(), // best / book square name(s)
  createdAt: integer("created_at", { mode: "timestamp_ms" })
    .notNull()
    .$defaultFn(() => new Date()),
});

// One-sentence commentary （一文講評） per history game, generated client-side
// from the kifu: 'light' = static-eval estimate made for the list,
// 'analysis' = regenerated from the full post-game review analysis (which
// replaces a light one; a light one never replaces an analysis one).
export const gameCommentaries = sqliteTable("game_commentaries", {
  gameId: integer("game_id")
    .primaryKey()
    .references(() => games.id),
  text: text("text").notNull(),
  source: text("source", { enum: ["light", "analysis"] }).notNull(),
  version: integer("version").notNull(),
  updatedAt: integer("updated_at", { mode: "timestamp_ms" })
    .notNull()
    .$defaultFn(() => new Date()),
});

// Cached post-game review analysis (per-move JSON), keyed by the game record
// so revisiting a review does not recompute it.
export const reviewAnalyses = sqliteTable("review_analyses", {
  kifu: text("kifu").notNull(),
  playerColor: text("player_color", { enum: ["black", "white"] }).notNull(),
  version: integer("version").notNull(),
  data: text("data").notNull(), // JSON array of per-move analysis
  createdAt: integer("created_at", { mode: "timestamp_ms" })
    .notNull()
    .$defaultFn(() => new Date()),
});
