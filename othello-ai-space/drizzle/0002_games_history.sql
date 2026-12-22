DROP TABLE entries;
--> statement-breakpoint
DROP TABLE entry_details;
--> statement-breakpoint
CREATE TABLE games (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  level INTEGER NOT NULL,
  player_color TEXT NOT NULL,
  result TEXT NOT NULL,
  black_count INTEGER NOT NULL,
  white_count INTEGER NOT NULL,
  kifu TEXT NOT NULL,
  resigned INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER NOT NULL
);
