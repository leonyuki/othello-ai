CREATE TABLE training_attempts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  category TEXT NOT NULL,
  source TEXT NOT NULL,
  position_key TEXT NOT NULL,
  correct INTEGER NOT NULL,
  loss_milli INTEGER,
  chosen TEXT NOT NULL,
  best TEXT NOT NULL,
  created_at INTEGER NOT NULL
);
--> statement-breakpoint
CREATE INDEX training_attempts_created_idx ON training_attempts (created_at);
