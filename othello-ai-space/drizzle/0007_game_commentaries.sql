CREATE TABLE game_commentaries (
  game_id INTEGER PRIMARY KEY REFERENCES games(id),
  text TEXT NOT NULL,
  source TEXT NOT NULL,
  version INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
