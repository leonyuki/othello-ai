CREATE TABLE review_analyses (
  kifu TEXT NOT NULL,
  player_color TEXT NOT NULL,
  version INTEGER NOT NULL,
  data TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  PRIMARY KEY (kifu, player_color, version)
);
