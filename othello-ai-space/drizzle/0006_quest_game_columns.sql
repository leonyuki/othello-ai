ALTER TABLE games ADD COLUMN external_id TEXT;
--> statement-breakpoint
ALTER TABLE games ADD COLUMN mode TEXT;
--> statement-breakpoint
ALTER TABLE games ADD COLUMN played_at INTEGER;
--> statement-breakpoint
ALTER TABLE games ADD COLUMN opponent_rating INTEGER;
--> statement-breakpoint
ALTER TABLE games ADD COLUMN player_rating INTEGER;
--> statement-breakpoint
ALTER TABLE games ADD COLUMN end_reason TEXT;
--> statement-breakpoint
CREATE UNIQUE INDEX games_external_id_unique ON games (external_id) WHERE external_id IS NOT NULL;
