ALTER TABLE games ADD COLUMN source TEXT NOT NULL DEFAULT 'ai';
--> statement-breakpoint
ALTER TABLE games ADD COLUMN opponent_name TEXT;
--> statement-breakpoint
ALTER TABLE games ADD COLUMN memo TEXT;
--> statement-breakpoint
ALTER TABLE games ADD COLUMN finished INTEGER NOT NULL DEFAULT 1;
