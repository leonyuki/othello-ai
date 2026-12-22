# Engine tools (offline; not shipped in the client bundle)

Measurement and training pipeline for the Othello engine in
`client/src/othello.ts`. `old/` is a frozen copy of the pre-upgrade engine
(hand-tuned heuristic evaluation) used as the A/B baseline.

## Benchmarks

- `gen-positions.ts` — cache representative endgame positions (old-engine
  self-play snapshots + semi-random playouts) at 16/18/20 empties.
  These are self-made FFO-style positions, not the FFO suite itself
  (no external download was available); exact answers at <=14 empties are
  cross-checked against brute force in `bench.ts`.
- `bench-exact.ts <old|new> <empties> [source] [tuningJSON] [capSec]` —
  exact-solve time/nodes/NPS on the cached positions.
- `bench.ts <old|new> [quick]` — correctness vs brute force, exact solve by
  empties, midgame depth/NPS at a 1s budget.
- `match.ts <configA> <configB> <pairs> <timeMs> <seed> [pairOffset]` —
  paired-opening A/B self-play (same opening, colours swapped, equal time
  budgets, separate transposition tables). Config: `old`, `new`, or
  `new:{tuningJSON}`. Prints score rate, 95% CI and Elo estimate.
  `USE_BOOK=1` enables opening-book play (openingWindow/discs like Lv4).

## Pattern-evaluation training

Teacher data is self-play of the previous engine (no external game records
or third-party weights; Edax/Logistello are referenced for the method only):

1. `gen-training.ts <old|new> <shard> <games> <seed> <depth> <out>` —
   fixed-depth self-play with exact endgame (<=16 empties), 7% random moves,
   random 6-ply openings. Every position is labelled with the final disc
   difference (Logistello-style outcome regression).
2. `train.ts <outWeightsJson> <trainFile...> [--epochs N]` — SGD over
   pattern weights (8 stages x 9 pattern classes, symmetry-folded canonical
   indices) + mobility/potential-mobility coefficients, colour-swap
   augmentation, hold-out RMSE report.
3. `export-weights.ts <weightsJson> <info>` — Int8 quantization per
   stage/class, emits `client/src/pattern-weights.ts`.

Limitation: the teacher is the previous engine, so the learned evaluation is
not guaranteed to exceed it; adoption is decided by `match.ts` A/B results.

## Multi-ProbCut calibration

- `calibrate-mpc.ts <depth> <n> <trainFile>` — residual sigma of
  (depth value - depth-4 value) on midgame positions; results are baked into
  `MPC_SIGMA` in `othello.ts`.

## AI opening book

- `gen-book.ts collect` — canonical positions from joseki lines + one-ply
  deviations (discs <= 22).
- `gen-book.ts analyze <shard> <shards> <depth>` — fixed-depth analysis,
  top-3 moves per position.
- `gen-book.ts emit <info>` — emits `client/src/book-data.ts`.

## Same-level AI calibration (level 5)

- `measure-user.ts <shard> <shards> [gamesJson] [outPrefix]` — analyzes the
  user's saved Othello Quest games (exported from the artifact DB by the
  builder; the export itself is user data and is not committed) and writes
  per-move loss + candidate-loss sets. `DEEP=1` re-measures the heuristic
  phase (>16 empties) with a deeper search matching the mirror AI's own
  search strength. Picker parameters in `othello.ts` (`mirrorBand`) were
  fit by simulating the sampler over these candidate-loss sets.
- `mirror-match.ts <opponentLevel> <pairs> <seed>` — paired validation
  games (colours swapped) for the level-5 AI against a shipped level,
  reporting score rate, disc difference, and per-move thinking time.
