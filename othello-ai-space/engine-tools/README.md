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
  budgets, separate transposition tables). Config: `old`, `new` or a path to
  another `othello.ts`, optionally followed by `:{tuningJSON}`. Prints score
  rate, 95% CI (per opening pair), Elo estimate, time used and depth reached.
  `USE_BOOK=1` enables opening-book play (openingWindow/discs like Lv4).
- `sprt.ts <engineA.ts> <engineB.ts> [options]` — the same kind of match run in
  parallel processes, with an SPRT stopping rule; options are in its header.
- `score-spread.ts <reference othello.ts>` — how much wider candidate losses are
  than under another evaluation (`HEURISTIC_SPREAD` in `othello.ts`).
- `gen-selfplay.ts <out.bin> <seconds> <shard> [playDepth] [labelDepth]` —
  self-play positions labelled by a deeper search, as input for `train`.

## Training data and linear pattern weights

Training data is the WTHOR database of tournament games, published by the
Fédération Française d'Othello (FFO); no third-party weights are used.
`train-wthor.cpp` reuses the board, solver and WTHOR reader of the C++
analyser in `/usr/othello`, and needs g++ (C++20, BMI2):

```bash
A=/usr/othello
g++ -std=c++20 -O3 -march=native -pthread -I$A/src -o /tmp/trainer \
  engine-tools/train-wthor.cpp $A/src/engine.cpp $A/src/pattern_eval.cpp
export THREADS=3
/tmp/trainer label $A/data/wthor pos.bin
/tmp/trainer random $A/data/eval.bin pos.bin rnd.bin 700000 5
CORNER10=1 /tmp/trainer train w 4,16,22,28,34,40,46,52 8 0.0015 0 pos.bin rnd.bin rnd.bin rnd.bin rnd.bin
bun engine-tools/export-weights.ts w "description"
bun engine-tools/check-eval.ts w.check
bun engine-tools/holdout.ts pos.bin 20 client/src/othello.ts
```

1. `label` replays every game and labels each position with the final disc
   difference for the side to move: exact at <= 14 empties, WTHOR's
   theoretical score (solved at 24 empties) above 24, interpolated between.
   Every 20th game is held out as a whole.
2. `random` makes off-book positions (1-5 random moves from a tournament
   position), labelled by a fixed-depth search of the C++ engine, exact at
   <= 14 empties. They inherit the holdout flag of the source game.
3. `train` fits each stage by SGD and prints holdout errors with the
   quantized weights. The stage list must equal `STAGE_STARTS` in
   `patterns.ts`; `CORNER10=1` enables the 2x5 corner class.
4. `export-weights.ts` emits `client/src/pattern-weights.ts`.
5. `check-eval.ts` compares the TypeScript evaluation with the trainer's and
   the search's incremental indices with a fresh evaluation.
6. `holdout.ts` prints holdout error and scale by stage for any `othello.ts`.

`train.ts` is the previous trainer (self-play outcomes, old weight layout). It is
kept for reference and does not work with the current `patterns.ts`.

Adoption is decided by `match.ts` A/B results. `gen-training.ts` (self-play
positions as JSONL) only served `train.ts`.

## Evaluation net

`client/src/net-weights.ts` holds the value net the app uses: each of the 42 pattern indices, both mobility counts, both
potential-mobility counts and the disc count look up an 8-vector; the sum goes
through 16 clipped ReLUs (weights per stage) to one output. `train-nn.cpp`
(with `nn-common.hpp`) trains it on the files written by `train-wthor.cpp`:

```bash
g++ -std=c++20 -O3 -march=native -ffast-math -fopenmp -o tnn engine-tools/train-nn.cpp
export THREADS=3 OMP_WAIT_POLICY=passive   # DATA holds pos.bin and rnd.bin
./tnn embed $DATA - net 8 16 6 0.02 0.001 0 0x3ff
./tnn prune $DATA net.net net10.net 10          # drop slots seen < 10 times
bun engine-tools/export-net.ts net10.net 0      # writes net-weights.ts, net10.q.net
./tnn net $DATA - net10.q.net net.check         # holdout of the quantized net
bun engine-tools/check-eval.ts net.check 1000
```

`tnn table` (per-class MLPs compiled to linear tables) and `tnn lin` are the
controls; neither beat the linear weights. `sprt.ts` runs the matches. Re-run
`calibrate-mpc.ts` after changing the net. The linear weights
(`pattern-weights.ts`) are kept only as a baseline for `dump-linear.ts`; the app
does not import them, so `check-eval.ts` now applies to `net.check` only.

The shipped net (2026-12-26) comes from `train-leaves.cpp`, which fits leaves of
the search tree labelled by a depth-8 search with the larger net of
`engine-native`, with a logistic loss (needs `nn-common.hpp`):

```bash
g++ -std=c++20 -O3 -march=native -ffast-math -fopenmp -o tl engine-tools/train-leaves.cpp
NET=a8 LG=6 LB=.03 MIN=40 OW=.4 ./tl $DATA 10 8 16 0 0 8 -
bun engine-tools/export-net.ts a8.net 0
```

The larger net is the same with `MIN=20 ... ./tl $DATA 8 16 32 0 0 8 -`. The
generator of the leaves is not in this repository.

## Policy net

`client/src/policy-weights.ts` orders moves. Training positions come from the
engine's own games, labelled with the move a deeper search chose
(`engine-native/gen.cpp` stores it in bits 24-30 of `meta`; `train-policy.cpp`
expects the move number in the `target` field):

```bash
g++ -std=c++20 -O3 -march=native -ffast-math -fopenmp -o tpol engine-tools/train-policy.cpp
./tpol train 1 0 4 0.1 net.pol 0 moves*.bin        # K=1: one weight per pattern slot
python3 engine-tools/export-policy.py net.pol client/src/policy-weights.ts
```

A version with 8 hidden units (K=9, M=8) predicted the move slightly better
(48% against 47% top-1) but is not implemented in the engine.

## Openings for matches

Random 8-ply openings are often decided already, which hides differences in
strength. `sprt.ts --openings FILE` takes balanced ones (one JSON move list per
line; `engine-tools/openings.txt` holds 1,659 within 2 discs at depth 12).

## Multi-ProbCut calibration

- `calibrate-mpc.ts [seconds=60] [procs=2] [maxDepth=9]` — generates its own
  positions, searches them at depths 0..maxDepth without selective pruning and
  prints `MPC_SHALLOW` / `MPC_SIGMA` / `MPC_EVAL_BIAS` / `MPC_EVAL_SIGMA`
  ready to paste into `othello.ts`. Re-run after any evaluation change.

## AI opening book

The shipped `book-data.ts` (Lv4 only, 1,496 positions) was not made with
`gen-book.ts`: its moves come from self-play lines whose positions at 26 empties
were solved exactly and minimaxed back, starting from the published weak
solution of Othello (Takizawa 2023, arXiv 2310.19387). Lv4 against itself: 7
draws in 7 games, 1 in 7 before. Running `gen-book.ts emit` replaces it.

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
