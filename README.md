# chess-engine

Strength-oriented C++20 UCI chess engine with an NNUE evaluation pipeline.

## Bootstrap

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Phases 1 through 4 are complete: the core includes bitboards, FEN parsing,
legal move generation, special moves, make/unmake, Zobrist hashing, repetition
tracking, a deterministic classical evaluator, a bounded legal alpha-beta
search API, transposition tables, move ordering, and validated pruning. The
UCI runtime supports positions, bounded and asynchronous search, stop/quit
handling, clocks, and the single-threaded `Hash`, `Threads`, `NNUEFile`,
`OwnBook`, and `BookFile` configuration options. `NNUEFile` accepts the
versioned little-endian quantized NNUE format. Classical evaluation remains the
default; a valid file explicitly selects a candidate, and an empty option
restores classical evaluation. Every unpromoted network is experimental.

## Opening books

`OwnBook` defaults to `false`. Set `BookFile` to a valid book, then set
`OwnBook` to `true` to return a legal book move at the root before search. A
book uses UTF-8 text with this grammar:

The curated Lichess source is a 24-line CC0 snapshot of Lichess
`chess-openings` (`https://github.com/lichess-org/chess-openings`), from
upstream commit `4b8622759e7ae6f93f011cc6c83a3823401ab45e`; the snapshot was
retrieved on `2026-09-17` (UTC). To
reproduce the ignored local `build/lichess-openings.book` output, install the
dependency and run:

```sh
python3.11 -m pip install python-chess
python3.11 tools/build_opening_book.py \
  tools/curated_lichess_openings.pgn \
  build/lichess-openings.book \
  --max-plies 12 \
  --min-weight 1
```

The generated `build/lichess-openings.book` is ignored and must be regenerated
locally; the engine does not fetch Lichess data at runtime.

```text
# chess-engine-book-v1
<four-field FEN> ; <UCI move> ; <positive uint16 weight>
```

The first line is required. Blank lines and lines beginning with `#` are
ignored after it. The engine chooses the highest-weight legal entry for the
root; ties use source order. Clearing `BookFile` unloads the book, while
setting `OwnBook false` keeps it loaded but disables consultation.

For example, with `openings.book` in the format above:

```sh
printf '%s\n' \
  'setoption name BookFile value openings.book' \
  'setoption name OwnBook value true' \
  'position startpos' \
  'go depth 5' \
  'quit' | ./build/chess_engine
```

To opt in to the curated book, configure its absolute local path and enable
book use:

```text
setoption name BookFile value /absolute/path/to/build/lichess-openings.book
setoption name OwnBook value true
```

`BookFile` defaults to empty. Legal book moves are selected before search;
positions not covered by the book fall back to normal search.

### Task 5 baseline note

The retained development and early-queen terms are a provisional
classical/search baseline. Central-pawn, central-control, and castled-king
candidates, along with the stronger 8/4 weights, were deliberately deferred
or removed after exact tactical-gate regressions. The opening-suite median
node increase of 13% and the incomplete depth/time matrix are known concerns.
The match harness is implemented with `python-chess`; this historical Phase 4
note records that no 200-game result was claimed for the provisional classical
weights. Candidate strength claims now use the unchanged Phase 7 gate described
in [`training/README.md`](training/README.md).

## Phase 4 benchmark and matches

Build the engine, then run the fixed opening/middlegame/tactical/endgame
benchmark. Results are written to the ignored build directory and include the
configuration, seed, depth, nodes, elapsed time, and NPS:

```sh
cmake --build build --parallel
tools/bench.sh ./build/chess_engine
```

For the fixed opening diagnostic, pass its EPD fixture explicitly:

```sh
tools/bench.sh ./build/chess_engine tools/opening_positions.epd
```

Set `BENCH_CONFIG` and `BENCH_SEED` when comparing a named engine or search
configuration; both values are copied into every result row.

For reproducible engine matches, install Python 3.11+ and `python-chess`, then
run for example:

```sh
python3.11 -m pip install python-chess
python3.11 training/match.py \
  --engine-a ./build/chess_engine \
  --engine-b ./build/chess_engine \
  --games 2 --depth 3 --seed 0
```

The match runner writes a JSON result manifest and a PGN file, recording the
engine configuration, seed, opening FENs, results, crashes, and time forfeits.
The manifest also records each engine's UCI identity, active evaluator and
network confirmation, hardware, resource limits, and configuration. Use
`--nnue-file PATH` with `--nnue-manifest PATH` for both engines, or the
per-side `--engine-a-nnue-file` / `--engine-b-nnue-file` flags when they use
different candidates. NNUE runs verify the manifest before startup and confirm
the active network in the same UCI process that plays the match.
Use `--openings PATH` for a validated FEN suite; selection is seeded and
independent of alternating color assignment. Non-start opening games also
write standard PGN `SetUp`/`FEN` headers for replay. `--own-book true|false` and
`--book-file PATH` are forwarded to both engines only when supplied. The
manifest reports finite relative Elo and a rough 95% interval; `--opponent-elo`
additionally supplies an optional absolute estimate and does not change the
relative result. The two-game depth-3 command above remains the smoke test.

The match harness requires Python 3.11 and `python-chess`; install the training
environment described in [`training/README.md`](training/README.md). The two
game depth-3 command is a smoke test, not strength evidence.

## Phase 6 self-play shards

Generate deterministic self-play games with one UCI process per game. The
driver fixes the search depth, hash size, single-threaded configuration, and
book-off setting; `--seed` controls game IDs and sampling. Supplying
`--teacher` labels the deduplicated, source/phase-balanced positions before
the JSONL shard and manifest are published:

```sh
python3.11 training/selfplay.py ./build/chess_engine \
  --teacher /absolute/path/to/stronger-engine \
  --games 16 --depth 8 --max-plies 512 --seed 0 \
  --output data/selfplay.jsonl \
  --pgn data/selfplay.pgn \
  --manifest data/selfplay.manifest.json
```

Use `--master-positions` to mix Phase 6.2 JSONL records after Zobrist/FEN
deduplication. Mixing preserves all unique records by default; an optional
`--max-per-bucket N` applies a recorded cap without allowing a rare bucket to
discard every other bucket. The default seeded `diverse-v1` opening schedule
creates distinct, replayable trajectories. The manifest records engine
identities/configurations, per-game opening and trajectory identities, source
and phase counts, teacher score contract, output checksums, and replay
metadata. A failed, crashed, illegal, or timed-out engine leaves no completed
shard artifacts.

## NNUE transition benchmark

Build an optimized configuration before measuring NNUE candidates:

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --parallel
tools/nnue_bench.sh \
  ./build-release/chess_engine \
  /absolute/path/to/candidate.nnue \
  tools/opening_positions.epd \
  build-release/nnue-transition-results.tsv
```

The benchmark runs the production `StateInfo` accumulator lifecycle, verifies
the supplied candidate, and searches the checked tactical, benchmark, and
opening suites. The TSV separates completed depth/nodes, legal bestmove,
acceptable tactical moves, and timings. It records engine/helper hashes and
matching build identities, suite hashes, active network, diagnostics, and
blockers. Only verified Release or RelWithDebInfo engine/helper pairs can
support performance claims. The wrapper writes a TSV for invalid inputs and
suite/process failures; any blocker, incomplete search, illegal move, or wrong
tactical move exits nonzero. `NNUE_BENCH_SEED`, `NNUE_MANIFEST`,
`NNUE_BENCH_HANDSHAKE_TIMEOUT`, and `NNUE_BENCH_SEARCH_TIMEOUT` control the
seed, manifest, and bounded waits.

The complete preparation → selected-checkpoint training → export → actual
checkpoint parity → expanded diagnostics → optimized benchmark → unchanged
four-stage strength gate workflow, current score units, tolerances, and
measured candidate status are documented in
[`training/README.md`](training/README.md) and
[`docs/nnue-improvements-sep-29-implementation.md`](docs/nnue-improvements-sep-29-implementation.md).

NNUE inference and training/export tooling are implemented; classical
evaluation remains the default and no network has been promoted. Phase 6 and
Phase 7 implementation completion does not imply strength-gate acceptance.
The frozen `balanced-v2` candidate showed mixed held-out results: its master
sign accuracy improved slightly while MSE regressed, and its challenge-set
aggregate regressed. Refreshed parity passes, while the tactical benchmark
misses one of four positions. Diagnostic v3 ran all 14 positions without
blocking errors, with NNUE accepting 9/14 reference sets. Diagnostic v5 passes
with source-PGN identity/hash verified. The final Python suite passed 233/233
in 105.227 seconds with no skips; Debug and Release CTest each passed 22/22,
and current-closure parity passes. The four-stage gate
completed and rejected the candidate: both short slots scored 0/4 and both
long slots scored 0/1/19 (W/D/L); it also missed the hanging-rook probe against
both reference slots. All stages completed without crashes, illegal moves,
or time forfeits. Champion/classical slots are repeated evidence, not
independent games. No network is promoted.
See
[`training/README.md`](training/README.md) for measured results.
The completed implementation and campaign report is
[`networks/nnue-improvements-20260929/report.md`](networks/nnue-improvements-20260929/report.md).

Planning notes belong in the ignored `plans/` directory.
