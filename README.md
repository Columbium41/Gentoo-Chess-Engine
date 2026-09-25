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
versioned little-endian quantized NNUE format; a valid file selects NNUE
evaluation, while an empty option retains the classical evaluator.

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
Match calibration remains deferred until a usable `python-chess`/match
environment is available; no 200-game result is claimed.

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
The manifest also records each engine's UCI-reported name/version (or an
explicit unknown/path fallback), hardware, resource limits, and the current
classical evaluator configuration. Runtime NNUE selection is available through
the UCI `NNUEFile` option; the match runner does not yet expose a separate
NNUE-file command-line flag.
Use `--openings PATH` for a validated FEN suite; selection is seeded and
independent of alternating color assignment. Non-start opening games also
write standard PGN `SetUp`/`FEN` headers for replay. `--own-book true|false` and
`--book-file PATH` are forwarded to both engines only when supplied. The
manifest reports finite relative Elo and a rough 95% interval; `--opponent-elo`
additionally supplies an optional absolute estimate and does not change the
relative result. The two-game depth-3 command above remains the smoke test.

The helper tests run with Python 3.11 without optional dependencies. A real
engine match requires `python-chess`; the 200-game comparison was not run in
this checkout because that package is absent.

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
deduplication and equal source/phase balancing. The manifest records both
engine identities/configurations, per-game seeds, source and phase counts,
teacher score contract, output checksums, and replay metadata. A failed,
crashed, illegal, or timed-out engine leaves no completed shard artifacts.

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

The benchmark runs the production full-refresh and accumulator-update
evaluation APIs, asserts score parity for every transition, then searches the
fixed tactical, benchmark, and opening suites with `NNUEFile` enabled. The TSV
report records median evaluation throughput,
network load time, file size, output scale, network SHA-256, feature layout,
quantization scales, compiler/build type, host, seed, per-position nodes, and
wall-clock time. Set `NNUE_BENCH_SEED` to reproduce a transition sequence and
`NNUE_MANIFEST` to name the candidate's sidecar manifest. Missing manifests,
non-optimized builds, and manifest SHA-256 or score-contract mismatches are
recorded as `blocked` rows instead of being presented as acceptance evidence.
The manifest must identify the candidate hash and HalfKP feature layout, and
declare normalized evaluator output units, side-to-move perspective, output
and inverse target scales, and no UCI-centipawn conversion. The wrapper writes
the TSV even when transition/network loading fails, and exits nonzero whenever
the report contains a blocker or search failure.

Planning notes belong in the ignored `plans/` directory.
