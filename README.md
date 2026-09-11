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
handling, clocks, and the single-threaded `Hash`, `Threads`, and `NNUEFile`
configuration options. NNUE loading remains part of a later phase.

## Phase 4 benchmark and matches

Build the engine, then run the fixed opening/middlegame/tactical/endgame
benchmark. Results are written to the ignored build directory and include the
configuration, seed, depth, nodes, elapsed time, and NPS:

```sh
cmake --build build --parallel
tools/bench.sh ./build/chess_engine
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
engine configuration, seed, results, crashes, and time forfeits.

Planning notes belong in the ignored `plans/` directory.
