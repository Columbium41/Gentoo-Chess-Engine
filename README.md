# chess-engine

Strength-oriented C++20 UCI chess engine with an NNUE evaluation pipeline.

## Bootstrap

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Phases 1 through 3 are complete: the core includes bitboards, FEN parsing,
legal move generation, special moves, make/unmake, Zobrist hashing, repetition
tracking, a deterministic classical evaluator, and a bounded legal alpha-beta
search API. The UCI runtime supports positions, bounded and asynchronous
search, stop/quit handling, clocks, and the single-threaded `Hash`, `Threads`,
and `NNUEFile` configuration options. NNUE loading remains part of a later
phase.

Planning notes belong in the ignored `plans/` directory.
