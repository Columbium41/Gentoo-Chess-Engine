# chess-engine

Strength-oriented C++20 UCI chess engine with an NNUE evaluation pipeline.

## Bootstrap

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Phases 1 and 2 are complete: the core includes bitboards, FEN parsing, legal
move generation, special moves, make/unmake, Zobrist hashing, repetition
tracking, a deterministic classical evaluator, and a bounded legal alpha-beta
search API. The UCI loop is still the Phase 3 bootstrap, so `go` returns the
placeholder move `0000` until UCI search control is implemented.

Planning notes belong in the ignored `plans/` directory.
