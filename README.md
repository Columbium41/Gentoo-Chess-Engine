# chess-engine

Strength-oriented C++20 UCI chess engine with an NNUE evaluation pipeline.

## Bootstrap

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Phase 1 is complete: the core now includes bitboards, FEN parsing, legal move
generation, special moves, make/unmake, Zobrist hashing, and repetition
tracking. Search is not implemented yet, so `go` still returns the placeholder
move `0000`.

Planning notes belong in the ignored `plans/` directory.
