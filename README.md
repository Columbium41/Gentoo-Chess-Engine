# chess-engine

Strength-oriented C++20 UCI chess engine with an NNUE evaluation pipeline.

## Bootstrap

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

The current executable implements the initial UCI handshake and accepts the
basic lifecycle commands. Search is not implemented yet, so `go` returns the
placeholder move `0000`.

Planning notes belong in the ignored `plans/` directory.
