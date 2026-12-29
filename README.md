# chess-engine

A UCI chess engine written from scratch in C++20. It evaluates positions with a
small neural network (NNUE) that runs entirely on the CPU, and this repository
also contains the Python pipeline used to train and test those networks.

The engine has no runtime dependencies beyond the C++ standard library. It has
no board of its own: you play against it through any UCI-compatible chess GUI.

## Contents

- [Highlights](#highlights)
- [Quick start](#quick-start)
- [Playing against it](#playing-against-it)
- [Engine options](#engine-options)
- [How it works](#how-it-works)
- [How strong is it?](#how-strong-is-it)
- [Project layout](#project-layout)
- [Development](#development)
- [Further reading](#further-reading)
- [Credits](#credits)

## Highlights

- **NNUE evaluation** with integer inference, NEON and AVX2 kernels, and
  incremental updates as moves are made. A classical evaluator is built in as a
  fallback.
- **Modern alpha-beta search** with pruning, reductions, singular extensions,
  and learned move ordering.
- **Multi-threaded** search through the `Threads` option.
- **Clock management** for timed games, plus optional opening books.
- **Tested changes**: search and network changes are measured in engine
  matches, and a network must pass a strength gate before becoming the default.

## Quick start

You need CMake 3.20 or newer and a C++20 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

On x86-64, add `-DCMAKE_CXX_FLAGS=-mavx2` to the first command if your CPU
supports AVX2. On ARM64, NEON is used automatically.

> [!IMPORTANT]
> **Network files are not stored in Git.** By default the engine looks for
> `networks/packed-binpack-20261027/H-512-v3-qat.nnue`. In a fresh clone that
> file is missing, so the engine prints a notice and plays with the much weaker
> classical evaluator. To use a network stored elsewhere, set the `NNUEFile`
> option, or configure with `-DCHESS_DEFAULT_NNUE_FILE=/path/to/network.nnue`.

## Playing against it

**In a chess GUI:** add `build/chess_engine` as a new UCI engine in a program
such as Cute Chess, En Croissant, or Arena.

**In a terminal:** run `./build/chess_engine` and type UCI commands:

```text
position startpos moves e2e4
go movetime 1000
```

The engine prints its analysis, then a line such as `bestmove e7e5`. Wait for
that line before typing `quit`, because quitting stops the search early.

## Engine options

| Option | Default | What it does |
|---|---|---|
| `Hash` | 16 | Transposition table size in MB (1–1024) |
| `Threads` | 1 | Search threads (1–64) |
| `NNUEFile` | the default network | Network to load; empty selects classical evaluation |
| `OwnBook` | false | Play moves from the opening book when possible |
| `BookFile` | empty | Path to an opening book |

For longer games, raise `Hash` and set `Threads` to your number of performance
cores. The [development log](docs/development-log.md#opening-books) explains the
book format and how to build the included Lichess-based book.

## How it works

1. **Board and moves.** Bitboards and precomputed attack tables generate legal
   moves quickly.
2. **Search.** The engine looks deeper one step at a time, skips lines that
   cannot matter, and remembers positions it has already seen.
3. **Evaluation.** At the end of each line, the network scores the position. Its
   first layer is updated move by move instead of being recomputed, which is
   what makes a neural network fast enough here.

The default network, H-512-v3-qat, has a 512-wide first layer and eight output
stages chosen by the number of pieces left on the board. The
[NNUE v3 format](docs/nnue-v3-format.md) describes it in full.

## How strong is it?

In October 2026 the engine scored 62.6% over 400 fast games (8 seconds plus 0.08
per move) against Stockfish 19 limited to 2700 Elo, or **about 2790 on that
scale**. This is a blitz estimate against a limited Stockfish, not a CCRL or
FIDE rating.

Later versions beat their predecessors in head-to-head matches, but the rating
has not been measured again:

| Later improvement | Score against the previous version |
|---|---|
| Output buckets (F-256-b8 network) | 54.9% |
| Search rework | 73.4% |
| Automated search tuning (SPSA) | 53.4% |
| Stockfish training data (G-256-b8 network) | 62.6% |
| New network architecture (H-512-v3-qat, current) | 63.5% |

Gains against earlier versions usually shrink against other opponents, so these
results should not be added to the rating.

## Project layout

| Path | Contents |
|---|---|
| `src/`, `include/` | The engine: board, search, evaluation, NNUE, UCI |
| `tests/` | C++ unit, move-generation, search, and protocol tests |
| `training/` | Python tools for data, training, export, and matches |
| `tools/` | Benchmarks, test positions, and data converters |
| `docs/` | Format specification and development history |

Networks, datasets, and checkpoints are generated locally and ignored by Git.

## Development

The training and match tools need Python 3.11 or newer:

```sh
python3.11 -m venv training/.venv
training/.venv/bin/python -m pip install 'torch>=2.0' 'numpy>=1.24' 'python-chess>=1.999'
```

Play two builds against each other:

```sh
training/.venv/bin/python training/match.py \
  --engine-a ./build/chess_engine \
  --engine-b /path/to/other/chess_engine \
  --games 100 --tc 8+0.08 --depth 64 \
  --openings tools/search_ab_openings.epd --paired-openings
```

The match tool uses the classical evaluator unless you name a network. To play
with one, add `--nnue-file NETWORK.nnue --nnue-manifest NETWORK.manifest.json`.

Run the fixed benchmark with `tools/bench.sh ./build/chess_engine`.

To train a network, follow the [training guide](training/README.md). A new
network becomes the default only after it passes the strength gate described
there.

## Further reading

- [Development log](docs/development-log.md): the detailed history, with
  benchmarks, match results, and rejected ideas
- [Training guide](training/README.md): data, training, export, and the
  strength gate
- [NNUE v3 format](docs/nnue-v3-format.md): network architecture and file layout

## Credits

- The default network is trained on data from the Stockfish developers,
  [`official-stockfish/master-binpacks`](https://huggingface.co/datasets/official-stockfish/master-binpacks),
  licensed under the Open Database License (ODbL) 1.0.
- Earlier networks used the CC0 Lichess evaluation database, and the opening
  book comes from the CC0
  [Lichess chess-openings](https://github.com/lichess-org/chess-openings)
  collection.
