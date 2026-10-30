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
versioned little-endian quantized NNUE format. Since October 10 the default is
the promoted NNUE network: `chess_engine` loads the file named by the CMake
cache variable `CHESS_DEFAULT_NNUE_FILE` at startup (by default
`networks/packed-20261008/selected.nnue`, which stays outside Git) and
advertises it as the `NNUEFile` default. An empty `NNUEFile` selects classical
evaluation, and another valid file selects that network. If the default file
is missing or invalid, the engine prints one `nnue default unavailable: ...`
line on stderr and starts classical with an empty default. Configure with
`-DCHESS_DEFAULT_NNUE_FILE=` to build a classical-default engine. See
"NNUE default (October 10)".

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

NNUE inference and training/export tooling are implemented. Until October 10
classical evaluation was the default and no network had been promoted (see
"NNUE default (October 10)"). Phase 6 and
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

## Search speed (Track A)

Track A (October 9) removed redundant work from search hot paths without
changing search results: copy-free one-recapture SEE (A1), one SEE per capture
per node (A2), a single quiescence move-generation pass (A3), pin-aware
legality that skips make/unmake for most moves when not in check (A4), and an
exact `gives_check` used for quiescence checks and for futility pruning before
the move is made (A5). The `search_equivalence` golden test
(`tests/search/search_golden.tsv`, recorded from the unmodified search) and
`chess_legality_equivalence` (fast legality, quiescence lists, and
`gives_check` against make/unmake on up to 32,000 random-walk positions)
enforce bit-identical behavior.

Classical fixed-depth benchmark (`tools/search_speed_positions.epd`, Release,
`build-search/`), median NPS of three runs per configuration. Node counts and
best moves are identical in every run of every configuration. Another engine
match was running on the machine, so absolute NPS is noisy; ratios are the
useful signal.

| Position | Depth | Nodes | Best move | Baseline NPS | A5 NPS | Speedup |
|---|---:|---:|---|---:|---:|---:|
| startpos | 7 | 116,652 | b1c3 | 190,425 | 456,331 | 2.40x |
| middlegame-development | 6 | 126,585 | c1g5 | 165,746 | 433,753 | 2.62x |
| kiwipete | 5 | 228,402 | e2a6 | 138,614 | 361,840 | 2.61x |
| qgd-structure | 6 | 126,952 | b2b4 | 180,338 | 465,551 | 2.58x |
| rook-endgame | 10 | 177,941 | b4f4 | 330,248 | 605,317 | 1.83x |
| pawn-endgame | 16 | 693,317 | e2e4 | 844,465 | 943,725 | 1.12x |

Most of the gain comes from A3 (about 1.3x) and A4 (about 1.7x on top); A1 and
A2 are neutral within noise, and A5 adds up to about 15%. With the
`packed-20261008` NNUE candidate, `tools/nnue_bench.sh` reports identical
nodes and best moves for every search; wall time drops about 2-16% (typically
about 11%) because NNUE evaluation dominates. Search speed is not strength
evidence, and NNUE parity must be regenerated on a rebuilt binary before any
gate run.

## Search speed and pruning (October 2026)

Track B (October 9) changed search behavior on top of Track A. Each task was
matched against the previous accepted binary with `tools/search_ab.sh`
(engine A = new, 100 games, 200 ms/move, paired openings, seed 0) and
accepted at score >= 0.53 with no crashes, illegal moves, or time forfeits.
`tools/search_ab_openings.epd` has 30 distinct positions (the curated PGN
yields only 30 distinct 6-16-ply positions, not the planned 40).
`training.match` defaults to `--depth 3`, which together with a move time
caps every move at depth 3; `tools/search_ab.sh` therefore passes
`--depth 64` so the 200 ms move time governs.

| Task | Change | New vs previous (W/D/L) | Score | Decision |
|---|---|---|---:|---|
| B1 | Swap-list `see()`; quiescence skips losing captures | 31/59/10 vs Track A | 0.605 | accepted |
| B2 | Reverse futility (depth <= 3, margin 120/ply) | 31/50/19 vs B1 | 0.560 | accepted |
| B3 | Logarithmic late-move reductions | 28/57/15 vs B2 | 0.565 | accepted |
| B4 | Late move pruning (6/10/16 quiet moves at depth 1/2/3) | not run | - | rejected: changed the `pruning_regression` best move for "aspiration-window swing" (f3g5 -> f3e5) and broke the TT-reuse equivalence in `transposition_table` |
| B5 | Null-move reduction `2 + depth / 4` | 23/64/13 vs B3 | 0.550 | accepted |

All matches had zero crashes, illegal moves, and time forfeits. Cumulative
results for the final binary (Track A + B1, B2, B3, B5), 100 games each:
32/57/11 (0.605) against the Track A binary, and 58/42/0 (0.790) against the
pre-plan baseline. Classical evaluation remained the default throughout.

Fixed-depth classical benchmark (`tools/search_speed_positions.epd`), median
of three runs. Track A keeps nodes identical; Track B reduces them:

| Position | Depth | Nodes baseline/A | Nodes final | NPS baseline | NPS Track A | NPS final | Time baseline -> final |
|---|---:|---:|---:|---:|---:|---:|---:|
| startpos | 7 | 116,652 | 54,474 | 190,425 | 456,331 | 467,768 | 612 -> 116 ms |
| middlegame-development | 6 | 126,585 | 31,367 | 165,746 | 433,753 | 413,296 | 763 -> 75 ms |
| kiwipete | 5 | 228,402 | 37,698 | 138,614 | 361,840 | 341,875 | 1647 -> 110 ms |
| qgd-structure | 6 | 126,952 | 36,612 | 180,338 | 465,551 | 458,314 | 703 -> 79 ms |
| rook-endgame | 10 | 177,941 | 90,717 | 330,248 | 605,317 | 599,438 | 538 -> 151 ms |
| pawn-endgame | 16 | 693,317 | 397,414 | 844,465 | 943,725 | 886,711 | 821 -> 448 ms |

Mean depth reached at 500 ms (20 positions per phase sampled from the
`packed-20261008` long-gate PGNs):

| Evaluator | Phase | Baseline | Track A | Final |
|---|---|---:|---:|---:|
| classical | opening | 5.00 | 6.00 | 7.85 |
| classical | middlegame | 4.55 | 5.40 | 6.90 |
| classical | endgame | 5.00 | 5.85 | 7.25 |
| NNUE | opening | 4.80 | 4.90 | 6.35 |
| NNUE | middlegame | 4.35 | 4.45 | 6.30 |
| NNUE | endgame | 4.00 | 4.05 | 4.95 |

The NNUE benchmark with the final binary completes with no blockers and has
the same two pre-existing wrong tactical moves as the baseline. These are
search results, not NNUE strength evidence: regenerate NNUE parity and
re-gate candidates on a binary rebuilt from these sources before any
strength claim. Rebuilding `build-release/` invalidates the current parity
and gate evidence.

## NNUE inference speed (October 9)

The approved, narrow part of Phase 8 (NNUE inference only; plan
`plans/2026-10-09-nnue-inference-speed.md`). It uses only the standard
library, with no intrinsics, no `-ffast-math` or `-march=native`, and no
change to the weight format. Classical evaluation remains the default.

- **N1, float accumulator with a snapshot stack.** The `double` mirror is
  gone. A `StateInfo` update copies the parent state into the next slot of a
  per-accumulator stack and applies the delta there. `restore` pops that
  slot, so it is bit-exact. The search's accumulator now lives in
  `SearchStorage` and is reused across searches. Its stack is reserved when
  the evaluator is set, or at the first search after the network changes,
  so a search never allocates.
- **N2, dense layers that vectorize.** Each dense row is summed in 16
  independent lanes, which clang's SLP vectorizer turns into NEON
  multiply-adds. The per-element accumulator finiteness checks are removed.
  The hidden-layer, output-layer, and score checks (and their "non-finite"
  messages) remain. The original scalar code is kept as the test-only
  `nnue::reference_evaluate_float`.
- **N3, fixes found by profiling.** (1) Dense rows are computed four at a
  time, with the same arithmetic per row as before, so the results are
  bit-identical to N2. (2) `restore` pops by index instead of copying the
  parent back. A third change, unordered feature lists, gained less than
  3% and was reverted.

Evaluations per second from `nnue_transition_test` with
`networks/packed-20261008/selected.nnue`. Each figure is the median of 3
runs, and each run reports the median of 5 rounds. Release build on an
Apple M1.

| Build | Full refresh | Production (StateInfo) | Reference (feature diff) |
|---|---:|---:|---:|
| Baseline (`ce2ddacc`) | 69,662 | 73,059 | 70,107 |
| N1 | 70,078 | 75,769 | 70,807 |
| N2 (8 lanes, as planned) | 282,470 | 422,936 | 305,946 |
| N2 (16 lanes, kept) | 320,485 | 512,854 | 347,472 |
| N3 (final) | 436,519 | 776,541 | 448,238 |

NNUE search at fixed depth (startpos d12, middlegame-development d12,
kiwipete d10, rook endgame d14; median of 3) went from 85,851 to 491,896
nodes/s in aggregate (5.7x). Node counts and best moves are identical for
N2 and N3. On the `tools/nnue_bench.sh` suite, every search has the same
nodes and best move as the baseline. NPS rose from 73-152k to 408-806k
(`build-nnue/nnue-bench-{baseline,N1,N2,N3}.tsv`).

Mean depth reached at 500 ms. The sample is 20 positions per phase, drawn
with seed 0 from the `selected-gate-v2-long-*` PGNs. A position is endgame
when non-pawn material is at most 13, opening when it is at move 12 or
earlier, and middlegame otherwise. This method differs from the Track B
table above, so compare only within this table.

| Evaluator | Opening | Middlegame | Endgame |
|---|---:|---:|---:|
| Classical (both builds) | 8.15 | 7.20 | 7.50 |
| NNUE, baseline | 6.40 | 5.20 | 4.90 |
| NNUE, final | **9.20** | **7.65** | **7.95** |

Validation matches (`training.match`, 60 games, paired openings from
`tools/search_ab_openings.epd`, seed 0, W/D/L for engine A):

| Match | A vs B | W / D / L | Score |
|---|---|---|---:|
| Equal depth 5 (sanity) | new NNUE vs baseline NNUE | 14 / 34 / 12 | 0.517 |
| 500 ms, `--depth 99` | new NNUE vs baseline NNUE | 40 / 19 / 1 | 0.825 |
| 500 ms, `--depth 99` | new NNUE vs new classical | 29 / 22 / 9 | 0.667 |

No match had a crash, an illegal move, or an evaluator fallback. In the
depth-5 match, the *baseline* engine lost one game on time: it exceeded
the 30 s per-move limit in a two-queens-versus-king position. Both
binaries search millions of nodes at depth 5 in that position. The new
engine finishes in about 9 s; the baseline took over 150 s.

Parity v3 and gate v3 on the rebuilt `build-release/` are in
[`training/README.md`](training/README.md). **The unchanged gate returned
`promote`.** The user later made the network the engine default; see
"NNUE default (October 10)".

Planning notes belong in the ignored `plans/` directory.

## Quiescence explosion fix (October 2026)

Plan: `plans/2026-10-09-queen-ending-search-explosion.md`. In heavy-queen
positions the search spent almost all of its nodes in quiescence. A depth-4
search of `8/8/8/8/8/5q2/2k4K/1q6 b` (mate in one) took 1.89M nodes.
Instrumentation (new `SearchResult` counters `quiescence_nodes`,
`quiescence_in_check_nodes`, `max_quiescence_ply`, `max_ply`; UCI `info` now
reports `seldepth`) showed the cause. `generate_quiescence_moves` added quiet
checks at every quiescence ply, so check, evasion, check, ... repeated up to
the 8-ply cap. Quiescence was 99.2–100% of nodes in the pathological
positions and about half of those nodes were in check. In the controls it
was 72–87%, with few in-check nodes.

Two fixes were accepted:

- **F1.** Quiet checks are generated only at the first quiescence ply
  (`generate_quiescence_moves(position, has_legal_moves, include_quiet_checks)`;
  the two-argument overload is unchanged). In-check nodes still search every
  evasion.
- **F2.** Mate-distance pruning in `negamax` (non-root), applied before the
  TT bound's `alpha_original` is captured.

Depth-4 classical search (`tools/search_explosion_positions.epd`; times in
ms from `build-qsearch/explosion-*.json`, 16 MB TT, Apple M1 Release):

| Position | Nodes before | Nodes after | Q-nodes before → after | Seldepth | Time before → after |
|---|---:|---:|---:|---:|---:|
| two-queens mate in one | 1,890,190 | 267 | 1,889,977 → 100 | 10 → 4 | 2,499 → 0.2 |
| hanging-rook probe | 189,640 | 1,621 | 189,498 → 1,470 | 12 → 6 | 193 → 1.8 |
| two queens vs king | 5,642,482 | 2,978 | 5,642,199 → 2,635 | 12 → 4 | 6,492 → 3.0 |
| queen + rook vs king | 9,698,885 | 23,741 | 9,697,973 → 21,867 | 12 → 6 | 11,784 → 28 |
| queen vs rook (d5) | 314,661 | 8,063 | 313,756 → 7,060 | 16 → 9 | 415 → 11 |
| queen vs king (d6) | 7,135,158 | 46,279 | 7,130,350 → 39,603 | 14 → 8 | 6,854 → 47 |
| control middlegame (d6) | 31,367 | 30,678 | 24,812 → 24,116 | 15 → 15 | 75 → 74 |
| control startpos (d7) | 54,474 | 44,630 | 41,070 → 31,533 | 16 → 14 | 118 → 96 |
| control rook endgame (d10) | 90,717 | 45,871 | 79,062 → 32,788 | 20 → 17 | 151 → 80 |

NNUE (`networks/packed-20261008/selected.nnue`) shows the same pattern. For
example, the hanging-rook probe went from 777,345 to 2,003 nodes. Queen +
rook vs king no longer reports a mate score at depth 4 (29,989 → 1,642).
The old score came from long quiescence check chains. The classical speed
bench (`tools/search_speed_positions.epd`, median of 3) went from 648,282
nodes in 990 ms to 590,471 nodes in 846 ms.

A/B matches (`tools/search_ab.sh`, classical 100 games at 200 ms/move; NNUE
60 games at 500 ms/move, `--depth 99`, paired openings, seed 0). Results are
W/D/L for the new engine. No match had crashes, illegal moves, or time
forfeits.

| Fix | Opponent | Classical | NNUE |
|---|---|---|---|
| F1 | baseline | 50/47/3, 0.735 | 23/35/2, 0.675 |
| F2 | F1 | 29/43/28, 0.505 | 13/31/16, 0.475 |

All four gate probes in `tools/match_positions.epd` are still solved by both
evaluators. The NNUE tactical bench keeps its 2 pre-existing failures. The
new `search_explosion` test sets node budgets at 2× the final counts (534
and 3,242). `build-release/` was not rebuilt. The current parity v3 and gate
v3 promotion evidence belongs to that binary (`5b7eef98…`). Rebuilding it
with these changes requires regenerating parity and re-running the gate.

## NNUE default (October 10)

The promoted network `networks/packed-20261008/selected.nnue` is now the
engine default. Before switching, `build-release/` was rebuilt from
`0cbea60` (the quiescence fix), and the candidate was re-checked on that
binary (engine sha256 `cefb66ad…`):

- **Parity v4** passes (quantization drift 0.061 runtime units, tolerance 1;
  7,547 held-out rows; transition and search-rebuild checks pass).
- **Gate v4**, unchanged settings: **`promote`**. Short slots 1/1/2 and
  1/1/2 (W/D/L, depth 3, 4 games each); long slots 12/5/3 (0.725) and
  17/3/0 (0.925) at 500 ms/move. All 4 probes solved; no crashes, illegal
  moves, time forfeits, or fallbacks. Only the long slots have a score
  threshold (≥ 0.5).
- **Confirmation match**: NNUE vs classical on the same binary, 100 games,
  500 ms/move, `--depth 99`, 30 paired openings
  (`tools/search_ab_openings.epd`, 20 repeated), seed 0: **70 / 18 / 12,
  score 0.79**, +235 Elo (95% interval +38 to +714; per-opening score
  interval 0.556–1.0). No crashes, illegal moves, forfeits, or fallbacks;
  82 games ended in checkmate and 18 in threefold repetition.

**Mechanism.** `UciController` takes an optional default network path.
`main.cpp` passes `chess::build_info::default_nnue_file`, generated from the
CMake cache variable `CHESS_DEFAULT_NNUE_FILE`, which is also part of the
build identity. The controller tries the file once, on its first `run`.
If it loads, it becomes the advertised `NNUEFile` default; if it does not,
the engine reports one stderr diagnostic and starts classical. Loading the
42 MB network takes about 0.4 s at startup. Library users who construct
`UciController{}` still get classical.

**Harnesses.** Every tool that treated "no `NNUEFile`" as classical now
requests classical explicitly with an empty `NNUEFile`:
`training.uci_activation.classical_option` (used by `training.match`,
`training.strength_gate`, `training.nnue.diagnostics`, and
`training.nnue.loss_replay`; engines without the option, such as Stockfish,
are left alone), the self-play `UciEngine` (and so
`training.generate_positions`), and the classical benchmark
`tools/bench.sh`. The UCI smoke and stop tests also pin classical. Scoring
and gate rules are unchanged; only the classical request was added.

**Evidence on the default binary** (engine sha256 `383db88d…`):

- Search output (depth, nodes, score, PV, best move) at depth 7 is identical
  to the gated `cefb66ad…` binary on the 13 positions in
  `tools/bench_positions.epd` and `tools/search_explosion_positions.epd`,
  for both evaluators.
- **Parity v5** passes with the same numbers as v4.
- **Gate v5**, unchanged settings: **`promote`**. Short slots 1/1/2 and
  1/1/2; long slots 13/2/5 (0.70) and 15/4/1 (0.85). All 4 probes solved;
  no crashes, illegal moves, forfeits, or fallbacks. Every game confirmed
  NNUE for the candidate and classical for the opponent.
- Debug and Release CTest pass 28/28 (new `uci_default_nnue` test, added
  only when the default file exists). The Python suite passes 405/406
  (including 2 new tests); the one error, the `test_export` historical
  dataset reference, also fails on the unmodified tree because a local
  dataset manifest is missing.

Caveats: champion and classical are still the same engine in the gate, so
the two long slots are repeated evidence, and every result is at
500 ms/move. Longer time controls are unmeasured.

## Search and time management (October 10)

Three search tasks were tried on the NNUE-default engine. Each step was
A/B tested with `training.match` (200 games, 30 paired openings from
`tools/search_ab_openings.epd`, `--nnue-file` set to the default network,
`--depth 64`) and kept only if it scored at least 0.52 with no crashes,
illegal moves, or forfeits. A marginal pass needed a second match with a
different seed. The frozen baseline is `7547226` built in Release
(`build-baseline-oct10/engine-baseline`).

Accepted:

- **Aspiration widening.** A failed window now widens only the failing
  side, doubling a delta that starts at 16, instead of re-searching with an
  infinite window.
- **Partial-iteration results.** When time stops an iteration, a fully
  searched later root move with an exact or fail-high score above the first
  move's score replaces the best move. The reported depth is not raised.
  Fixed-depth searches are unaffected.
- **Clock time management.** `go wtime/btime` now sets a soft and a hard
  limit: `available = clock - 30 ms`, `soft = available / min(movestogo, 50)
  (25 when absent) + 3/4 increment`, `hard = min(available / 2, 4 * soft)`
  (most of the clock when `movestogo 1`). After each completed iteration from
  depth 4 onward, the search stops once elapsed time reaches
  `0.6 * soft * factor`. `factor` is 1.4 when the best move just changed and
  0.75 when it has held for three iterations. `go movetime` is unchanged.
  `training.match` gained `--tc BASE+INC` for clock games.
- **TT store** never duplicates a key within a bucket. It keeps the old best
  move when the new entry has none. `negamax` probes the TT before generating
  moves; checkmate on the move reaching 100 halfmoves still scores as mate.
  Search output is identical, about 4.5% faster at fixed depth.
- **TT in quiescence.** A quiescence node probes the TT before generating
  moves. Non-PV nodes return the score on a sufficient bound, and the hash
  move orders captures. Results are stored at depth 0, so negamax entries
  always replace them and are never cut off by them.

| Step | Opponent | Control | W/D/L | Score |
|---|---|---|---|---|
| Aspiration + partial iteration | baseline | 100 ms | 63/88/49 | 0.535 |
| Same, confirmation (seed 1) | baseline | 100 ms | 61/98/41 | 0.550 |
| Plus time management | baseline | 8+0.08 | 70/109/21 | 0.623 |
| TT in quiescence | TT-store step | 100 ms | 60/112/28 | 0.580 |
| **Final** (seed 2) | baseline | 100 ms | 78/83/39 | **0.598** |
| **Final** (seed 2) | baseline | 8+0.08 | 95/84/21 | **0.685** |

The final clock match had two time forfeits, both by the baseline (old
`clock/30 + inc` allocation); the new engine never flagged.

Rejected and reverted:

| Step | Score |
|---|---|
| Check extension (no extension for king-and-pawns sides) | 0.475 |
| History gravity and malus | 0.485 |
| Static eval at every node, "improving", RFP to depth 7, LMR terms | 0.5225, then 0.4675 on confirmation |
| TT-cached static eval | 0.495 |

Caveats: only 30 unique openings, so the harness's per-opening Elo intervals
are wide (final 100 ms: +66 Elo, 95% −104 to +280). The golden
`search_equivalence` test searches without a TT, so it cannot see TT
changes. With quiescence TT, the pawn-endgame speed position searches more
nodes and picks `d3e3` instead of `d3d4`. `pruning_regression` and
`search_explosion` passed unchanged at every accepted step. Search behaviour
changed, so NNUE parity must be regenerated, and the network re-gated, on
this binary before any new gate claim.

## Lazy SMP (October 11)

UCI `option name Threads type spin default 1 min 1 max 64`. N threads search
the same root and share one transposition table. Plan:
`plans/2026-10-11-lazy-smp.md`.

- **Lock-free TT.** Each slot holds two relaxed atomic words, `data` and
  `key ^ data`, so a torn write reads as a miss. Buckets hold four slots in
  64 bytes. `probe` returns a copy (`std::optional<TTEntry>`). Slots shrank
  from 32 to 16 bytes, so 16 MB now holds 1,048,576 entries instead of
  524,288. `clear`, `new_search`, and `resize` run only while no search does.
- **Search.** `Threads 1` runs the unchanged single-threaded path and matches
  the previous engine at fixed depth on all 15 speed and explosion positions,
  NNUE and classical. With more threads, helpers run iterative deepening
  with the usual depth-skip pattern and produce no output. The main thread
  owns all limits and reports its own result. When it finishes, it stops and
  joins the helpers. Nodes are added to a shared counter every 1024 nodes.
  Per-thread data is allocated when `Threads` changes, never during a
  search. After an NNUE failure the TT is cleared only after the join.
- `training.match` gained `--threads`, `--engine-a-threads`, and
  `--engine-b-threads`. It sends `Threads` only when the value is not 1.
- Tests: new `search_smp` test. The full CTest suite is clean under
  ThreadSanitizer. `stop` latency is under 2 ms.

NNUE nodes per second over 5 s on the M1 Air (4 performance + 4 efficiency
cores):

| Threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| NPS | 724k | 1241k | 2083k | 2777k |
| Speedup | 1.00 | 1.71 | 2.88 | 3.83 |

Matches: 200 games each, 30 paired openings, `--tc 8+0.08`, NNUE, seed 0:

| Engine A | Engine B | W/D/L | Score | Rule |
|---|---|---|---|---|
| Threads 4 | Threads 1 | 102/77/21 | **0.7025** | ≥ 0.55: pass |
| Threads 1 | `engine-final` (fb9afc2) | 55/101/44 | 0.5275 | ≥ 0.46: pass |
| Threads 8 | Threads 4 | 53/92/55 | 0.495 | informational |

None of the three matches had a crash, illegal move, time forfeit, or
evaluator fallback. On this machine 8 threads give no gain over 4, because
threads 5–8 run on efficiency cores. `Threads` stays 1 by default. The matches
used `build-search-oct10/engine-smp`.

Parity and gate on the committed binary (October 12): `build-release/` was
rebuilt from `a412d05` (engine sha256 `26931731…`). Commands and settings
are the same as v5, and the gate runs at the default `Threads 1`.

| Report | Result |
|---|---|
| `selected-parity-v6.json` | passed; quantization drift 0.061, same as v5 |
| `selected-gate-v6.json` | **promote**; short 2/1/1 and 2/1/1, long 17/2/1 vs champion (0.90, +311) and 11/3/6 vs classical (0.625, +63); all 4 probes solved |

There were no crashes, illegal moves, time forfeits, or evaluator fallbacks.
Champion and classical are the same engine, so the two long slots are
repeated evidence with wide intervals; v5 had 13/2/5 and 15/4/1.

## Rating against Stockfish (October 12)

`training.match` gained `--engine-a-option` / `--engine-b-option NAME=VALUE`
(repeatable, recorded in the JSON config). They limit Stockfish 19
(`data/tools/stockfish/stockfish-macos-universal`) with
`UCI_LimitStrength=true` and `UCI_Elo`. The engine is `build-release/` at
`a412d05` with the default network and `Threads 1`; Stockfish also uses one
thread. All matches use 8+0.08, 30 paired openings, and seed 0. Results are in
`build-release/elo/`.

| Stockfish `UCI_Elo` | Games | W/D/L | Score | Implied rating |
|---|---|---|---|---|
| 2200 | 40 | 32/5/3 | 0.8625 | about 2500 or more |
| 2500 | 40 | 27/9/4 | 0.7875 | about 2730 |
| 2800 | 40 | 7/18/15 | 0.40 | about 2730 |
| **2700** | 200 | 50/86/64 | **0.465** | **about 2680** (per-game 95% about 2640 to 2710) |

There were no crashes, illegal moves, or fallbacks. Stockfish lost one game
on time, in the 2700 match. Stockfish calibrates `UCI_Elo` at slower time
controls, so this is a blitz "limited-Stockfish equivalent", not a CCRL or
FIDE rating. The harness's per-opening interval is much wider (−211 to +155),
because there are only 30 openings. The JSON labels Stockfish's evaluator as
"classical"; that label means only that it is not our NNUE.

## Move ordering and extensions (October 12–13): all rejected

Plan: `plans/2026-10-12-move-ordering.md`. Each step was A/B tested against
the unchanged engine at 8+0.08, with 200 games, 30 paired openings, NNUE, and
`Threads 1`. A step needed a score of 0.52, and a score below 0.55 also needed
a seed-1 confirmation of at least 0.50.

| Step | W/D/L | Score | Nodes at depth 10 |
|---|---|---|---|
| Continuation history (1 and 2 ply, gravity, bonus + malus) | 38/105/57 | 0.4525 | +7.1% |
| Same, bonus only | 31/116/53 | 0.445 | +0.9% |
| Capture history (`victim·16 + hist/32` in the good-capture band) | 42/106/52 | 0.475 | +11.5% |
| LMR: killers −1, zero-history quiets +1 (non-PV) | 48/106/46 | 0.505 | +1.4% |
| Singular extensions (depth ≥ 8, margin 2·depth, multi-cut) | 45/125/30, then 36/120/44 (seed 1) | 0.5375, then 0.48 | +15.9% |
| Same, margin 4·depth | 57/91/52 | 0.5125 | +9.6% |

There were no crashes, illegal moves, forfeits, or fallbacks, and all variants
were TSAN-clean. Likely causes: the butterfly history is unbounded (up to 1e6
and never aged), so bounded continuation tables are on a different scale.
All histories are also cleared at every `go`. The capture-history key dropped
the attacker-aware exchange value. Singular extensions fired too often for
their cost at this time control. Diffs and engines are in
`build-search-oct12/`. The engine source is unchanged.

## Network data and size (October 13–14)

Plan: `plans/2026-10-13-network-data.md`. Two hypotheses, tested separately:
self-play from the current NNUE engine with deeper labels helps at 256/32,
and a 512 accumulator gains more in evaluation than it loses in speed.

- `training.generate_positions --engine-nnue-file` plays self-play with a
  network (recorded with its sha256 in the config; shards without the flag
  are unchanged). 380 shards × 100 games at 5,000 nodes, Stockfish depth 13,
  seed 1: 4,024,147 positions, 2,864,622 quiet, about 80 positions/s on 7
  workers.
- The runtime and training tools accept accumulator widths up to 512
  (`kMaxAccumulatorSize`; arrays sized at the maximum, loops to the loaded
  width). A 256 network's eval and search output is bit-identical. On the
  same tree a 512 network searches about 41% fewer nodes per second.
- `data/packed-20261013`: the new shards first, then the `packed-20261008`
  inputs (27,046,974 unique rows). Both candidates used the champion recipe.

| Candidate | Validation MSE on shared rows (champion 0.04304) | vs `selected.nnue`, 200 games at 8+0.08 | Decision |
|---|---|---|---|
| A: 256/32 | 0.04304 | 58/112/30, 0.570 | accepted for gating |
| B: 512/32 | 0.04138 | 53/92/55, 0.495 | rejected (speed cost) |

On `build-net-oct13` (this tree, Release), A's parity passes and the gate
against `selected.nnue` returned **promote**: short 0/3/1 (champion) and 1/1/2
(classical), long 7/9/4 (0.575) and 13/4/3 (0.75), all probes solved, no
crashes, illegal moves, forfeits, or fallbacks. The network is
`networks/packed-20261013/A-256.nnue`; making it the default is the user's
decision. See `training/README.md`.

**A-256 default (October 15).** A seed-1 confirmation against `selected.nnue`
scored 65/96/39 (0.565) at 8+0.08, and against Stockfish 19 limited to 2700
A-256 scored 59/93/48 (0.5275), about 2721 on that scale (2680 before). The
user made `networks/packed-20261013/A-256.nnue` the default. Existing build
directories keep the old `CHESS_DEFAULT_NNUE_FILE` cache value, so
reconfigure them or use a fresh build directory.

## Integer NNUE inference and SPRT (October 15)

**Integer inference.**
- Networks whose transformer and first dense layer are exactly int16 × scale
  (every v1 weight file) now run an integer path: an int32 accumulator (the
  sums can exceed int16) and an exact integer first layer over the nonzero
  clamped inputs. Other networks keep the float path, which is unchanged.
- It is plain C++20 that clang vectorizes, with no intrinsics or target
  flags. It is not bit-identical to the float path: the maximum difference is
  5e-5 runtime units, and 2 of 45,400 evaluations moved by 1 cp.
- Fixed-depth NPS is 1.16–1.20x at 256 and 1.61–1.72x at 512, so the 512
  penalty against 256 falls from about 43% to about 21%.
- Against the float build, with A-256 on both sides at 8+0.08, it scored
  54/107/39 (0.5375), then 58/101/41 (0.5425, seed 1).
- Parity for A-256 passes on the merged tree
  (`networks/packed-20261013/A-256-parity-v2.json`).

**SPRT.** `training.match --sprt ELO0,ELO1` (`--sprt-alpha`, `--sprt-beta`)
stops a match by the generalized SPRT once a bound is crossed.
- It uses the pentanomial model on game pairs with `--paired-openings`, and
  the trinomial model otherwise. `--games` is the cap.
- The result goes in `summary["sprt"]`. Output without the flag is unchanged.
- Suggested settings, both at 8+0.08: `--sprt 0,5 --games 2000` for search
  changes and `--sprt 0,10 --games 1000` for network screens. See
  `training/README.md`.

**Self-play round 2 (October 16–18).**
- **Data:** A-256 self-play (seed 2, depth-13 labels) gave 4,333,252 quiet
  positions out of 6,050,481. `data/packed-20261015` has 31,254,840 unique
  rows.
- **Training:** both candidates used the champion recipe. Validation MSE on
  548,938 rows shared with `packed-20261013` was 0.04191 for A-256, 0.04123
  for C-256 (256/32) and 0.04057 for D-512 (512/32).
- **Screens:** SPRT [0, 10] against A-256 at 8+0.08 on the integer build.
  - C-256 scored 137/228/81 (0.563, H1 after 446 games).
  - D-512 scored 222/551/227 (0.4975, inconclusive at the 1000-game cap),
    and was rejected.
- **Gate:** C-256's parity passes, but the unchanged gate **rejected** it.
  - Long against A-256: 3/12/5 (0.45). Long against classical: 14/4/2.
  - Short: 1/2/1 and 4/0/0.
  - All probes were solved, with no crashes, illegal moves, forfeits or
    fallbacks.
  - A-256 remains the default.

**Champion SPRT gate (October 18).** The 20-game long match against the
champion has a 95% interval of roughly ±400 Elo, so it cannot resolve a
+40 Elo network. `training.strength_gate --champion-sprt ELO0,ELO1` adds an
SPRT stage against the champion (8+0.08, depth 64, paired
`tools/search_ab_openings.epd`, α = β = 0.05, `--champion-sprt-games` cap,
default 1000). With the flag, the champion decision requires H1; H0, an
inconclusive cap, or any crash, illegal move, forfeit or fallback rejects.
The long champion match still runs but is informational. Every other stage
is unchanged, and without the flag the gate behaves as before. Use
`--champion-sprt 0,10 --champion-sprt-games 1000` for network promotion.
- **C-256 re-gate** (`networks/packed-20261015/C-256-gate-v2.json`, same
  binary and flags as the first gate): **promote**.
  - SPRT vs A-256: 124/226/72 (0.562, about +43 Elo), LLR 2.956 ≥ 2.944,
    H1 after 422 games; pentanomial pairs [3, 44, 84, 58, 22].
  - Long vs A-256 (informational): 6/12/2. Long vs classical: 13/4/3.
  - Short: 1/2/1 and 4/0/0. Probes clean; no crashes, illegal moves,
    forfeits or fallbacks.
  - The long champion match went 3/12/5 in the first gate and 6/12/2 here,
    which shows how noisy it is.
  - Making C-256 the default is the user's decision.

**C-256 default (October 18).** The user made
`networks/packed-20261015/C-256.nnue` the default (`CHESS_DEFAULT_NNUE_FILE`).
The fresh Release build `build-default-oct18/` passes CTest 29/29 and loads
C-256 at startup. Existing build directories keep their cached value.

**Self-play round 3 and E-256 default (October 18–19).**
- **Data:** C-256 self-play (seed 3, depth-13 labels) gave 4,374,648 quiet
  positions out of 6,091,953. `data/packed-20261018` has 34,773,118 train
  and 723,243 validation rows.
- **E-256** (256/32, champion recipe) passed parity.
  - Screen vs C-256, SPRT [0, 10] at 8+0.08: 82/167/41 (0.571), H1 after
    290 games.
  - Gate with `--champion-sprt 0,10`: **promote**. SPRT vs C-256 85/156/39
    (0.582), H1 after 280 games; long 6/12/2 vs C-256 (informational) and
    18/1/1 vs classical; short 1/3/0 and 3/1/0. No crashes, illegal moves,
    forfeits or fallbacks.
- The user made `networks/packed-20261018/E-256.nnue` the default. The
  fresh Release build `build-default-oct19/` passes CTest 29/29.

**Bounded history (October 20).**
- **Change:** butterfly history is `int16_t` with the gravity update
  `h += bonus - h·|bonus|/16384`, bonus `min(16d²+32d, 1200)`. Quiet moves
  searched before a quiet cutoff get the matching malus.
- **Persistence:** history is kept across `go` and halved at the start of
  each search; `ucinewgame` or an evaluator-contract change clears it. Each
  Lazy SMP thread owns its table.
- **Switches:** `CHESS_HISTORY_MALUS` and `CHESS_HISTORY_AGING` (default 1).
- **Result:** with E-256 on both sides, 275/851/200 (0.528, about +18 Elo)
  against `build-default-oct19` at 8+0.08, SPRT [0, 5] H1 after 1326 games.
  No crashes, illegal moves, forfeits or fallbacks.
- **Tests:** new bound, persistence and `ucinewgame` tests; the search golden
  file was regenerated (best move unchanged in all 8 rows). Release build
  `build-default-oct20/` passes CTest 29/29.
- History-based ideas rejected on October 12–13 (continuation and capture
  history, singular extensions) can now be retried with SPRT.

**Bitboard move generation (October 22).**
- **Change:** knight, king and pawn attacks come from precomputed tables,
  sliders from plain-multiply magic bitboards (no PEXT; magics found at
  startup with fixed seeds, about 25 ms). Legal moves come from a checkers
  bitboard, check mask and pin lines instead of make/unmake; en passant and
  positions without exactly one king per side still use make/unmake. Hot
  `Position` accessors are inline.
- **Order:** generated move lists keep the old order, so search output is
  identical (search golden unchanged). New `chess_attack_table` test compares
  the tables and generator with the old ray walk on about 7,600 positions.
- **Speed:** identical nodes at about 1.37x NPS (530k → 730k on one M1 core).
- **Result:** with E-256 on both sides, 147/274/71 (0.577, about +54 Elo)
  against `build-default-oct20` at 8+0.08, SPRT [0, 5] H1 after 492 games.
  No crashes, illegal moves, forfeits or fallbacks.
- `CHESS_STAGED_MOVEGEN` (default 0, staged TT/captures/quiets) is unfinished:
  it lacks the history malus and the other search switches.

**NNUE inference speed (October 23).**
- **Change:** accumulator stack slots store only king squares (no per-ply
  feature-list copy); a per-perspective, per-king-square refresh cache for
  integer HalfKP networks; the first layer builds its active list from bit
  masks and, when each half's weight L1 norm × input limit is below 2^32,
  sums in exact wrapping uint32 lanes; float hidden layers vectorize across
  rows with unchanged per-row arithmetic.
- **Result:** every evaluation is bit-identical to before (79,002 values per
  network for E-256, C-256, D-512, B-512 and `selected`), parity passes with
  the same figures, and fixed-depth search is about 1.28x faster; with the
  move generator about 1.75x `build-default-oct20` (405k → 708k NPS under
  load). Rejected: an int16 accumulator (overflow not provable for E-256),
  lazy updates (about 1%), integer hidden layers (would change results).

**Concurrent match games (October 22).** `training.match --concurrency N`
and `training.strength_gate --concurrency N` play N games at once. Game i
keeps the opening, colours and seed it has at N=1, results join in index
order, and the SPRT is checked on that ordered prefix, so it stops on the
same game count as a sequential run. Keep N within the performance cores
(3 on the M1 while other work runs). See `training/README.md`.

**Rating, output buckets and F-256-b8 default (October 23–25).**
- **Rating:** `build-default-oct23` (move generation + NNUE speedup, E-256)
  scored 163/175/62 (0.626) against Stockfish 19 limited to 2700 over 400
  games at 8+0.08, about 2790 on that scale (A-256 was about 2721).
- **Output buckets:** weight format v2 stores the bucket count in the u16 v1
  reserved at header offset 26; each of N buckets has its own dense stack
  after the accumulator, chosen by `min(N-1, (non_king_pieces+1)*N/32)`.
  The accumulator tracks the non-king piece count per snapshot; the modular
  first-layer path is used only if every bucket's rows pass its bound. v1
  networks are bit-identical (search golden unchanged). Train with
  `train_packed --output-buckets N`; export, parity and match accept v2.
- **F-256-b8:** 8 buckets, round 4 data (`data/packed-20261020`), champion
  recipe. Screen vs E-256 133/261/86 (0.549, SPRT [0, 10] H1 at 480); gate
  with `--champion-sprt 0,10` **promote** (SPRT 135/204/81, 0.564, H1 at 420
  games; long 4/13/3 vs E-256, 15/4/1 vs classical; short 1/2/1 and 3/1/0).
  No crashes, illegal moves, forfeits or fallbacks.
- **Result weight:** 0.2 did not help (F-256-rw02 0.5275 vs E-256,
  inconclusive; F-256-b8-rw02 0.456 vs F-256-b8, H0). Keep 0.
- **Default:** the user made `networks/packed-20261020/F-256-b8.nnue` the
  default; `build-default-oct25/` passes CTest 31/31.
- **Search ideas:** capture history 419/1175/406 (0.503) was inconclusive
  like improving, ProbCut and IIR; continuation history and singular
  extensions were not run (interrupted).

**Search rework (October 26–27).** Four stages, each implemented in its own
worktree and tested by SPRT [0, 5] at 8+0.08 (paired openings, F-256-b8 on
both sides, `--concurrency 3`) against the stage before it:

| Stage | Contents | Result |
|---|---|---|
| 1 Foundation | Per-ply search stack; static eval in the TT (low 16 key bits, data-mixed check word); sticky ttPv bit; incremental pawn key and per-thread pawn correction history; TT score refines the pruning eval; `improving` in reverse futility | 400/1223/377 (0.506) vs `build-default-oct25`, inconclusive |
| 2 Pruning | Reverse futility to depth 8 (`90·(d − improving)`), futility by LMR depth, late move pruning (non-PV), main-search SEE pruning, null move `R = 3 + d/3 + min((eval − β)/200, 3)` with zugzwang verification at depth ≥ 12 | 152/233/29 (0.649) vs stage 1, H1 at 414 |
| 3 LMR | Cut-node flag; LMR for captures; history, killer, check, improving, ttPv and TT-capture adjustments; deeper/shallower re-search | 360/1255/385 (0.494) vs stage 2, inconclusive |
| 4 History and singular | Continuation history (1, 2, 4 plies) in ordering, LMR and history pruning; capture history; singular extensions with double/negative extensions and multi-cut | 157/335/64 (0.584) vs stage 3, H1 at 556 |

Stages 1–4 scored 172/208/34 (0.667, H1 at 414) against stage 2, so stage 3
stays. The merged build `build-default-oct27/` (CTest 31/31, byte-identical
to the tested stage 4 binary) scored 211/186/17 (0.734, about +177 Elo, H1 at
414) against `build-default-oct25`. No crashes, illegal moves, forfeits or
fallbacks in any match. The search golden was regenerated; tactical fixtures
keep their best moves. Self-play gains usually shrink against other
opponents; the rating against Stockfish has not been re-measured.

SPSA (October 27): search constants live in an X-macro registry
(`include/search/search_params.hpp`); `-DCHESS_SEARCH_TUNE=ON` exposes them as
UCI spin options, and `training/spsa.py` runs Fishtest-style SPSA. The default
build plays identically to `build-default-oct27`. Pass 1 tuned 18 pruning,
null-move, LMR and singular constants over 1500 iterations (9000 games at
5+0.05). Most moved by 1–5%; null move became `R = 2 + d/4 + ...` (was
`3 + d/3`). The tuned build scored 219/771/142 (0.534, about +24 Elo, SPRT
[0, 5] H1 at 1132 games) against `build-default-oct27`, with no crashes or
illegal moves, and its values are now the defaults. The search golden was
regenerated (best moves unchanged).

## NNUE SIMD (October 27)

**Change.** Explicit SIMD kernels for integer NNUE inference
(`include/nnue/simd.hpp`): NEON on AArch64, AVX2 when the compiler targets
it (x86-64 builds need `-mavx2` or `-march=x86-64-v3` in
`CMAKE_CXX_FLAGS`), and the existing scalar code otherwise.
`-DCHESS_NNUE_SIMD=OFF` forces the scalar path (and adds `nnue_simd=0` to
the build identity).
- **Accumulator:** one fused pass computes parent − removed rows + added
  rows for a move, a king-move cache refresh and a rebuild, with 64 int32
  channels in registers.
- **First layer:** the clamp builds the active-input list with its values
  compacted (NEON `tbl`, SSSE3 `pshufb`). NEON then multiply-adds eight
  columns per load by lane (`smlal` by lane); AVX2 interleaves column pairs
  for `vpmaddwd`.
- **Hidden layers:** the float 32-wide layers keep their scalar expressions
  but get a compile-time width, so the compiler unrolls them. This applies
  to both builds.
- **Unchanged:** the accumulator stays int32. int16 storage is still not
  provably safe; see the October 23 note.

**Bit identity.** Every kernel is exact integer arithmetic (int32 sums, or
first-layer sums mod 2^32), so any order gives the scalar result, and the
float layers are the same code in both builds.
- New `nnue_simd` test:
  - Each kernel is compared with int64 references on random and extreme
    inputs at every size tail.
  - Whole networks are walked: random games on one reused accumulator
    (StateInfo update/restore with backtracking, king-move cache refreshes,
    the Position-pair update and the snapshot-less restore). At every node,
    the int32 accumulator must equal bias + rows recomputed independently,
    and the first layer must equal an exact int64 recomputation, for both
    sides to move.
  - Networks: F-256-b8, E-256 and D-512, plus synthetic 256, 8-bucket,
    512-chunked and 108-wide networks.
  - Evaluation digests are equal between the NEON and scalar builds, and
    between the AVX2 and scalar x86-64 builds.
- Fixed-depth search output (every info line, nodes, scores, PVs, best
  moves) is byte-identical between the pre-change build, the scalar build
  and the NEON build. This was checked on 10 positions for F-256-b8, E-256
  and D-512, and between the x86-64 AVX2 and scalar builds under Rosetta.

**Speed** (M1, measured while a training job loaded the machine, so noise
is high; interleaved runs, medians):

| Measure | SIMD vs scalar |
|---|---|
| NNUE update + evaluate per search-like child, CPU time | 0.90x (F-256-b8), 0.84x (E-256), 0.90x (D-512) |
| Share of search samples in NNUE (`sample`) | 34.4% → 30.7%, i.e. about 15% less NNUE time |
| Fixed-depth search NPS, 6 positions × 5 runs | +3.1% wall, +1.6% CPU-time, +3.3% nodes per cycle |

Per-position noise was ±5–30%. The scalar build is within noise of the
pre-change build. `nnue_simd_test --bench NETWORK` repeats the
micro-benchmark. AVX2 was compiled and run only under Rosetta; it was not
timed on x86 hardware.

**G-256-b8 default: Stockfish training data (October 27–28).** The first
5 GiB of Stockfish's `nodes5000pv2_UHO.binpack` (1.86 billion positions) was
converted with `training.import_binpack`: a 14% seeded sample, quiet filters
(no check, no capture move, ply ≥ 16), Zobrist dedupe, giving 185.6M rows in
`data/packed-binpack-20261027`. G-256-b8 (256/32, 8 buckets, champion recipe)
trained for 6 epochs on the Apple GPU (`--device mps --batch-size 16384
--learning-rate 0.002`, about 3.3 hours; validation MSE 0.00743). It passed
parity, scored 180/246/58 (0.626, H1 at 484) in the SPRT screen against
F-256-b8, and the gate with `--champion-sprt 0,10` returned **promote**
(SPRT 125/179/60, 0.589, H1 at 364 games; long 13/6/1 vs F-256-b8 and
19/1/0 vs classical; short 1/3/0 and 4/0/0), with no crashes, illegal moves,
forfeits or fallbacks. All matches used the tuned, SIMD search on both
sides. The user made `networks/packed-binpack-20261027/G-256-b8.nnue` the
default; `build-default-oct28/` passes CTest 34/34 and its search is
identical to the gated binary.

Training data attribution: G-256-b8 is trained on data from the Stockfish
developers, `official-stockfish/master-binpacks` on Hugging Face, licensed
under the Open Database License (ODbL) 1.0.


## NNUE v3 inference (October 29)

**Change.** The engine loads and runs weight format v3
(`docs/nnue-v3-format.md`): HalfKAv2_hm features (32 king buckets with a
horizontal mirror, both kings as plane 10), an int16 accumulator, the
pairwise clipped-ReLU product, and an int8 dense stack (16 → 30 → 32 → 1
with the h[15] skip) per output bucket. The code is in `include/nnue/v3.hpp`,
`src/nnue/v3.cpp`, and the v3 branches of the loader, accumulator and
`NnueNetwork`. The v1/v2 paths are unchanged.
- **Loader:** `WeightFile::load_network` returns a v3 network for version 3
  and layout 2. It checks the header (dense bits 8, scales 127 and 64,
  1–8 buckets, L even in [16, 1024], zero reserved bytes), the exact
  payload size, the CRC32, int8 weights in [-127, 127] and dense biases
  within 2^28. It also checks the section 3 overflow bound per channel
  (|bias| + the 32 largest |weight|), so the int16 accumulator provably
  cannot overflow on a legal position. Positions with more than 32 pieces
  are rejected. `WeightFile::load` (float parameters) rejects v3.
- **Accumulator:** a child is parent − removed rows + added rows in one
  fused int16 pass, including the other side's king. On its own king move,
  a perspective refreshes from a cache keyed by (perspective, king bucket).
  The cache keeps piece bitboards in that perspective's oriented, mirrored
  square space, so mirror-image king squares share an entry. Root
  operations (rebuild, Position-pair update, snapshot-less restore)
  refresh from the position. Lazy SMP threads each own their accumulator
  and cache.
- **Inference:** section 5 in exact integers. NEON uses `vdotq_s32` (or
  `smull`/`sadalp` without dot-product support), and AVX2 uses
  `vpmaddubsw`/`vpmaddwd`. Products never saturate (at most 2 · 127 · 127
  per pair). `v3::forward_scalar` stays as the reference.
- **Helpers:** `nnue_v3_eval NETWORK FENS_FILE` prints `out<TAB>runtime`
  (`%.9g`). The test-only `nnue_v3_write_random NETWORK SEED L N` writes a
  deterministic random valid network.

**Tests.** `nnue_v3` covers:
- loader rejections (truncation, trailing data, version, layout, sizes,
  buckets, bits, scales, reserved bytes, checksum, -128 weights, oversized
  biases, an overflow-bound violation, and the exact bound accepted);
- hand-checked feature indices for both perspectives and the e-file mirror;
- kernels against scalar or int64 references, including extremes and every
  size tail;
- about 100k nodes of random make/unmake walks with king moves, castling,
  en passant and promotions, for L ∈ {16, 18, 32, 100, 512, 1024} and
  N ∈ {1, 3, 8}. At every node the incremental accumulator must equal a
  fresh refresh, `forward` must equal `forward_scalar`, and the null-move
  (swapped) evaluation must be right. About 1 in 8 nodes also matches an
  independent int64 implementation that reads the file bytes itself, and
  every clamp region is exercised;
- deterministic fixed-depth search, Lazy SMP, and UCI `NNUEFile`/`eval`/`go`
  with a v3 network.

`nnue_v3_helpers` checks the two helpers together. Release, Debug,
`CHESS_NNUE_SIMD=OFF` and x86-64 `-mavx2` (Rosetta) builds each pass CTest
36/36.

**Bit identity.**
- With G-256-b8 (and F-256-b8, E-256, D-512), fixed-depth search output
  (scores, nodes, PVs, best moves, `eval`) is byte-identical to the
  pre-change build in the NEON, scalar and AVX2 builds.
- `nnue_simd` evaluation digests are unchanged.
- For random v3 networks (L = 16 to 1024), `nnue_v3_eval` output and
  fixed-depth search output are identical across the NEON, scalar and AVX2
  builds.

**Speed** (M1; another job was loading the machine, so noise was high; 9
interleaved rounds, medians of per-round ratios to G-256-b8 with min–max
in parentheses; random v3 networks with 8 buckets):

| Measure | v3 L=512 | v3 L=1024 |
|---|---|---|
| Child update + evaluate + restore per second | 1.36x (1.20–1.70) | 0.85x (0.74–1.13) |
| Evaluation only, per second | 1.70x (1.55–1.88) | 1.02x (0.83–1.23) |
| Fixed-depth search NPS (different trees) | 1.12x (0.91–1.34) | 0.76x (0.68–1.42) |

G-256-b8 medians were 1.36M updates/s, 2.06M evaluations/s and 0.87M NPS.
Random networks change the search tree, so only NPS is comparable, not node
counts. `nnue_v3_test --bench NETWORK [ROUNDS]` repeats the
micro-benchmark for any network. Loading an L=1024 file takes about 0.5 s
(CRC and overflow-bound check). AVX2 was compiled and run only under
Rosetta; it was not timed on x86 hardware.

## H-512-v3-qat default (October 30)

H-512-v3 is the first v3 network (512 wide, 8 output buckets), trained on
`data/packed-binpack-20261027` with the G-256-b8 recipe for 6 epochs on the
Apple GPU (about 5 hours; float validation MSE 0.00709, against 0.00743 for
G-256-b8). Exported as is, the integer network reached only 0.0131: most fc0
and fc1 weights were about one 1/64 step, so they rounded to 0 or ±1. A
2-epoch quantization-aware fine-tune (`--init-checkpoint H-512-v3.pt
--quantization-aware --learning-rate 0.0005 --weight-decay 0`, factorizer
folded; about 1.5 hours), whose forward pass reproduces the integer network
exactly, brought the integer validation MSE to 0.00728.

H-512-v3-qat passed v3 parity (3000/3000 exact `out` matches; quantized
forward within 7e-6 runtime units of the file), scored 139/248/27 (0.635, H1
at 414) in the SPRT screen against G-256-b8, and the gate with
`--champion-sprt 0,10` returned **promote** (SPRT 63/125/20, 0.603, H1 at 208
games; long 6/12/2 vs G-256-b8 and 20/0/0 vs classical; short 0/3/1 and
2/2/0), with no crashes, illegal moves, forfeits or fallbacks. Both sides of
every match used the same v3-capable build. The user made
`networks/packed-binpack-20261027/H-512-v3-qat.nnue` the default;
`build-default-oct30/` passes CTest 36/36 and loads it at startup with no
fallback.

Training data attribution: H-512-v3-qat is trained on data from the Stockfish
developers, `official-stockfish/master-binpacks` on Hugging Face, licensed
under the Open Database License (ODbL) 1.0.
