# NNUE training environment

The training tools require Python 3.11 or newer, PyTorch, NumPy, and
`python-chess`. Create the local environment from the repository root:

```sh
python3.11 -m venv training/.venv
training/.venv/bin/python -m pip install --upgrade pip
training/.venv/bin/python -m pip install 'torch>=2.0' 'numpy>=1.24' 'python-chess>=1.999'
```

## Current implementation and strength status

The CPU NNUE implementation, teacher/data boundary, deterministic trainer,
exporter, actual-checkpoint parity gate, diagnostics, benchmark, and match gate
are implemented. The runtime is scalar C++20, single-threaded, and uses the
versioned v1 int16 payload. Classical evaluation is still the engine default;
every unpromoted network remains experimental. Implementation completion and
test passes do not imply that a candidate passed the unchanged strength gate.

Teacher scores use the side-to-move perspective and normalize as
`2 / (1 + exp(-score_cp / 400)) - 1`. The dataset target scale is `0.01`; the
runtime `output_scale` is its inverse, `100`. The target scale is contract
metadata, not an extra multiplier on each normalized label. NNUE scores are
reported as `integer_runtime_score` with no UCI-centipawn conversion; only the
classical evaluator uses `classical_centipawns`.

Candidate selection was frozen before matches: `balanced-v2.pt`, epoch 1,
checkpoint SHA-256
`558d5ff59049e9d190462a458471183812af6c6266eed4a20598833500d1373d`, with
exported network SHA-256
`b9fb1eece88ae8189d32e97b150ea4da2ddb36e4e59434f3cdf5d7559cd95fa2`.
The recorded controlled comparison covers the original master, a separately
corrected master revision, and the untouched challenge holdout:

| Candidate | Original master MSE / sign | Corrected master MSE / sign | Untouched challenge MSE / sign |
| --- | ---: | ---: | ---: |
| Fixed baseline | 0.05873870 / 62.3787% | 0.05904093 / 62.3916% | 0.29332934 / 54.5174% |
| Balanced-v2 | 0.05887454 / 63.3791% | 0.05917903 / 63.3920% | 0.29481602 / 53.1294% |
| Corrected-v2 | 0.05848980 / 62.2198% | 0.05879088 / 62.2327% | 0.29383984 / 54.2090% |

Balanced-v2 slightly regresses original-master MSE despite its overall sign
gain. On the 915 original-master positions with a material difference of at
least four pawns, sign accuracy rises from 53.88% to 55.19%. On the 1,527
equivalent untouched-challenge positions, it rises from 44.270% to 49.967%;
the overall challenge MSE and sign results regress. The
corrected-v2 checkpoint was trained from the separate mate-zero label
revision, so its corrected-master result is not a same-target comparison
against the original baseline. Shuffle-only and lower-learning-rate runs both
regressed on the original master holdout. The full machine-readable results
are in the ignored `networks/nnue-improvements-20260929/controlled-comparison.json`.
The fixed original training-only probe measured dense layer 1 strictly inside
its activation range on 5.18% of baseline values and 64.60% of lower-rate
values. That lower-rate run regressed validation quality, so this does not
establish saturation as the cause of weak material response. The selected
checkpoint's 8.30% measurement came from a different Zobrist-selected 128-row
training probe and is not a controlled baseline comparison. A separate frozen
capture diagnostic found 5,121 available true capture paths; it sampled 256
(72 one-ply, 184 two-ply), of which 241 had nonzero net-material change.
Direction alignment on those 241 was 44.813% for baseline, 53.112% for
balanced-v2, and 39.004% for lower-rate. These untuned diagnostics are not
teacher utility or strength results.

The current CPU profile v3 measured a bounded 2,048-position workload at
15,212.89 versus 547.82 samples/second for EmbeddingBag and the legacy path
(27.77× minibatch throughput). A separate no-grad evaluation workload took
0.0437055 s with the legacy path and 0.01729146 s with EmbeddingBag; feature
extraction took 0.20173275 s and 0.21218888 s, respectively. Summing feature
extraction and evaluation gives 0.24543825 s versus 0.22948034 s, about 1.07×
end-to-end faster for EmbeddingBag on this bounded workload. Prediction,
gradient, first/final parameter, evaluation-output, and export checks stayed within stated
tolerances; all 5,245,361 exported int16 slots matched. These are bounded
training/evaluation profile results, not engine search throughput. The earlier
profile-v2 report is explicitly invalidated because its legacy evaluation
worker used EmbeddingBag; the invalidation and replacement are recorded in
`networks/nnue-improvements-20260929/evidence-invalidations.json` and
`current-cpu-profile-v3.json`.

The frozen checkpoint's refreshed `selected-parity-v2.json` report now passes
required 64/16 coverage, quantization/float/integer tolerances of 1/1/2
runtime units, and the recorded continuation checks. The earlier parity report
remains invalidated after the parity source closure changed. The refreshed
Release benchmark completes without blockers but solves only 3 of 4 fixed
tactical positions; the aspiration-window position expects `f3g5` and returns
`d3f5`. The selected run measured 618,170.842 evaluations/second and 1.256×
full refresh; baseline measured 612,866.852 evaluations/second and 1.258×.
This is performance evidence only, not tactical acceptance.

Two diagnostic attempts are retained as failed evidence: the first failed
because python-chess manages `MultiPV`; the second completed cases but rejected
four hand-written acceptable-move sets at the Stockfish 20-cp threshold. A
separate Stockfish-verified suite is available at
`tools/nnue_loss_regressions_v1.epd`: it combines the 12-position v2 diagnostic
set with two historical queen-loss positions. Teacher searches and legal
replays are recorded in matching JSON provenance files. Run it to a new report
path so the failed reports remain available. The selected-candidate v3 run
completed all 14 positions with zero blocking errors; NNUE and classical each
matched 9/14 acceptable-move sets, and Stockfish's primary move matched 10/14.
All 14 declared child-ranking references passed independent 20-cp verification,
and live-process NNUE/classical activation checks passed. In four cases,
Stockfish's selective root search differed from the independent root-child
depth-3 ranking; reports retain both without tuning. Diagnostic v4 passed
without blockers, but review found nested `source_pgn` paths needed complete
alias/hash protection. That fix is in place, and `selected-diagnostics-v5.json`
now passes with no blocking errors and verified source-PGN hash. The full
post-guard Python suite passed 233/233 tests in 105.227 seconds with zero skips;
focused tests passed 28/28 and compilation succeeded. Captured output is
`networks/nnue-improvements-20260929/final-python-tests-v2.stderr`. The
four-stage gate
completed and rejected the candidate: both short slots scored
0/4, both long slots scored 0 wins, 1 draw, 19 losses (raw score 0.025), and
the candidate missed the hanging-rook probe against both reference slots.
All stages had zero crashes, illegal moves, or time forfeits. Champion and
classical slots use the same binary, configuration, and schedule, so there are
two unique evidence groups plus two repeated groups, not 40 independent games.
Each long slot used 10 opening pairs, 6 unique clusters, and 4 repeated pairs.
No candidate is promoted. See the
[implementation and traceability report](../docs/nnue-improvements-sep-29-implementation.md)
for the complete task trace. The [final campaign report](../networks/nnue-improvements-20260929/report.md)
contains the evidence summary and decision. The raw gate report is
`networks/nnue-improvements-20260929/selected.gate.json` and
`networks/nnue-improvements-20260929/selected.gate-statistics-v2.json`.

Fresh self-play C/D shards were reproduced byte-for-byte across 18 records,
with two distinct opening clusters and trajectories. Both games replayed
legally for 13 plies, and every recorded FEN, Zobrist key, and absolute PGN ply
matched; the running NNUE evaluator was confirmed in both processes. Strict
handoff accepted all 18 verified teacher labels and produced disjoint 9/9
split proofs. See the [self-play reproducibility report](../networks/nnue-improvements-20260929/selfplay-reproducibility.json).

## Reproducible preparation-to-gate workflow

The commands below assume the master labeled JSONL, its provenance manifest,
and the unchanged source split are present under `data/nnue-generalization/`.
The preparation command writes a separate balanced training set and preserves
the fixed validation file. It caps only the dominant equal-material positive
and negative training buckets at 12,000; the 23,290 validation records and
their original holdout identity remain unchanged.

```sh
training/.venv/bin/python -m training.nnue.prepare_experiment balance-dataset \
  data/nnue-generalization/combined.labeled.jsonl \
  data/nnue-generalization/combined.labeled.manifest.json \
  data/nnue-generalization/train.nnd \
  data/nnue-generalization/validation.nnd \
  data/nnue-improvements-20260929/prepared-balanced-v2 \
  --cap 12000 --seed 53 \
  --reference-manifest data/nnue-generalization/dataset.manifest.json
```

Train the supported 64/16 model with the declared seed, weight-2 decisive
examples, fixed order, three-epoch maximum, and early stopping. The requested
checkpoint path holds the best validation-MSE epoch; `.latest.pt` is the
resumable latest state, and `.metrics.json` binds the selected checkpoint and
validation identity.

```sh
training/.venv/bin/python -m training.nnue.train \
  data/nnue-improvements-20260929/prepared-balanced-v2/train.nnd \
  data/nnue-improvements-20260929/prepared-balanced-v2/validation.nnd \
  data/nnue-improvements-20260929/prepared-balanced-v2/dataset.manifest.json \
  checkpoints/nnue-improvements-20260929/balanced-v2.pt \
  --epochs 3 --patience 2 --batch-size 256 --learning-rate 0.001 \
  --seed 53 --accumulator-size 64 --hidden-size 16 \
  --selection-metric mse --ordering fixed \
  --decisive-threshold 0.25 --decisive-weight 2
```

Export with output scale 100, the inverse of the dataset target scale 0.01.
Quantization scales are separate parameters; the values below match the
current v1 selected payload.

```sh
training/.venv/bin/python -m training.nnue.export \
  checkpoints/nnue-improvements-20260929/balanced-v2.pt \
  networks/nnue-improvements-20260929/selected.nnue \
  networks/nnue-improvements-20260929/selected.manifest.json \
  --transformer-scale 0.0001 --dense-scale 0.0001 --output-scale 100
```

Build the optimized engine and both C++ parity helpers from the same
configuration. Parity binds the actual checkpoint, exported candidate,
manifest, helper binaries, engine identity, and held-out challenge ancestry.
Required tolerances are 1 runtime unit for quantization and C++ float output,
and 2 units for the rounded C++ integer output.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --parallel
ctest --test-dir build-release --output-on-failure

training/.venv/bin/python -m training.nnue.parity \
  checkpoints/nnue-improvements-20260929/balanced-v2.pt \
  networks/nnue-improvements-20260929/selected.nnue \
  networks/nnue-improvements-20260929/selected.manifest.json \
  build-release/nnue_export_integration_test \
  build-release/nnue_transition_test \
  networks/nnue-improvements-20260929/selected-parity-v2.json \
  --heldout-labels data/nnue-continuations/challenge-descendants.labeled.jsonl \
  --engine build-release/chess_engine
```

Run the expanded versioned diagnostic suite against bundled Stockfish 19, then
the optimized benchmark. Both confirm evaluator activation in the running
process. The benchmark exits nonzero for blockers, incomplete searches,
illegal moves, or a wrong expected tactical move; its historical failure
index is under `networks/nnue-improvements-20260929/`.

```sh
training/.venv/bin/python -m training.nnue.diagnostics \
  --candidate networks/nnue-improvements-20260929/selected.nnue \
  --manifest networks/nnue-improvements-20260929/selected.manifest.json \
  --classical-engine build-release/chess_engine \
  --teacher-engine data/tools/stockfish/stockfish-macos-universal \
  --positions tools/nnue_loss_regressions_v1.epd \
  --output networks/nnue-improvements-20260929/selected-diagnostics-v5.json

NNUE_TRANSITION_TEST=build-release/nnue_transition_test \
tools/nnue_bench.sh build-release/chess_engine \
  networks/nnue-improvements-20260929/selected.nnue \
  tools/opening_positions.epd \
  networks/nnue-improvements-20260929/selected-release-bench-v2.tsv
```

Finally, run the unchanged four-stage gate. Its defaults are 4 short games
per opponent at depth 3 and 20 long games per opponent at 500 ms per move,
seed 0, with a 512-ply cap. Each long-match score must reach at least 50%;
the gate also rejects missed required diagnostics, illegal moves, crashes, and
time forfeits. When no distinct champion network is supplied,
the champion-engine and classical-engine slots use the same classical engine;
the report identifies repeated evidence slots instead of treating them as
independent results.

```sh
training/.venv/bin/python -m training.strength_gate \
  --engine build-release/chess_engine \
  --candidate networks/nnue-improvements-20260929/selected.nnue \
  --candidate-manifest networks/nnue-improvements-20260929/selected.manifest.json \
  --validation checkpoints/nnue-improvements-20260929/balanced-v2.metrics.json \
  --parity networks/nnue-improvements-20260929/selected-parity-v2.json \
  --integration-binary build-release/nnue_export_integration_test \
  --transition-binary build-release/nnue_transition_test \
  --short-games 4 --long-games 20 --short-depth 3 \
  --long-move-time-ms 500 --seed 0 --max-plies 512 \
  --output networks/nnue-improvements-20260929/selected-gate-v2.json
```

Build the C++ integration executable before running the real-model parity
acceptance:

```sh
cmake --build build --parallel
training/.venv/bin/python -m unittest training.tests.test_real_export_parity -v
```

The parity test creates a deterministic `NnueModel` checkpoint, exports it to
the versioned `.nnue` format, then recomputes Python scores from that exported
payload. It compares those scores with the C++ loader and inference executable
on golden and seeded randomized positions. In runtime score units,
`evaluate_float()` must be within `1.0` and rounded `evaluate()` within `2.0`.
Missing dependencies are reported as an explicit failure rather than skipped.

## Phase 6.1 dataset format

`training/nnue/dataset.py` stores normalized evaluator targets in a fixed,
little-endian binary format. The 20-byte header is
`<4sHHIQ` (`NND1`, schema version, HalfKP feature-layout ID, record size, and
record count). Each record is 84 bytes encoded as `<Q64sBBbIfB`:

```text
zobrist, board[64], side_to_move, castling_rights,
en_passant_square, ply, target, source
```

Records are streamed and validated at the boundary. Targets are finite values
in `[-1, 1]`, and a dataset cannot contain duplicate Zobrist keys or use a
different feature layout.

## Phase 6-to-7 dataset handoff

Convert a labeled Phase 6 JSONL shard and its teacher/self-play provenance
manifest into separate train and validation datasets:

```sh
training/.venv/bin/python -m training.nnue.manifest \
  data/labeled.jsonl data/labeled.manifest.json \
  data/train.nnd data/validation.nnd data/dataset.manifest.json \
  --validation-fraction 0.2 --seed 0
```

The handoff validates FEN/Zobrist consistency, target units and scale, teacher
identity, and input checksums. It assigns complete `game_id` groups to one
split before writing, so positions from one game cannot cross train and
validation. The sidecar manifest records the HalfKP layout, score contract,
teacher, source/phase counts, split hashes, input/output checksums, and a
canonical configuration hash. The `.nnd` files and manifests are generated
artifacts and should remain outside Git.

## Continuation augmentation

Generate short, deterministic legal continuations from a labeled JSONL shard:

```sh
training/.venv/bin/python -m training.augment_positions \
  data/labeled.jsonl \
  --output data/continuations.jsonl \
  --manifest data/continuations.manifest.json \
  --seed 55 --max-parents 8192 \
  --exclude-positions data/validation.jsonl
```

The tool validates each input `game_id`, FEN, non-negative ply, and matching
uint64 Zobrist key before writing. It sorts parents by `(game_id, ply,
zobrist)`, samples at most 8192 with the seed, and makes up to two branches of
at most two plies per parent. At the root it chooses a highest-value legal
capture and one seeded quiet move when available; if no capture exists, it
chooses up to two distinct seeded quiet moves. Replies prefer a highest-value
capture and otherwise use one seeded legal move. Tied captures use sorted UCI
moves with the seeded RNG. En passant and promotion captures are included.

Descendants use source `3`, retain the root `game_id`, and record the root FEN,
root Zobrist key, and UCI move sequence. Position keys found in the input,
exclusion files, or earlier descendants are omitted; an excluded first-ply
position is still traversed to find a new second-ply position. Since the root
game grouping is retained, descendants stay with that game during train and
validation splitting. Descendants are unlabeled: run the teacher labeler on
the output before using them for training. The manifest records the input,
exclusion, and output hashes, sampling policy, source, and parent and
descendant counts. Input, output, manifest, and exclusion paths must be
distinct.

## Training objective

Training uses mean squared error, with targets whose absolute normalized score
is at least `0.25` weighted twice by default. This emphasizes larger teacher
scores, including the material and tactical errors found in the strength
diagnosis. The threshold and weight are saved in the checkpoint configuration;
set `--decisive-weight 1` to run the original uniform MSE objective. The
default threshold corresponds to about 205 centipawns under the teacher's
`tanh(score_cp / 800)` target transform.

## Exporting a trained candidate

Export a training checkpoint to the existing versioned `.nnue` format and
write its provenance beside it:

```sh
mkdir -p networks
training/.venv/bin/python -m training.nnue.export \
  checkpoints/run/checkpoint.pt networks/run.nnue networks/run.manifest.json \
  --transformer-scale 0.0001 --dense-scale 0.0001 --output-scale 100
```

The manifest records the checkpoint and network SHA-256 hashes, the training
configuration and its hash, the dataset-manifest hash, architecture, feature
layout, quantization scales, and score contract. Candidate files and sidecars
under `networks/` are generated artifacts and are ignored by Git. The match
harness accepts `--nnue-file` and an optional `--nnue-manifest`; it verifies
the sidecar and records both hashes and paths in the result JSON.

## Strength gate

The gate requires the selected-checkpoint metrics sidecar, current actual
parity report, candidate manifest, and both C++ helper binaries. Do not pass a
training stdout report in place of the checkpoint-bound `.metrics.json`, and
do not reuse parity from an earlier checkpoint or Release identity. The full
current command and its match defaults are in the [reproducible workflow
above](#reproducible-preparation-to-gate-workflow).

The gate runs fixed probes, then four match slots: short and long against the
champion and against classical. Defaults are 4 short games at depth 3 and 20
long games at 500 ms per move, with seed 0 and a 512-ply cap. Each long slot
must score at least 50%. Crashes, illegal moves, time forfeits, missed required
tactics, failed parity/activation, or sub-threshold long results reject the
candidate. If champion and classical use the same executable/configuration,
the report identifies duplicate slots as repeated evidence. Exit status zero
means promotion; implementation or parity completion alone does not.

### Champion SPRT stage (`--champion-sprt`, October 18)

A 20-game long match against the champion has a 95% interval of about
+-400 Elo, so it cannot separate close networks (C-256 scored 3/12/5 there yet
beat A-256 by SPRT, 0.563 over 446 games). With
`--champion-sprt ELO0,ELO1` the champion-strength decision comes from a
sequential test instead:

- After the four slots, the gate runs one extra stage: the candidate against
  the champion through `training.match --sprt` with `--depth 64`,
  `--tc` (`--champion-sprt-tc`, default `8+0.08`), paired openings from
  `--champion-sprt-openings` (default `tools/search_ab_openings.epd`), the
  gate `--seed`, alpha = beta = 0.05, and `--games` = `--champion-sprt-games`
  (cap, default 1000). It uses the same engine binaries and the same NNUE and
  manifest identity checks as the other champion matches, and writes
  `<output stem>-sprt-champion.json/.pgn`.
- The long champion match still runs and is reported, but "scored below 0.5"
  no longer rejects. The long classical threshold, short slots, probes,
  parity, validation and identity checks are unchanged.
- The candidate is rejected unless the SPRT outcome is `H1`. `H0` and
  `inconclusive` (cap reached) both reject with a stated reason, as do crashes,
  illegal moves, time forfeits, and runtime fallbacks in the SPRT stage. A
  `--champion-sprt` run requires `--champion`.
- The gate JSON (and run-record config) records `champion_sprt` (bounds,
  alpha, beta, cap, tc, depth, openings and hash, seed) and a `sprt_champion`
  block with the stage report path and hash, flags, W/D/L, score, LLR, bounds,
  outcome and games used.

Recommended: `--champion-sprt 0,10 --champion-sprt-games 1000` (the "network
screen" bounds above). Without the flag, behaviour and output are unchanged.

## October 2 backlog changes (S30)

See `NNUE-improvements-sep-30.md` ("Implementation status") for outcomes.

- **Runtime fallback:** NNUE inference failures fall back to classical for the
  rest of the session and are reported. The signals are
  `info string evaluator_status backend classical_fallback fallback_evals N`
  (on `isready`, and before `bestmove`/`eval`), the evaluator line
  `info string evaluator classical_fallback file <path>`, and one stderr
  `nnue failure:` line. Match, self-play, bench, diagnostics, and the gate
  reject evidence that contains a fallback. An NNUE engine that does not emit
  `evaluator_status` (any binary built before this change) is rejected. Search
  clears the TT when the evaluator generation, network revision, or fallback
  state changes.
- **Parity v2:** both helpers emit strict TSV rows with build identity and
  source hashes. The verifier requires the engine and helpers to come from one
  current Release/RelWithDebInfo build, and records per-case float/integer
  drift under the unchanged 1/1/2 ceilings. Regenerate parity after any C++
  change. Tests need `NNUE_EXPORT_INTEGRATION_TEST` and `NNUE_TRANSITION_TEST`
  pointed at current helpers; the nonzero 256/32 test takes about 2 minutes in
  Debug.
- **Weight files:** Python and C++ check the header and exact file size before
  reading the payload. Python decodes float32 with finite checks, and manifest
  verification requires a runtime-loadable file.
- **Output safety:** bench, audit, export, and gate refuse outputs that alias
  direct or transitive inputs. A blocked gate preflight writes a bounded
  `gate_preflight_failure` record (exit 2).
- **Self-play:** the engine receives
  `position startpos|fen <root> moves <full history>`
  (`root-plus-full-move-list-v1`). Sampling policy v2 defines `ply` as plies
  since the root, plus `root_ply_offset` and `game_ply`; phase uses `game_ply`.
- **Resume:** `--resume` records the parent checkpoint SHA-256 and ancestry,
  and rejects code, dependency, thread, or determinism changes unless
  `--new-experiment` is passed.
- **Terminal mask:**
  `python -m training.nnue.terminal_mask --dataset-manifest M --source-pgn P... --output O`
  writes a mask bound to row identities. `train.py --terminal-mask S
  --material-anchor-coefficient C` applies the optional material-anchor
  term (rejected at C = 0.05). C = 0 is bit-identical to baseline.
- **New diagnostics:**
  - `training.nnue.loss_replay`: gate-loss first-error replay
  - `training.nnue.error_groups`: coverage and error grouping
  - `training.nnue.mirror_augment`: mirror probes and training-only
    augmentation
  - audit `--teacher-engine/--teacher-depth`: paired capture teacher utility
  - mirror audit results now report normalized and runtime units and apply
    the runtime tolerance

  All of these are diagnostics, not strength evidence.
- **Data path:** each record's board is built once, and validation baselines
  reuse the main pass. Train+validate runs about 2× faster and the audit
  about 1.85× faster, with identical outputs.

## October 3 training fix

See `plans/2026-10-03-nnue-training-fix.md` and the "Training-fix ablation"
section of `NNUE-improvements-sep-30.md`.

- **Score units:** NNUE output is teacher-space `t = tanh(cp / 800)` times
  `output_scale`. `Evaluator` now converts it to centipawns
  (`800·atanh(t)`, saturating at ±10000) before search, so NNUE and classical
  share search margins. UCI `eval` still reports `integer_runtime_score`, and
  network-level parity is unchanged.
- **Trainer options** (all off by default; configs and checkpoints are
  unchanged when off):
  - `--track-train-metrics`: training-split metrics in every history entry
  - `--tied-perspectives`: one transformer shared by both perspectives
  - `--factorizer`: training-only piece-square rows, folded into HalfKP at
    export and parity (v1 format unchanged)
  - `--weight-decay`: AdamW decoupled weight decay
- **Ablation:** every arm on prepared-balanced-v2 still selects epoch 1. The
  factorizer improves MSE and sign beyond seed noise; tying removes the
  side-to-move color shortcut. Neither fixes overfitting at 66,587 rows, so no
  candidate was exported. Diagnostic only; not strength evidence.
- **Score-units A/B:** frozen balanced-v2 on both sides, 40 paired games at
  500 ms/move: with conversion 8 W / 23 D / 9 L (score 0.4875; 6 unique
  openings, Elo interval ±445). Null result: that network's output barely
  moves, so the conversion has little to act on. Diagnostic only.

## Large-scale position data (October 3, step 2)

Two tools produce tens of millions of labeled positions as gzip labeled-JSONL
shards. Each shard has its own manifest, and every shard passes the strict
`training.nnue.manifest` handoff unchanged (the handoff now reads `.gz`
input). Records keep the existing schema and add fields for later filtering
and blending: `in_check`, `teacher_best_move`, and, for self-play only,
`engine_move`, `game_result`, and `result_stm` (+1/0/-1 for the side to move,
or null when the game hit the ply cap). Positions are deduplicated within a
run, not across sources.

**Lichess evaluation database** (CC0, about 416M positions, a 22.4 GB
archive). The importer streams the URL through `curl | zstd -dc`, so the
archive never touches disk. It keeps a seeded hash sample of FENs and uses
the deepest analysis's first PV. Lichess scores are from White's point of
view: a 120-position Stockfish check agreed 120/120 in White's POV. They are
converted to side-to-move. Mates map to ±30000 cp (target ±1) and make up
about 20% of the database. FENs have no clocks, so `ply` is 0
(`ply_known: false`) and `phase` is material-only. Source is `4`, and each
position is its own `game_id`. The manifest declares
`label_source: lichess_eval_db` with `depth_policy:
variable_at_least_min_depth`, and the handoff checks each label's depth
against `min_depth`. `lichess-summary.json` is written only when the whole
input stream ended successfully; if it is missing, the run is incomplete.

```sh
training/.venv/bin/python -m training.import_lichess_evals \
  --output-dir data/positions-20261003/lichess --sample-rate 0.06 --seed 0 --workers 5
```

**Engine self-play with Stockfish labels.** Each game opens with 4–8
seeded random plies. Our engine (classical, verified at startup) then plays
both sides at 5,000 nodes per move. Every reached position is labeled at
Stockfish depth 9 under the `label_with_teacher` contract. Teacher scores
adjudicate games: a win needs ≥1000 cp for 4 consecutive plies; a draw needs
≤10 cp for 12 plies after ply 80; the ply cap is 400. Shard `i` is seeded
from `(seed, i)` and is byte-reproducible. Completed shards are skipped, so
rerunning the same command resumes. Measured throughput is about 28
positions/s per worker, about 53 bytes per position compressed.

```sh
training/.venv/bin/python -m training.generate_positions \
  --engine build-release/chess_engine \
  --teacher data/tools/stockfish/stockfish-macos-universal \
  --output-dir data/positions-20261003/selfplay \
  --shards 1000 --games-per-shard 100 --workers 6 --seed 0
```

`--resume` continues an interrupted import. It verifies the complete shards
already in `--output-dir` (checksums, record counts, and the same input
identity and import configuration), loads their positions for
deduplication, and streams the input again from the start. Lines are skipped
without conversion until the line that produced the last kept record,
matched by placement and side to move and then by Zobrist key; numbering
continues after the existing shards. The October 3 import failed after
259,183,093 lines (curl exit 56) with 16 shards. The October 8 resume
against the unchanged file (same etag and size) found the resume point at
line 259,183,065 and read all 416,442,401 lines, adding 9,365,807 positions
in shards 16–25 for 24,520,882 in total. That took 36 minutes, and
`lichess-summary.json` records `complete_input_read: true`.

`UciEngine.search` now accepts `nodes=` as an alternative to depth, and
`TeacherScore` records the teacher's `best_move`. A single shard (about 10k
self-play positions, or up to `--shard-size` Lichess positions) fits the
current handoff. Feeding tens of millions of rows to training needs step 5:
binary precomputed features, per-shard provenance, and cross-source
deduplication. The data is not strength evidence, and classical remains the
default.

## Quiet filter and result blend (October 5, step 3)

A static evaluator cannot score tactics, so step 3 keeps only quiet positions
and blends the teacher score with the game result.

**Quiet filter.** `training.filter_quiet` copies each shard in a directory,
dropping records where the side to move is in check (computed from the FEN),
the teacher's best move is a capture (en passant included), or there is no
teacher best move. An illegal or missing `teacher_best_move` field is an
error. Output shards keep the record schema and their input manifest's
provenance, so they pass the handoff unchanged. Each output manifest adds a
`quiet_filter` block: the policy, the filter source hash, the parent shard
and manifest hashes, the kept count, and per-reason drop counts. Completed
outputs are skipped, so rerunning resumes; the per-run totals print to
stdout as JSON.

On the October 3 data this kept 17,178,788 of 24,520,882 Lichess positions
(70.1%; 5,252,239 capture best moves, 2,089,855 in check) and 7,413,437 of
10,067,465 self-play positions from all 1,000 shards (73.6%; 1,754,243
captures, 899,785 in check). No record lacked a best move. Outputs are under
`data/positions-20261003/quiet/` (untracked).

```sh
training/.venv/bin/python -m training.filter_quiet \
  data/positions-20261003/selfplay data/positions-20261003/quiet/selfplay --workers 3
```

**Result blend.** The handoff takes `--result-weight w` (default 0, which
leaves the dataset and manifest byte-identical to before). Each train record
with a known `result_stm` gets the target
`(1 - w) · teacher_target + w · result_stm`; records without a result
(Lichess positions, ply-capped self-play games) keep the teacher target.
Validation targets are never blended, so validation MSE still measures
agreement with the teacher and stays comparable across weights. The weight is
part of the dataset configuration hash, and the manifest's `result_blend`
block records how many train rows were blended.

```sh
training/.venv/bin/python -m training.nnue.manifest \
  data/positions-20261003/quiet/selfplay/selfplay-00000.jsonl.gz \
  data/positions-20261003/quiet/selfplay/selfplay-00000.manifest.json \
  train.nnd validation.nnd dataset.manifest.json --result-weight 0.3
```

No weight has been tuned yet; choosing one needs training at a scale that
step 5 enables. This is data preparation, not strength evidence.

## Packed training data (October 7, step 5)

The single-file handoff rebuilds every row with python-chess during each
epoch and proves split membership per row; that does not scale to millions
of rows. Step 5 adds a packed path for large data. The `.nnd` handoff and
`training.nnue.train` are unchanged.

**Packing.** `training.nnue.packed` validates every record once, with the
same checks as the handoff (FEN, Zobrist, phase, teacher contract, shard
checksum and count). It writes fixed-width NumPy columns that training
memory-maps: `board.npy` (N×64 piece codes), `side_to_move`, `target`
(teacher), `result` (side-to-move game result, −128 when unknown), `source`,
`phase`, `zobrist`, plus `train_index.npy` and `validation_index.npy`.

- **Deduplication:** across all shards by Zobrist key. The first occurrence
  wins, in `--shards` directory order, then file order, then line order.
- **Split:** by `root_game_id` (`game_id` when absent). A group goes to
  validation when `blake2b(seed, group)` falls below the fraction, so a game
  never spans both splits. Records with `opening_cluster_id` are rejected.
- **Provenance:** recorded per shard, not per row. `packed.manifest.json`
  lists each shard's data and manifest hashes, input and kept counts,
  duplicates dropped, teacher-identity hash, label source, and quiet-filter
  policy. It also hashes every column file, and the loader verifies those
  hashes and that the two index files partition the rows. All shards must
  share one score contract. The build is staged and published by renaming
  the finished directory.

```sh
training/.venv/bin/python -m training.nnue.packed data/packed-20261007 \
  --shards data/positions-20261003/quiet/selfplay data/positions-20261003/quiet/lichess \
  --validation-fraction 0.02 --seed 0 --workers 7
```

**Training.** `training.nnue.train_packed` reads batches by index and builds
HalfKP `embedding_bag` inputs with NumPy (`packed.halfkp_bags`, tested equal
to `features.feature_indices`). `NnueModel.forward_bags` evaluates mixed
sides to move in one call. Each epoch visits a seeded permutation of the
train split; `--epoch-rows` caps it. `--result-weight w` blends train targets
with known results toward `result_stm`. Validation and a fixed train sample
(`--train-sample-rows`, default 200,000) are measured every epoch on teacher
targets, which is the step 1 fit check at scale. Checkpoints, `.latest`
resume state, and the `.metrics.json` sidecar keep the `training.nnue.train`
structure, so export, parity binding, and the gate accept them. The default
batch is 4096.

```sh
training/.venv/bin/python -m training.nnue.train_packed data/packed-20261007 \
  checkpoints/packed-20261007/factorizer-w0.pt --epochs 10 --patience 2 \
  --accumulator-size 64 --hidden-size 16 --factorizer --result-weight 0 --seed 0
```

Measured on an M1 MacBook Air with the factorizer: 64/16 trains at about
156k rows/s with batch 4096 (206k at 16384), and 256/32 at about 64k rows/s
(99k at 16384). The previous path peaked around 15k rows/s.

**First packed run (October 7).** `data/packed-20261007` holds 17,611,703
unique quiet positions (7,064,195 self-play, 10,547,508 Lichess; 351,329
duplicates dropped): 17,253,333 train and 358,370 validation rows. Packing
took 6.5 minutes on 7 workers. A 64/16 factorizer run with no result blend
(`checkpoints/packed-20261007/factorizer-w0.pt`) took about 114 s per epoch:

| Epoch | Validation MSE | Train-sample MSE | Validation sign accuracy |
| ---: | ---: | ---: | ---: |
| 1 | 0.05089 | 0.04641 | 80.14% |
| 2 | 0.04838 | 0.04030 | 80.51% |
| 3 (selected) | 0.04827 | 0.03696 | 80.09% |
| 4 | 0.04830 | 0.03435 | 80.54% |

The predict-zero validation baseline is 0.22952, so the fit check from step 1
passes at this scale, and validation improves past epoch 1, unlike every
66,587-row run. Validation then plateaus while train-sample MSE keeps falling.
Self-play validation rows score 0.0336 MSE and Lichess rows 0.0585 (Lichess
includes saturated mate targets). This validation set differs from the
earlier holdouts, so the numbers are not comparable with them. It has not
been exported, parity-checked, or gated: diagnostic only, not strength
evidence.

A 256/32 factorizer run on the same data
(`checkpoints/packed-20261007/factorizer-256-w0.pt`, about 260 s per epoch)
selected epoch 2 with validation MSE 0.04607 and sign accuracy 81.25%,
against 0.04827 and 80.09% for 64/16. Epochs 1–4 scored 0.04890, 0.04607,
0.04652, and 0.04619 while train-sample MSE fell from 0.04331 to 0.02730, so
patience 2 stopped it after epoch 4. It improves both sources (self-play
0.0312, Lichess 0.0565) and all phases. Diagnostic only, not strength
evidence.

**Learning-rate decay (October 7).** `train_packed --lr-decay g` multiplies
the learning rate by `g` each epoch (`lr · g^(epoch−1)`, derived from the
epoch so resume is exact). On 256/32 with the factorizer:

| Run | Validation MSE by epoch | Selected | Train-sample MSE at selection |
| --- | --- | ---: | ---: |
| no decay | 0.04890, 0.04607, 0.04652, 0.04619 | 0.04607 (2) | 0.03545 |
| `--lr-decay 0.3` | 0.04890, 0.04531, 0.04433, 0.04464, 0.04468 | 0.04433 (3) | 0.03277 |
| `--lr-decay 0.5` | 0.04890, 0.04538, 0.04440, 0.04469 | 0.04440 (3) | 0.03048 |

Decay lowers the best validation MSE by about 4%. 0.3 and 0.5 tie, and 0.3
reaches it with less training-set fit. Both still overfit after epoch 3, even
at a learning rate of 2.7e-5. The decay-0.5 run was stopped during epoch 5
before writing its metrics sidecar; `--resume` finishes it. The selected
decay-0.3 checkpoint is
`checkpoints/packed-20261007/factorizer-256-w0-decay0.3.pt`. Diagnostic only.

**Weight decay (October 8).** On top of 256/32, factorizer, and
`--lr-decay 0.3`. AdamW shrinks weights by learning rate × decay per step;
with about 4,200 steps per epoch this is far stronger than in the October 3
ablation (about 260 steps per epoch), where 0.01 and 0.1 had no effect.

| `--weight-decay` | Validation MSE by epoch | Selected | Sign accuracy | Self-play / Lichess MSE |
| --- | --- | ---: | ---: | --- |
| 0 | 0.04890, 0.04531, 0.04433, 0.04464, 0.04468 | 0.04433 (3) | 81.93% | 0.0296 / 0.0546 |
| 0.1 | 0.04964, 0.04482, 0.04379, 0.04405, 0.04408 | 0.04379 (3) | 82.05% | 0.0293 / 0.0539 |
| 0.5 | 0.05319, 0.04612, 0.04328, 0.04316, 0.04311, 0.04320 | 0.04311 (5) | 82.04% | 0.0293 / 0.0528 |

Weight decay 0.5 is the best run so far, 2.8% below the no-decay 0.04433, and
the first run to keep improving past epoch 3. Its train-sample MSE (0.02693
at selection) is lower, not higher, so it is improving optimization, not just
restricting fit. The gain is mostly on Lichess rows. The run used all 6
epochs; the selected checkpoint is
`checkpoints/packed-20261007/factorizer-256-w0-decay0.3-wd0.5.pt`.
Diagnostic only, not strength evidence.

**Expanded packed dataset (October 8).** After the completed Lichess import,
`data/packed-20261008` packs 24,592,225 quiet rows into 24,240,278 unique
positions (7,064,195 self-play, 17,176,083 Lichess; 351,947 duplicates
dropped): 23,749,390 train and 490,888 validation rows, 2.0 GB. The split
uses the same seed and hashed per-game rule, so every `packed-20261007`
validation position is still in validation here; the new set adds Lichess
rows. Validation MSE on the two datasets is therefore not directly
comparable, but models can be compared on the shared rows.

The best setup (256/32, factorizer, `--lr-decay 0.3 --weight-decay 0.5`) on
`data/packed-20261008` selected epoch 5 with validation MSE 0.04304 on its
larger validation set (about 390 s per epoch). On the 358,370 validation rows
shared with `packed-20261007`, which are validation rows in both datasets
and in neither training split, it scores:

| Trained on | Shared-row MSE | Sign accuracy | Self-play / Lichess MSE |
| --- | ---: | ---: | --- |
| `packed-20261007` (17.25M train) | 0.04311 | 82.04% | 0.02930 / 0.05278 |
| `packed-20261008` (23.75M train) | 0.04096 | 82.54% | 0.02882 / 0.04945 |

The extra Lichess data lowers shared-row MSE by 5.0%, mostly on Lichess rows
(6.3%), with a small self-play gain (1.6%). The selected checkpoint is
`checkpoints/packed-20261008/factorizer-256-w0-decay0.3-wd0.5.pt`.
Diagnostic only, not strength evidence.

**Parity for packed candidates (October 8).** The held-out proof in
`training.nnue.parity` previously required each challenge parent to be in the
candidate's `.nnd` validation split. A packed candidate's data comes from
other sources, so for a `nnue-packed-dataset` manifest the proof
(`proof_method: packed-train-key-disjoint`) instead requires that neither a
selected continuation nor its parent is a packed training key. Challenge rows
that overlap training are excluded before the usual sha256-ordered selection
of 16, and the proof records the eligible and excluded counts and the packed
`zobrist.npy` and `train_index.npy` hashes. `verify_parity_report` checks
those inputs for packed proofs; `.nnd` proofs are verified exactly as before.
The other challenge checks (exclusion and label manifests, legal replay,
FEN and Zobrist agreement) are unchanged.

The Lichess evaluation database contains some challenge positions: for
`packed-20261008`, 17 continuations and 217 parents of the 7,781 challenge
rows are training positions, leaving 7,547 eligible. Any held-out challenge
metric for a model trained on Lichess data should exclude those rows.

The selected expanded-data checkpoint is exported to
`networks/packed-20261008/selected.nnue` (transformer and dense scale 0.0001,
output scale 100; the largest weight uses 27% of the int16 range). Release
CTest passed 22/22. `selected-parity.json` passes with all required coverage:
maximum quantization drift 0.061 runtime units (tolerance 1), integration and
transition checks passed, and the held-out proof verified.

**Gate result (October 9): rejected.** The unchanged four-stage gate
(`networks/packed-20261008/selected-gate.json`; 4 short games at depth 3,
20 long games at 500 ms/move, seed 0, 512-ply cap) rejected the candidate
because both long matches scored below 0.5:

| Slot | W / D / L | Score | Relative Elo (95% interval) |
| --- | --- | ---: | --- |
| short vs champion | 0 / 3 / 1 | 0.375 | −58 |
| short vs classical | 0 / 3 / 1 | 0.375 | −58 |
| long vs champion | 3 / 9 / 8 | 0.375 | −76 (−446 to +327) |
| long vs classical | 3 / 7 / 10 | 0.325 | −144 (−446 to +219) |

The candidate solved all 4 fixed probes, including the hanging-rook probe
that every earlier candidate missed. There were no crashes, illegal moves,
time forfeits, or evaluator fallbacks. Champion and classical are the same
classical engine and configuration, so the two long slots are repeated
evidence (6 unique opening clusters each), not 40 independent games. For
comparison, the previous candidate (`balanced-v2`, 66,587 training rows)
scored 0/4 in both short slots and 0 / 1 / 19 in both long slots. No
candidate is promoted; classical remains the default.

**Re-gate on the faster search (October 9).** After the Track A/B search
changes (`b8c6ca8`), parity was regenerated (`selected-parity-v2.json`,
passed; quantization drift 0.061) and the unchanged gate re-run
(`selected-gate-v2.json`): **rejected**. Short slots (depth 3) 2/2/0 each
(0.75); long slots (500 ms) 5/4/11 vs champion (0.35) and 6/5/9 vs classical
(0.425). All probes were solved, with no crashes, illegal moves, forfeits, or
fallbacks. A separate fixed-depth-5 match scored the candidate 24/10/6
(0.725) against classical. The network evaluates better at equal depth but
searches about 3× fewer nodes per second, so equal-time matches stay below
0.5. No candidate is promoted; classical remains the default.

**Faster NNUE inference: parity v3 and gate v3 (October 9).** After the
NNUE inference speed work, NNUE evaluation is about 10x faster and NNUE
search about 5.7x faster (see `docs/development-log.md`, "NNUE inference
speed"). `build-release/` was rebuilt from those sources and has engine
sha256 `5b7eef98…`. The weight format and the network are unchanged.

`selected-parity-v3.json` **passes** with all required coverage:

- Quantization drift is 0.061 runtime units (tolerance 1).
- Maximum integration drift is 1.5e-5 float and 0.499 integer (tolerances
  1 and 2). In v2 it was 3.0e-5 and 0.499.
- The transition check passes, including search-rebuild parity.
- The held-out proof verified 7,547 eligible rows.

`selected-gate-v3.json`, with unchanged settings (4 short games at depth
3, 20 long games at 500 ms/move, seed 0, 512-ply cap): **decision
`promote`**, with no rejection reasons.

| Slot | W / D / L | Score | Relative Elo (95% interval) |
| --- | --- | ---: | --- |
| short vs champion | 2 / 2 / 0 | 0.75 | +120 (−280 to +280) |
| short vs classical | 2 / 2 / 0 | 0.75 | +120 (−280 to +280) |
| long vs champion | 11 / 6 / 3 | 0.70 | +130 (−237 to +446) |
| long vs classical | 9 / 7 / 4 | 0.625 | +50 (−389 to +446) |

All 4 probes were solved. There were no crashes, illegal moves, time
forfeits, or evaluator fallbacks. Champion and classical are the same
engine, so the two long slots are repeated evidence (6 unique opening
clusters each), and the intervals are wide. The gate's decision is
`promote`, but this change does not switch the engine default. Making
`selected.nnue` the default is a separate decision for the user.
Classical remained the default until October 10 (below).

**NNUE becomes the default: parity v4/v5, gate v4/v5, confirmation
(October 10).** `build-release/` was rebuilt from `0cbea60` (quiescence
fix; engine sha256 `cefb66ad…`, CTest 27/27), then re-checked with the same
commands and settings as v3:

| Report | Result |
| --- | --- |
| `selected-parity-v4.json` | passed; quantization drift 0.061 (tolerance 1), 7,547 held-out rows, transition and search-rebuild parity pass |
| `selected-gate-v4.json` | **promote**; short 1/1/2 and 1/1/2, long 12/5/3 (0.725, +144, −219 to +446) and 17/3/0 (0.925, +338, −71 to +446) |
| `confirm-v4-nnue-vs-classical.json` | NNUE vs classical, 100 games, 500 ms/move, `--depth 99`, 30 paired openings (`tools/search_ab_openings.epd`), seed 0: **70/18/12, 0.79**, +235 (+38 to +714) |

The short slots fell from 2/2/0 to 1/1/2. The gate applies its 0.5
threshold only to the long slots, so this does not block promotion, but it
is recorded here. All probes were solved, and no run had crashes, illegal
moves, time forfeits, or evaluator fallbacks.

The user then made the network the default. `chess_engine` now loads
`CHESS_DEFAULT_NNUE_FILE` (a CMake cache variable, by default this
directory's `selected.nnue`) at startup; see `docs/development-log.md`, "NNUE default
(October 10)". Harnesses no longer rely on an unset `NNUEFile` meaning
classical: `training.uci_activation.classical_option` sends an empty
`NNUEFile` to any engine that declares the option, and `training.match`,
`training.strength_gate`, `training.nnue.diagnostics`,
`training.nnue.loss_replay`, self-play, and `generate_positions` use it (or
the equivalent raw command). Scoring and gate rules are unchanged, but the
code hashes recorded for `match.py` and `strength_gate.py` differ from v4.

On the default binary (engine sha256 `383db88d…`), depth-7 search output
matches `cefb66ad…` exactly for both evaluators on 13 positions, and:

| Report | Result |
| --- | --- |
| `selected-parity-v5.json` | passed; same drift and held-out coverage as v4 |
| `selected-gate-v5.json` | **promote**; short 1/1/2 and 1/1/2, long 13/2/5 (0.70, +130, −237 to +446) and 15/4/1 (0.85, +245, −124 to +446); every game confirmed NNUE vs classical |

`selected.nnue` from `packed-20261008` is the promoted network. Without
`--champion`, the gate still uses classical for both opponent slots; to gate
a future candidate against this network, pass it with `--champion` and
`--champion-manifest`.

**Single-change candidates (October 11): both rejected.** Two variants of
the promoted recipe (256/32, factorizer, `--lr-decay 0.3`,
`--weight-decay 0.5`, `data/packed-20261008`) were trained, exported with
the same scales, and matched against `selected.nnue`. Both sides ran the
same binary (`fb9afc2` search code). Each match was 200 games at 100
ms/move with 30 paired openings, seed 0. A candidate needed a score of
0.55, or 0.52 plus a confirming second match.

| Candidate | Change | Selected epoch, validation MSE | W / D / L | Score |
| --- | --- | --- | --- | ---: |
| `c1` | `--result-weight 0.25` | 5, 0.04451 (teacher-only, worse by construction) | 58 / 82 / 60 | 0.495 |
| `c2` | `--weight-decay 1.0`, 8 epochs | 7, 0.04278 (champion 0.04304) | 49 / 91 / 60 | 0.4725 |

No match had crashes, illegal moves, forfeits, or evaluator fallbacks.
`c2`'s 0.6% lower validation MSE did not carry over to play, and the
result blend did not help at this data size. No parity, gate, or promotion
followed. Artifacts are in `checkpoints/packed-20261011/` and
`networks/packed-20261011/`. Further network gains likely need more or
better-labelled data, or a larger architecture, rather than tuning on this
dataset.

**NNUE self-play data (October 13–14): A-256 gate promote.** Self-play with
`--engine-nnue-file networks/packed-20261008/selected.nnue --nodes 5000
--teacher-depth 13 --seed 1` (380 shards; the first 72 used
`--teacher-timeout 30`, the rest 300 after a deterministic teacher timeout)
gave 2,864,622 quiet positions in `data/positions-20261013/quiet/selfplay-nnue`.
`data/packed-20261013` packs them first, then the `packed-20261008` inputs
(seed 0, validation fraction 0.02): 27,046,974 unique rows, 549,207
validation. Both candidates used the champion recipe (`--factorizer
--lr-decay 0.3 --weight-decay 0.5 --patience 2 --epochs 6 --seed 0`) and the
champion export scales.

| Candidate | Selected epoch | MSE on 490,774 rows shared with `packed-20261008` validation (self-play / Lichess) | vs `selected.nnue`, 200 games, 8+0.08 |
| --- | --- | --- | ---: |
| champion | 5 | 0.04304 (0.02881 / 0.04915) | — |
| `A-256` 256/32 | 6 | 0.04304 (0.02790 / 0.04955) | 58 / 112 / 30, 0.570 |
| `B-512` 512/32 | 5 | 0.04138 (0.02759 / 0.04731) | 53 / 92 / 55, 0.495 |

The shared rows contain none of the new self-play, so they do not measure
what A learned from it. B's better MSE does not offset its ~41% lower NPS
at this time control. `A-256-parity.json` passes (drift 0.0738, 7,537
held-out rows) and `A-256-gate.json` (with `--champion`) returned
**promote**: short 0/3/1 and 1/1/2, long 7/9/4 vs champion (0.575) and
13/4/3 vs classical (0.75). Artifacts: `checkpoints/packed-20261013/`,
`networks/packed-20261013/`, `build-net-oct13/`.

## SPRT early stopping in `training.match` (October 15, R4)

`training.match --sprt ELO0,ELO1` stops a match as soon as a sequential
probability ratio test decides between H0 (A is `ELO0` stronger than B) and H1
(`ELO1`). Bounds are logistic Elo; write a negative bound as `--sprt=-2,2`.
`--sprt-alpha` and `--sprt-beta` default to 0.05, giving Wald bounds
A = ln(beta/(1-alpha)) = -2.944 and B = ln((1-beta)/alpha) = +2.944. After each
game (each completed pair with `--paired-openings`) the harness computes the
LLR and stops at LLR >= B (H1) or LLR <= A (H0). `--games` is the cap; reaching
it reports `inconclusive`. Without `--sprt` nothing changes.

- With `--paired-openings` the model is pentanomial on game pairs (A's pair
  score 0, 0.5, 1, 1.5 or 2); otherwise it is trinomial (W/D/L).
- The LLR is the generalized SPRT used by fishtest (`stat_util.LLR_logistic`):
  `N * sum_i pdf_i * (ln p1_i - ln p0_i)`, where `p_j` is the maximum-likelihood
  reweighting of the empirical distribution with mean `logistic(elo_j)` and zero
  counts are regularized to 1e-3. See `sprt_llr` in `training/match.py`.
- `summary["sprt"]` records elo0, elo1, alpha, beta, model, llr, lower_bound,
  upper_bound, outcome (`H0`/`H1`/`inconclusive`), counts, games_used and
  pairs_used (null for trinomial); the config records the bounds. Stopping
  happens between games, so engines exit cleanly and the PGN and JSON are
  written as usual with only the games played.

Recommended settings, both at `--tc 8+0.08` with `--paired-openings`:

| Test | Bounds | Cap |
| --- | --- | --- |
| Search A/B | `--sprt 0,5` | `--games 2000` |
| Network screen | `--sprt 0,10` | `--games 1000` |

Reaching H1 supports "A is at least about `ELO0` better"; it is a
sequential-test result, not a rating. An `inconclusive` cap means the
difference is probably smaller than the upper bound.

### Concurrent games (`--concurrency N`, October 22)

`training.match --concurrency N` (default 1) plays N games at once on worker
threads, each with its own pair of engine processes; `--threads` still sets
engine threads. `training.strength_gate --concurrency N` passes it to every
match stage.

- Openings, colours and seeds are assigned by game index up front, so game i
  is the same game at any N, and paired openings stay paired. Results are
  recorded in the JSON and PGN in game-index order.
- SPRT is checked on the contiguous prefix of finished games, in index order,
  after each game (each pair with `--paired-openings`), so it stops at the same
  game count as a sequential run with the same results. Games still running
  are then killed, and they and any later finished games are discarded;
  `games_used` is unchanged in meaning.
- Engine processes of unfinished games are killed on a stop, an exception, or
  Ctrl-C. Crashes, illegal moves, forfeits and fallbacks are recorded per game
  as before.
- With N = 1 the output is unchanged. With N > 1 the match config records
  `concurrency` (the gate config too).
- Clocks are still measured per engine move, so CPU contention shows up as
  lost time. Keep N × `--threads` at or below the performance cores: N = 3–4 on
  the M1 (4 performance + 4 much slower efficiency cores). Results at higher N
  are not comparable with sequential time-control results.

## Output buckets (v2 network format, October 20)

Output buckets (layer stacks by material) replicate the dense stack per
material bucket. The HalfKP transformer and accumulator (256 or 512 wide) are
shared. Each bucket has its own `linear1`, `linear1_bias`, `linear2`,
`linear2_bias`, `output` and output bias, and a position is evaluated only
through its bucket's stack:

```text
bucket = min(N - 1, (popcount(occupied) - 1) * N // 32)
```

With `N = 8` this is `(popcount(occupied) - 1) // 4`: the start position (32
pieces) uses bucket 7, and positions with 4 or fewer pieces use bucket 0.
`popcount(occupied) - 2` is the non-king piece count, which is also the
HalfKP feature count of either perspective. The C++ accumulator stores it
per snapshot (a popcount of the occupancy on each update), with no
allocation in search. At 256/32 one stack is about 17.5k int16 weights (35 KB), so 8
stacks add about 245 KB to the 42 MB network. Each evaluation still runs a single stack, so engine
cost per evaluation does not change. Training computes every stack and keeps
one per row, so the dense layers cost N times more there.

**Format.** v2 uses the v1 header with version `2` and the bucket count
(2 to 8) in the u16 at byte offset 26, which is reserved in v1. The payload
order is unchanged. Each dense tensor holds N copies, bucket-major, and the
output bias is N values. A one-bucket network is always written as v1, and
v1 files load exactly as before (C++ and `training.nnue.format`). Both the
float path and the integer path (int32 accumulator, exact integer first
layer) select the bucket's stack. Integer `linear1` columns and the transposed
`linear2` are stored per bucket; the modular first-layer form is used only
when every bucket passes its bound (else the chunked path). For v1 networks
search output is unchanged (golden `search_equivalence`).

**Training.** `train_packed --output-buckets N` (default 1) computes each
row's bucket from the packed `board` column (`packed.output_buckets`) and
routes the row through that stack (`NnueModel(output_buckets=N)`,
`forward_bags(..., buckets)`). For N > 1 the config records `output_buckets`
and `output_bucket_formula`. For N = 1 nothing is added: the model, config,
checkpoint weights, metrics and exported network are byte-identical to
before. A tiny 64/16 factorizer run gave the same state-dict, validation
history and `.nnue` SHA-256 as the pre-change code. The factorizer,
tied perspectives, weight decay, LR decay and the result blend all work
unchanged. Only `train_packed` exposes the option. The `.nnd` trainer
(`training.nnue.train`) and the legacy `audit` gradient probe stay
single-bucket.

**Export and parity.** `training.nnue.export` writes v2 when the checkpoint's
config has `output_buckets > 1`, and v1 otherwise. A v2 manifest records
`format.version: 2`, `architecture.output_buckets`, and
`architecture.output_bucket_formula`. `architecture.layers` describes one
bucket's stack. v1 manifests do not have these keys, and
`verify_network_manifest` checks them against the file. `training.nnue.parity`
evaluates the payload through the position's bucket and passes the bucket
count to the checkpoint model. The report's `candidate.architecture` gains
`output_buckets` for v2 only. Both C++ helpers accept v2 and emit a
`metadata output_buckets` record, which parity checks against the payload.
Helpers built before this change cannot load v2. Otherwise, a v2 candidate
passes parity exactly as a v1 one does.
`training/tests/test_output_buckets.py` smoke-trains a 64/16 network with 8
buckets on a fixture, exports it, and checks the C++ helpers and full
`run_parity` (status `passed`, required coverage satisfied).

To train, export, and check parity for a bucketed 256/32 network on
`data/packed-20261020` with the champion recipe, run the following from one
Release build of current sources:

```sh
training/.venv/bin/python -m training.nnue.train_packed data/packed-20261020 \
  checkpoints/packed-20261020/F-256-b8.pt --epochs 6 --patience 2 \
  --accumulator-size 256 --hidden-size 32 --factorizer --lr-decay 0.3 \
  --weight-decay 0.5 --seed 0 --output-buckets 8

training/.venv/bin/python -m training.nnue.export \
  checkpoints/packed-20261020/F-256-b8.pt \
  networks/packed-20261020/F-256-b8.nnue networks/packed-20261020/F-256-b8.manifest.json \
  --transformer-scale 0.0001 --dense-scale 0.0001 --output-scale 100

cmake -S . -B build-buckets -DCMAKE_BUILD_TYPE=Release \
  -DCHESS_DEFAULT_NNUE_FILE="$PWD/networks/packed-20261018/E-256.nnue"
cmake --build build-buckets -j 2
ctest --test-dir build-buckets --output-on-failure

training/.venv/bin/python -m training.nnue.parity \
  checkpoints/packed-20261020/F-256-b8.pt \
  networks/packed-20261020/F-256-b8.nnue networks/packed-20261020/F-256-b8.manifest.json \
  build-buckets/nnue_export_integration_test build-buckets/nnue_transition_test \
  networks/packed-20261020/F-256-b8-parity.json \
  --heldout-labels data/nnue-continuations/challenge-descendants.labeled.jsonl \
  --engine build-buckets/chess_engine
```

A bucketed candidate is still experimental. It needs the SPRT screen against
the champion and the gate with `--champion-sprt 0,10`, like any other
network.

## SPSA search tuning (`training.spsa`, October 27)

The search constants live in one registry, `CHESS_SEARCH_PARAMS` in
`include/search/search_params.hpp` (name, default, min, max, SPSA `c_end`,
`r_end`). The default build compiles them as constants (search output is
bit-identical to the hard-coded version). A tuning build,
`cmake -DCHESS_SEARCH_TUNE=ON`, lists each as a UCI `spin` option, applies
`setoption` values at the next `go` (never mid-search, so Lazy SMP threads
share one set), and answers the non-standard `tuneparams` command with the
parameter list as one JSON line.

`training.spsa` runs Fishtest-style SPSA (alpha 0.602, gamma 0.101,
A = 0.1 * iterations, per-parameter `c_end`/`r_end`): each iteration plays
`--pairs-per-iteration` paired-opening game pairs (`tools/search_ab_openings.epd`)
between theta+c*delta and theta-c*delta through `training.match.run_game`
and `play_schedule` (`--concurrency`, `--tc`, `--nnue-file`/`--nnue-manifest`;
without `--nnue-file` both engines play classical). `--state` is rewritten
after every iteration and resumes a run; `--output` holds the rounded values;
`--only A,B` tunes a subset; `--emit-cpp FILE` prints registry lines for the
tuned values. Tuned values are only a candidate: verify them with an SPRT
match on a default build before changing the registry defaults.

```sh
cmake -S . -B build-tune -DCMAKE_BUILD_TYPE=Release -DCHESS_SEARCH_TUNE=ON
cmake --build build-tune -j 2
python -m training.spsa --engine build-tune/chess_engine \
  --nnue-file networks/packed-20261020/F-256-b8.nnue \
  --iterations 3000 --pairs-per-iteration 3 --tc 5+0.05 --concurrency 3 \
  --state spsa-state.json --output spsa-out.json
python -m training.spsa --emit-cpp spsa-out.json
```

## Stockfish binpack import (October 27)

Training data: Stockfish developers, official-stockfish/master-binpacks on
Hugging Face, ODbL 1.0
(<https://huggingface.co/datasets/official-stockfish/master-binpacks>). A
dataset built from it is a derived database under the ODbL; its manifest
carries the attribution, and it stays under `data/` (untracked).

`training.import_binpack` turns a Stockfish `.binpack` file (a byte prefix is
fine) into a packed dataset that `training.nnue.train_packed` reads
unchanged. Decoding runs in the C++ helper `binpack_convert`
(`tools/binpack/`, standard library only, built by the default CMake
targets). Every position and move is rebuilt with the engine's `Position`
and legal move generation; a move that is not legal marks the chunk corrupt.

**Sources.** The reader is a clean-room implementation written from the
format description in nodchip/Stockfish `docs/binpack.md` and the
MIT-licensed reference implementation by Tomasz Sobczyk,
<https://github.com/Sopel97/nnue_data_compress> (`compress_file.cpp`,
`chess/Position.h`, `chess/Chess.h`), whose structure it follows. No code
from Stockfish, nnue-pytorch, the `sfbinpack` crate, or other GPL readers
was read or used.

**Format notes.** The file is a sequence of independent chunks (`BINP`,
little-endian u32 size, payload). A payload holds chains: a 32-byte stem
(24-byte compressed position, 16-bit move, score, ply plus result, rule-50
counter; big endian), a u16 ply count, then per ply a move coded as a piece
index and a destination index (each in the minimum number of bits) and a
4-bit variable-length score delta. En-passant squares count only when a
legal en-passant capture exists, which is also how they enter the Zobrist
key here. A truncated final chunk (the end of a prefix download) is skipped
with a stderr note.

**Filters** (flags, defaults in brackets; order: filters, sampling, dedupe):

- side to move in check is dropped [on; `--keep-in-check`];
- the recorded move is a capture, en passant included [on;
  `--keep-capture-moves`]. The binpack move is the move the generator played
  (with `pv2` data occasionally the second PV), standing in for the
  `training.filter_quiet` best move;
- game ply below `--min-ply` [16: UHO book positions end at ply 16];
- `|score|` above `--max-abs-score` internal units [10000: drops mates and
  the 32002 "no score" value];
- seeded sampling `--sample-rate p --seed s` [1.0]. The data is ordered in
  long game chains, so sample across the file rather than taking a prefix;
  `--max-positions` then stops the run;
- Zobrist dedupe, first occurrence in file order, and `--exclude-packed DIR
  ...` drops positions already in other packed datasets (cross-source
  dedupe).

**Labels.** Scores are Stockfish internal units from the side to move:
`score_cp = internal * 100 / 328` (`--internal-per-pawn`), then
`target = tanh(score_cp / 800)` as in `training.teacher`. The game result is
stored from the side to move and goes to the `result` column as is. Rows use
source 5. Why 328: Stockfish's `NormalizeToPawnValue` was 328 in 2023
until commit a901474b (January 2024, 328 to 345); it makes 100 cp a 50% win
chance, the convention of our Stockfish teacher labels. It is
not the conversion in force when this data was made (the dataset is tagged
Stockfish 14, 2021; then UCI cp were `internal * 100 / 208`, `PawnValueEg`,
and commit ad2aa8c0 of November 2022 reports a 50% win chance at 115 cp in
June 2021, about 239 internal). Measured on the data itself, the win rate
crosses 50% at about 285 internal units in the first chunk and 301 in a
chunk at 2.5 GiB, so 328 is the closest of the published constants.

**Split.** Binpacks carry no game id. A game is a run of chains whose ply
keeps increasing and whose result from White's side stays the same; its id
is the file offset of its first stem (in the first chunk every game starts at
ply 16, and most stems join the previous game after a gap of 1-5 plies). A game
goes to validation when `blake2b(seed, "<file stem>:<offset>")` falls below
`--validation-fraction`, so a game never spans both splits.

**Provenance.** `packed.manifest.json` has the usual columns, hashes, and
records, a `shards` entry for the input (path, SHA-256, size, byte range),
and `binpack_provenance`: attribution, license, format sources, converter
binary and source hashes, the converter's counts, and label statistics. The
publish step is shared with `training.nnue.packed` (`publish_packed`).

```sh
cmake --build build-binpack -j 2 --target binpack_convert
BINPACK_CONVERT=build-binpack/binpack_convert training/.venv/bin/python \
  -m training.import_binpack data/stockfish-binpacks/nodes5000pv2_UHO.head5g.binpack \
  data/packed-binpack-20261027 --sample-rate 0.14 --seed 0 --max-positions 200000000
```

**Fixture results (first 2 MiB).** One complete chunk (the second is
truncated and skipped): 10,056 chains, about 3,704 games, 385,000 positions.
All 385,000 positions and moves were cross-checked with python-chess
(valid positions, legal moves, every chain step reproduces the next
position, Zobrist keys equal `sample_positions.zobrist_key`). Defaults kept
281,629 (dropped: 64,382 capture moves, 35,466 in check, 3,523 duplicates,
none for ply or score). Results: 73,390 wins, 135,142 draws, 73,097 losses;
internal score percentiles 1/50/99 = -2048/0/2096. Decoding runs at about
1.2-1.5M positions/s on one M1 core (about 25 minutes for the 5 GiB prefix's
roughly 2 billion positions).

`training/tests/test_import_binpack.py` builds binpacks by hand (no network)
and checks rows, labels, filters, dedupe, truncation, and corrupt chunks; with
`BINPACK_FIXTURE=<prefix file>` it also cross-checks real data against
python-chess. `tests/binpack/binpack_test.cpp` (CTest `binpack`) checks the
bit reader, sign folding, castling, en passant, and promotions on
hand-encoded chains.

## Apple GPU training (`--device`, October 27)

`training.nnue.train_packed --device {cpu,mps,auto}` selects where training
runs. The default `cpu` is bit-for-bit unchanged: same config (no `device`
key), weights, optimizer state, and history as before. `auto` picks `mps`
when it is available. Off the CPU:

- the config records `"device": "mps"`, so a checkpoint resumes only on the
  device it was trained on;
- initial weights still come from the CPU generator, so every device starts
  from the same network;
- AdamW/Adam use the fused kernel (30 ms to 13 ms per step on mps);
- checkpoints hold CPU tensors, so export, parity, and the gate load them
  unchanged;
- deterministic algorithms are off, because the mps `embedding_bag` backward
  (`scatter_reduce`) has no deterministic kernel. Two mps runs with the same
  seed differ by at most 4e-7 in any weight and by about 1e-9 in validation
  MSE.

No op falls back to the CPU, and `PYTORCH_ENABLE_MPS_FALLBACK` is not needed.
On every device a thread pool (`--loader-threads`, default 16) gathers each
batch's rows from the memory-mapped columns. A prefetch thread builds the
HalfKP bags while the previous batch trains. Neither changes results.

**Profile (256/32, 8 buckets, factorizer).** The old loop gathered rows with
one thread. On a board file that is not in the page cache, that gather took
382 ms of a 450 ms CPU step at batch 4096, so one thread reads only about
10k rows/s. A 200M-row dataset (12.8 GB of boards) never fits in the page
cache on a 16 GB machine. With 16 threads, cold gathers reach 110-170k
rows/s. On mps at batch 16384, compute takes 37 ms forward, 54 ms backward
(mostly `embedding_bag`, which beat gather plus `index_add` by 6x and a
padded gather by 14x), and 13 ms for the step. Loading is fully hidden
behind it.

| rows/s (train steps only) | batch 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|
| cpu, old loop, cached | 54,262 | | 80,173 | |
| cpu, new loop, cached | 56,360 | 73,246 | 84,162 | 83,751 |
| mps, old loop + `.to(mps)`, cached | 68,770 | | 120,269 | |
| mps, new loop, cached | 102,716 | 130,371 | 150,555 | 163,533 |
| cpu old / new, cold pages | 10,694 / 47,859 | | | |
| mps old / new, cold pages | | | 22,204 / 146,347 | |

Batch 65536 also runs but is slower (132k rows/s). Validation runs at about
84k rows/s, bound by the Python metrics.

**Quality.** These runs used a 4M-row random subset of `packed-20261018`
(3.92M train, 81k validation), 2 epochs, the F-256-b8 recipe, and seed 0:

| run | epoch 1 val MSE | epoch 2 val MSE | s/epoch |
|---|---|---|---|
| cpu, batch 4096 | 0.05576 | 0.05026 | 75 |
| mps, batch 4096 | 0.05579 | 0.05037 | 42 |
| mps, batch 16384, lr 0.001 | 0.06021 | 0.05567 | 29 |
| mps, batch 16384, lr 0.002 | 0.05688 | 0.05125 | 28 |
| mps, batch 16384, lr 0.004 | 0.06395 | 0.05061 | 28 |

At the same batch size, cpu and mps agree to about 1e-4. Larger batches take
fewer steps per epoch, so on a small dataset they need a higher learning
rate. A 256/32 b8 network trained on mps exports in the unchanged v2 format
and passes `training.nnue.parity`. `test_packed.py` checks the flag,
thread-count invariance on the CPU, and mps training, resume, export, and
C++ parity (skipped without mps).

```sh
training/.venv/bin/python -m training.nnue.train_packed data/packed-binpack-20261027 \
  checkpoints/packed-binpack-20261027/G-256-b8.pt --epochs 6 --patience 2 \
  --accumulator-size 256 --hidden-size 32 --factorizer --lr-decay 0.3 \
  --weight-decay 0.5 --seed 0 --output-buckets 8 \
  --device mps --batch-size 16384 --learning-rate 0.002
```

### G-256-b8 (October 27–28)

Trained with the command above on `data/packed-binpack-20261027` (185.6M
rows; validation MSE by epoch 0.01054, 0.00903, 0.00810, 0.00763, 0.00747,
0.00743). Export used `--transformer-scale 0.0001 --dense-scale 0.0001
--output-scale 100`; parity passed
(`networks/packed-binpack-20261027/G-256-b8-parity.json`). Screen vs
F-256-b8: 180/246/58 (0.626, H1 at 484). Gate with `--champion-sprt 0,10`:
**promote** (`G-256-b8-gate.json`; SPRT 125/179/60, 0.589, H1 at 364). The
user made it the default on October 28.

Attribution: data from the Stockfish developers
(`official-stockfish/master-binpacks`), ODbL 1.0.


## NNUE v3 (HalfKAv2_hm) training and export

Weight format v3 is specified in `docs/nnue-v3-format.md`: HalfKAv2_hm
features (32 king buckets with horizontal mirroring, both kings active,
22,528 features, layout id 2), one feature transformer shared by both
perspectives, a pairwise clipped-ReLU product, and per-bucket int8 dense
stacks (`fc0` L to 16 with a skip output, squared and clipped activations,
`fc1` 30 to 32, `fc2` 32 to 1). v1/v2 networks, checkpoints, configs and
exports are unchanged. The Python half is:

- `training/nnue/features_v3.py`: `halfka_feature_indices(board)`, a
  per-position reference written from the spec, and `halfka_bags(boards)`,
  the vectorized version for packed `board` columns. It does one table
  lookup on `(king square, piece code, square)` per piece and builds about
  1.3-1.8M boards/s on one M1 thread (batch 16384), as fast as `halfkp_bags`.
- `training/nnue/model_v3.py`: `NnueModelV3` (`forward_bags` has the same
  signature as `NnueModel`), output buckets, the optional training-only
  factorizer (704 rows, folded into every king bucket at export), and
  `clamp_weights()`, which the trainer calls after every optimizer step (FT
  weights, bias and factorizer rows to [-2, 2]; dense weights to
  [-127/64, 127/64]). The FT bias starts at 0.5 and the FT weights at
  U(-0.01, 0.01), so both halves of every pairwise product start inside the
  clipped range.
- `train_packed --architecture halfka_v3` (default `halfkp`, unchanged).
  The config records `"architecture": "halfka_v3"`, `feature_count` 22528
  and `hidden_size` 32 (the `fc1` width; other values are rejected).
  `--accumulator-size` accepts 1024 for v3 (the Python API takes any even
  width from 16 to 1024). Loader threads, prefetch, `--device mps`, resume,
  output buckets and the factorizer work as for v2.
- `training/nnue/format_v3.py`: quantization (round half away from zero;
  int8 values clamped to [-127, 127]), the per-column int16 accumulator bound
  `|bias| + sum of the 32 largest |weight|` <= 32767 (export refuses a
  network that fails it), the v3 writer and validating reader (CRC32 like
  v1/v2), and `random_network`/`write_random_v3` for parity tests.
- `training.nnue.export` writes v3 for a `halfka_v3` checkpoint. Its scales
  are fixed, so pass only `--output-scale`. The manifest has
  `format.version: 3`, `quantization_bits` 16/8, `feature_layout_id: 2`, the
  v3 payload order, and `architecture.feature_set: HalfKAv2_hm`,
  `layers: [L, 16, 30, 32, 1]`, `output_buckets` and the bucket formula
  (always, even for one bucket). `verify_network_manifest` accepts v3.
- `training/nnue/v3_reference.py`: the exact integer evaluator of spec
  section 5 (NumPy int32/int64, batched), returning `out` and the float32
  `runtime`. `python -m training.nnue.v3_reference eval NETWORK FENS` prints
  the same `out<TAB>runtime` lines as the C++ `nnue_v3_eval` helper, and
  `... random NETWORK SEED L N` writes a random valid network.
- `training/nnue/parity_v3.py`: `run_v3_parity(helper, network)` evaluates
  3,000 positions (the predefined parity set plus seeded games that prefer
  king moves, with at least 20 king moves and 20 d/e-file mirror crossings
  per color) with the C++ helper and requires every `out` to equal the
  reference exactly. With `--checkpoint CKPT --dataset DIR` it also reports
  float model vs integer file differences in runtime units.

The float model scales the pairwise product by 127/128, like the squared
term, because the integer `(a * b) >> 7` at scale 127 represents
`a * b * 127/128`. `training/tests/test_v3.py` checks the features against
the reference (every king square for both colors, mirror and color-flip
invariance), the model against a straight-line float64 version of the spec,
clamping, the exact factorizer fold, the file layout, the integer reference
against a pure-Python scalar version, export round trips, the overflow
refusal, mps training, and the parity hook with a Python stand-in helper.
The C++ comparison runs only with `NNUE_V3_EVAL=<build>/nnue_v3_eval`
(optionally `NNUE_V3_NETWORK=<trained .nnue>`).

**Sanity run (October 29).** `data/packed-binpack-20261027`, 4 epochs of
2.5M fresh rows each (10M rows), factorizer, weight decay 0.5, 8 buckets,
`--device mps --batch-size 16384 --learning-rate 0.002`, seed 0, validated on
the full 3.71M-row validation split:

| rows seen | v3 512 b8 val MSE | v2 256 b8 val MSE |
|---|---|---|
| 2.5M | 0.02004 | 0.01884 |
| 5M | 0.01789 | 0.01695 |
| 7.5M | 0.01608 | 0.01564 |
| 10M | 0.01473 | 0.01507 |

Both runs read about 30k rows/s, bound by cold random reads of the 11.9 GB
board file. With batches already in memory, a train step runs at 172k rows/s
for v2 256 b8, 91k rows/s for v3 512 b8, and 48k rows/s for v3 1024 b8.
On 100,000 validation rows, the exported network differs from its float
model by 1.90 runtime units on average (p99 5.8, max 10.6), while the mean
|score| is 18.6. Most of that difference comes from rounding the small `fc0`
weights to steps of 1/64, not from the integer arithmetic: the dequantized
float model and the integer path differ by only 0.60. After 10M rows the `fc0`
weights average 0.015 in absolute value, and 96% of them quantize to -2..2
(31% to zero). Without weight decay the same run reached 0.01432 val MSE.
Its `fc0` weights are a little larger (81% within -2..2), and the export
differs from the float model by 1.66 on average (max 7.4). So weight decay is
not the cause. This early-training error is large next to v2, whose int16
export is practically exact. Whether it shrinks once the network is fully
trained still has to be measured. If it does not, the options are
quantization-aware fine-tuning or a finer `fc0` weight scale (a format
change).

The format's dense biases are limited to |b| <= 2^28 (as the C++ loader
requires), and the reader repeats every loader check (int8 in [-127, 127],
exact scales, zero reserved bytes, the accumulator bound). Against the C++
`nnue_v3_eval` helper, `parity_v3` found 3,000/3,000 identical `out` values
and identical runtimes on a C++-written random network (L = 32, N = 8), on
Python-written random networks, and on this sanity-run network.

To train the full network:

```sh
training/.venv/bin/python -m training.nnue.train_packed data/packed-binpack-20261027 \
  checkpoints/packed-binpack-20261027/H-512-v3.pt --architecture halfka_v3 \
  --accumulator-size 512 --output-buckets 8 --factorizer --epochs 6 --patience 2 \
  --lr-decay 0.3 --weight-decay 0.5 --seed 0 \
  --device mps --batch-size 16384 --learning-rate 0.002

training/.venv/bin/python -m training.nnue.export \
  checkpoints/packed-binpack-20261027/H-512-v3.pt \
  networks/packed-binpack-20261027/H-512-v3.nnue \
  networks/packed-binpack-20261027/H-512-v3.manifest.json --output-scale 100

NNUE_V3_EVAL=build-v3/nnue_v3_eval training/.venv/bin/python -m training.nnue.parity_v3 \
  networks/packed-binpack-20261027/H-512-v3.nnue \
  --checkpoint checkpoints/packed-binpack-20261027/H-512-v3.pt \
  --dataset data/packed-binpack-20261027 --report networks/packed-binpack-20261027/H-512-v3-parity.json
```

**Quantization-aware fine-tuning (October 29).** `--init-checkpoint PATH`
starts a run from an existing checkpoint's weights (architecture, feature
count, widths and output buckets must match; the optimizer starts fresh; the
config records `init_checkpoint_sha256`). `--quantization-aware`
(`halfka_v3` only) trains through `NnueModelV3`'s quantized forward, which
computes the spec's section 5 integer inference exactly on the weights the
exporter would write. Rounding and flooring use straight-through estimators
(forward value is the exact integer, backward is the identity), and clamps
keep their normal gradient. All values are integer-valued float32 at their
integer scales, so sums are exact on CPU and mps. On mps, an extra float32
splitting step reproduces the exporter's float64 rounding. Validation
metrics are therefore those of the exported integer network. A factorizer in
the initial checkpoint is folded into the transformer (`--factorizer` is
rejected with `--quantization-aware`). The config then records
`"quantization_aware": true` and `"factorizer_folded": true`, and the
transformer clamp widens to the folded range [-4, 4]. Export is unchanged,
and `parity_v3 --checkpoint` compares the quantized forward for such
checkpoints (`"forward": "quantized"`, difference about 0). On 20,000
validation rows, H-512-v3 scores float MSE 0.00710 and quantized-forward MSE
0.01283, identical to its exported file (0 `out` mismatches on CPU and mps).
An mps step at batch 16384 takes about the same time as a normal
factorizer step (0.19 s vs 0.18 s). Command:

```sh
training/.venv/bin/python -m training.nnue.train_packed data/packed-binpack-20261027 \
  checkpoints/packed-binpack-20261027/H-512-v3-qat.pt --architecture halfka_v3 \
  --accumulator-size 512 --output-buckets 8 \
  --init-checkpoint checkpoints/packed-binpack-20261027/H-512-v3.pt --quantization-aware \
  --epochs 3 --patience 1 --lr-decay 0.3 --weight-decay 0.5 --seed 0 \
  --device mps --batch-size 16384 --learning-rate 0.0005
```

A v3 network is experimental until it passes the C++ parity check and the
strength gate with `--champion-sprt 0,10`.

**Gating a v3 candidate (October 30).** `training.strength_gate` reads the
candidate's header version. For a v3 file, `--parity` must be a gate-grade
`parity_v3` report and the v1/v2 `--integration-binary`/`--transition-binary`
are not needed (they stay required for v1/v2, whose gate behaviour is
unchanged); `--v3-helper` optionally pins the `nnue_v3_eval` binary. Write the
report with `--manifest` (and `--engine`, the engine the gate will run):

```sh
training/.venv/bin/python -m training.nnue.parity_v3 NETWORK.nnue \
  --helper build-v3-oct29/nnue_v3_eval --checkpoint CKPT.pt \
  --dataset data/packed-binpack-20261027 --rows 100000 \
  --manifest NETWORK.manifest.json --engine build-v3-oct29/match/engine-v3 \
  --report NETWORK-parity.json
```

The report (`kind` `nnue-v3-candidate-parity`, version 1) carries a canonical
`report_sha256`, the network/checkpoint/manifest identities, the header
facts, the parity result and coverage, the float-vs-integer block, the
dataset manifest identity, the helper's sha256 and build (`nnue_v3_eval
--build-info` prints build type, build identity and runtime sources in the
v1/v2 helper TSV schema), the engine's activation of the network, and hashes
of the v3 Python code. `verify_v3_parity_report` rejects a wrong schema or
digest, a failed report, any `out` mismatch, fewer than 3,000 positions or
missing king-move/mirror coverage, stale identities, a non-v3 network or
header facts that differ from the file or manifest, rows not from the
candidate's dataset or fewer than 10,000 of them, a forward that does not
match the checkpoint's `quantization_aware` flag, a quantization-aware
checkpoint whose quantized forward differs from the file by more than 1e-3
runtime units (one `out` step is 0.0123 at output scale 100; the measured
residual is float rounding, about 1e-5), a plain checkpoint whose mean
float-vs-integer difference exceeds 2 runtime units (the v1/v2 per-position
integer tolerance), a helper built from other C++ runtime sources than the
current tree, a non-optimized build, and an engine that is not byte-identical
to the tested one, did not load the network, or reports a different build
identity than the helper. `networks/packed-binpack-20261027/gate-v3.sh` gates
H-512-v3-qat this way against G-256-b8.

## Compact packed datasets (October 30)

A version-1 packed dataset stores about 88 bytes per row: the 64-byte
`board`, the 4-byte `target`, the 8-byte `zobrist`, four 1-byte columns and
an 8-byte `train_index`/`validation_index` entry. The 1.86 billion positions
of the 5 GiB binpack prefix would need about 150 GB. Training on more data
than the page cache holds is bound by random reads of `board.npy`.

`training/nnue/compact.py` defines a compact layout (manifest
`manifest_version: 2`, `layout: compact-v1`). It is one file, `rows.npy`
(N x 28 uint8), at **28 bytes per row** in total:

| bytes | field | contents |
|---|---|---|
| 0-7 | occupancy | uint64 bitboard, bit s = square s (a1 = 0), little endian |
| 8-23 | pieces | piece codes 1-12 (the `board` codes) of the occupied squares in ascending square order, two per byte, low nibble first; unused nibbles are 0. At most 32 pieces: a legal position from the standard start cannot have more, and the encoder and validator reject such rows |
| 24-25 | target | int16 `round(target * 32767)`, half away from zero; decoded as `float32(q / 32767)` |
| 26 | flags | bit 0 side to move (1 = white); bits 1-2 result (0 unknown, 1 loss, 2 draw, 3 win, side to move); bits 3-4 phase; bits 5-7 zero |
| 27 | source | source id (0-255) |

What each column is for, and why some are not stored:

- **board, side to move**: the features. Decoding gives back the exact
  64-byte `board` and `side_to_move` columns.
- **target**: the training label. The step is 1/32767, so the largest error
  is 1/65534 (1.5e-5). That is 0.012 cp at 0 and 6 cp at the 10000-internal
  score cap (`cp = 800 atanh(t)`). Its contribution to MSE is at most
  2.3e-10, against validation MSEs of about 0.007. The C++ writer and the
  Python encoder round the same float32 target the same way.
- **result** (2 bits): used by `--result-weight` and `train_with_result`.
- **phase** (2 bits) and **source** (1 byte): the validation metric groups.
  Phase depends on the game ply, which the board does not carry.
- **zobrist: not stored.** Keys are needed only at build time (dedupe) and
  for the parity held-out proof. For a compact candidate the proof
  (`proof_method: packed-train-board-disjoint`) scans the train rows. It
  excludes any challenge position or parent whose board and side to move
  equal a train row's. Equal keys imply equal boards, so this check is at
  least as strict as the key check; it ignores castling and en-passant
  rights. The report records the `rows.npy` hash, and `verify_parity_report`
  checks it. A compact dataset cannot be an `--exclude-packed` source.
- **split indices: not stored.** Train rows come first and validation rows
  last, so the split is the two ranges in `records`. Validation rows keep the
  source order. Train rows are either in source order or pre-shuffled (the
  manifest's `train_order`, see "Pre-shuffled train rows" below). In an
  unshuffled conversion, compact train row `i` is v1 row `train_index[i]`,
  because a v1 dataset's index files are sorted.

**Compatibility.** Version-1 datasets load, train and verify exactly as
before:

- `PackedDataset` dispatches on `manifest_version`, and the v1 code paths
  are unchanged.
- A run on a v1 dataset with the new code gives the same weights, config,
  history and validation identity as the previous code. This was checked on
  a 2.19M-row binpack dataset, for halfkp b8 and for halfka_v3.
- The legacy `binpack_convert` output is byte-identical to the previous
  binary's.
- The version-1 reader rejects version 2, so older code cannot misread a
  compact dataset.

The manifest keeps the same structure: `kind`, `score_contract`, `config` and
`config_sha256`, `records`, `shards`, provenance, and a SHA-256 per file that
is checked on load. Builds are staged and published by rename.

**Training.** `train_packed` reads both layouts with every architecture.
Pre-shuffled compact datasets are read in sequential chunks (next section).
The points below are about the per-row path, which v1 datasets and
unshuffled compact datasets use.

- **Same batches.** For an unshuffled compact dataset, `train_permutation`
  shuffles `arange(train)` (uint32), and `train_sample` draws from `train`.
  Both make the same generator calls as the v1 `permutation(train_index)`
  and `choice(train_index)`, so a dataset converted with `--no-shuffle`
  visits the same positions in the same batches.
- **Parallel decoding.** Each loader thread gathers its share of a batch's
  28-byte rows, decodes them, and builds that share's HalfKP or HalfKAv2_hm
  bags and output buckets. The shares are then concatenated.
- **Identical results.** If a dataset's targets are on the 1/32767 grid,
  training on its compact copy gives bit-identical weights and metrics to the
  v1 original. This is tested for halfkp b8 with the factorizer and result
  blend, and for halfka_v3 b8.
- **Config.** The config records `"dataset_format": "packed-compact-v1"`; v1
  keeps `"packed-v1"`.
- **Memory.** Peak memory includes the permutation: 4 bytes per train row.

**Pre-shuffled train rows and chunked reading.** A per-row random
permutation costs about one random page read per row once the data is larger
than the page cache. The planned 1.17B-row dataset is 32.6 GB on a 16 GB
machine, and an epoch of 1.15B rows at 20-90k rows/s would take 4-16 hours.
New compact datasets therefore store their train rows already shuffled, and
training reads them sequentially.

- **Shuffle rule** (`compact.SHUFFLE_RULE`, recorded in the manifest as
  `train_order: {shuffled, seed, buckets, rule}`). Train row `i`, counted in
  source order, goes to bucket `h1(seed, i) >> (64 - log2 B)` of `B`
  power-of-two temp files. The buckets are then concatenated in order, and
  each bucket's rows are ordered by `h2(seed, b, j)`, where `j` is the row's
  arrival index in that bucket. `h1` and `h2` are seeded splitmix64 hashes.
  The order is deterministic for a seed and `B`. The C++ writer and the
  Python converter implement the rule identically (tested byte for byte), so
  the shuffle can be checked independently. Validation rows are not shuffled.
- **Bounded memory.** Pass 2 of `import_binpack --compact` routes each train
  row to its bucket file through a 1 MiB buffer (128 buckets by default).
  At the end, it loads one bucket at a time (about 250 MB for 1.17B rows),
  orders it, appends it to `rows.npy`, and deletes it. `compact convert`
  does the same in NumPy. Temp disk equals the size of the train rows, so
  peak disk is about the final dataset plus one bucket plus the validation
  side file.
- **Chunked reading** (`compact.chunked_epoch_plan`; config `train_reading`).
  Each epoch draws a permutation of `--chunk-rows` chunks (default 65,536
  rows, 1.75 MiB) from the run's generator. Consecutive groups of
  `--buffer-chunks` chunks (default 16, about 1M rows or 28 MiB) form
  buffers, each with a seed drawn up front. The loader reads a buffer's
  chunks with one positional read each (one loader thread per chunk). It
  permutes the buffer's rows by its seed, cuts batches, and carries a
  partial batch into the next buffer. Decoding and bags then run on the
  loader threads as before. Every train row is visited exactly once per
  epoch, and `--epoch-rows` truncates the last buffer. All draws happen
  before the epoch starts, so resume is exact, and results do not depend on
  the number of loader threads (both tested). The rows inside a chunk stay
  together every epoch, but because the file is globally shuffled each chunk
  is a random sample, and buffers regroup the chunks every epoch.
- Not-pre-shuffled datasets (v1, and compact datasets written with
  `--no-shuffle`) keep the per-row permutation path unchanged. The train
  sample used for the per-epoch fit check is still 200,000 random rows.

Uncached throughput, measured with 2 loader threads during the SPSA run. The
input was a 5.64 GB pre-shuffled compact file (201M rows tiled from a real
2.19M-row binpack slice), written with `F_NOCACHE` so that it was not in the
page cache, and deleted afterwards:

| path | rows/s |
|---|---|
| chunked read + decode + halfka_v3 bags + 8 buckets (40 s, 48M rows) | 1,211k |
| chunked read only | 15.8M (0.44 GB/s) |
| random per-row gather + decode + bags, same file | 88k |

The chunked loader is CPU-bound, at about 10x the GPU's rate. An H-512
training step takes 0.13-0.19 s per 16,384-row batch (90-125k rows/s), so
an epoch of 1.15B train rows should take 2.6-3.6 hours, bound by the GPU.
On top of that, each epoch evaluates the 2% validation split (about 23M
rows, read sequentially in index order; about 4-5 minutes at the
metrics-bound 84k rows/s) and the 200,000-row train sample. With the per-row
path the same epoch would take about 3.6 hours at the measured 88k rows/s
even in the best case, and up to 16 hours at the 20k rows/s measured on
`packed-binpack-20261027`. The loader would then be the bottleneck rather
than the GPU.

**Loader throughput.** The table gives rows/s of `RowReader.batch` (gather,
bags and buckets) on the CPU, at batch 16384 with a warm page cache. Both
layouts hold the same 2.19M-row binpack slice, and the SPSA run was using 3
cores:

| loader threads | halfka_v3 v1 | halfka_v3 compact | halfkp v1 | halfkp compact |
|---|---|---|---|---|
| 1 | 1,004k | 734k | 938k | 646k |
| 2 | 1,156k | 1,302k | 1,149k | 1,282k |

Decoding costs about 0.4 us per row on one thread (2.4M rows/s). Building
HalfKAv2_hm bags straight from the compact row, without a 64-byte board, ran
at 1.5-1.6M rows/s, against 1.4M rows/s for bags from a board. The simpler
decode-then-bag path was kept: with two or more loader threads the decode
and the bags run in parallel, and compact is faster than v1.

Uncached random reads cost one page fault per row in both layouts. On the v1
`board.npy` of `packed-binpack-20261027` that is about 20k rows/s with 2
threads and 63k with 8. A compact row is 2.3-3x smaller, so far more of a
dataset stays in the page cache. `packed-binpack-20261027` in compact form
is 5.2 GB and fits entirely.

**Writing.** `training.import_binpack --compact` writes the compact layout
directly. The rows, split, dedupe, filters and sampling are the same as
without the flag. The old in-memory dedupe keeps a hash set of every key: 1.3
billion keys need 2^31 slots (16 GiB, 24 GiB while growing), which does not
fit in 16 GB. With `--compact` the helper works in two passes instead:

1. `--compact-pass keys` decodes, filters and samples. It gives every
   candidate a number (uint32) and appends a 12-byte (key, number) record to
   one of `--dedupe-buckets` files (default 128), chosen by `key % buckets`.
   It then sorts each bucket by (key, number) and sets a bitmap bit for every
   record whose key also has a lower number. All copies of a key share a
   bucket, so this is the global first-occurrence rule. The pass also lists
   each game's first-stem offset (`games.npy`).
2. Python computes each game's split flag with the same blake2b rule.
3. `--compact-pass rows` decodes again with the same filters and sampling
   and skips candidates whose bit is set. It routes train rows to the shuffle
   buckets (`--shuffle-seed`, default 0; `--shuffle-buckets`, default 128;
   `--no-shuffle` writes them in file order) and validation rows to a side
   file. It then appends the ordered buckets and the side file to `rows.npy`.

Memory is bounded by the bitmap (1 bit per candidate), the largest bucket
(16 bytes per record in memory) and the games list; for the full prefix that
is about 0.7 GB; pass 2 holds one shuffle bucket at a time. During pass 1,
disk holds 16.5 GB of dedupe bucket files, which are deleted before pass 2
starts. `--max-positions` stops pass 2 at the same row as the single-pass
import. The tests compare the compact import with 1, 3 and 64 dedupe buckets
against the converted single-pass import, byte for byte, and do the same for
shuffled imports with several seeds and shuffle-bucket counts.

**Converting** an existing dataset. The output has the train rows, then the
validation rows. Train rows are pre-shuffled the same way by default
(`--shuffle-seed`, `--shuffle-buckets`); `--no-shuffle` keeps them in v1
row order. The source's `zobrist.npy` and index hashes are kept in
`converted_from`. Conversion runs at about 1.6M rows/s before the shuffle,
so `packed-binpack-20261027` takes a few minutes and needs 5.2 GB of temp
disk:

```sh
training/.venv/bin/python -m training.nnue.compact convert \
  data/packed-binpack-20261027 data/packed-binpack-20261027-compact
```

**Sizing the full build.** A test run on the first 150 MiB of the prefix at
sample rate 1.0 decoded 55.2M positions:

- 40.8M candidates passed the filters (73.9%); 9.3M capture moves and 5.1M
  in-check positions were dropped.
- 1.09M candidates were duplicates (2.67%).
- 39.7M rows were written (1.11 GB), 796,763 of them validation rows.
- The two passes decoded at 1.31M and 1.44M positions/s with the SPSA run
  active, and the whole import took 109 s.

The whole-file duplicate rate at sample rate 1.0 is estimated at about 15%:

- On the same slice at sample rate 0.14, only 0.61% of candidates were
  duplicates, so the rate grows 4.3x from 0.14 to 1.0.
- Across the whole file at 0.14 it was 3.39% (`packed-binpack-20261027`).
  Scaling that by 4.3 gives about 15%.
- The bounds are 10% if repeats are mostly frequent positions and 24% if they
  are mostly pairs.

The whole prefix has 1.372 billion candidates: 1,856,461,844 decoded, minus
311,919,782 capture moves and 172,204,223 in-check positions. The expected
dataset is therefore about 1.17 billion rows and 32.6 GB (range 1.04-1.24
billion rows, 29-35 GB).

The import should take about 50 minutes on idle cores, or 60-70 minutes
under load. That is:

- two decoding passes of about 17 minutes each at 1.86M positions/s;
- the dedupe sort;
- the shuffle, which costs 0.37 us per train row on a 50 MiB slice (4.8 s
  more for 13.1M train rows), so about 7-10 minutes for 1.15B rows;
- a 3-4 minute validation and hashing scan.

Disk use peaks during the shuffle drain. With the expected 1.17B rows, that
is 32.6 GB of rows, plus one shuffle bucket (about 0.25 GB), plus the 0.65 GB
validation side file: about 33.5 GB. At the 1.25B-row cap it is about 36 GB.
Free space is about 47 GB, so either fits. Pass 1's 16.5 GB is freed before
pass 2 starts. Opening the dataset for training hashes `rows.npy` once,
which takes about a minute.

```sh
cmake -S . -B build-compact -DCMAKE_BUILD_TYPE=Release
cmake --build build-compact -j 4 --target binpack_convert
BINPACK_CONVERT=build-compact/binpack_convert training/.venv/bin/python \
  -m training.import_binpack data/stockfish-binpacks/nodes5000pv2_UHO.head5g.binpack \
  data/packed-binpack-20261030 --compact --sample-rate 1.0 --seed 0 \
  --validation-fraction 0.02 --split-seed 0 --shuffle-seed 0 --shuffle-buckets 128 \
  --max-positions 1250000000
```

Train on it with the usual flags. The chunked reader is selected
automatically, and `--chunk-rows` and `--buffer-chunks` keep their defaults.

`--max-positions 1250000000` caps the output at 35.0 GB in case duplicates
are rarer than expected. The split uses the same label and seed as
`packed-binpack-20261027`, so both datasets have the same validation games.
Any network trained on it must credit "Stockfish developers,
official-stockfish/master-binpacks, ODbL 1.0".

`training/tests/test_compact.py` covers:

- the encoding round trip and target precision;
- the >32-piece rejection and row validation;
- feature bags against the 64-byte boards;
- conversion, and permutation and sample equivalence;
- threaded batches against v1 batches;
- bit-identical training (halfkp and halfka_v3);
- `parity_v3.dataset_sample`;
- the compact import with forced sharding and `--max-positions`, against the
  single-pass import;
- the shuffle: a seeded, deterministic permutation of the train rows that
  follows the documented rule, with validation rows untouched, and with the
  C++ import equal to the Python converter;
- the chunked reader: every train row exactly once per epoch, `--epoch-rows`
  truncation, and reader output equal to the plan;
- training on a pre-shuffled dataset: independent of the thread count and
  exact on resume;
- end-to-end training of a compact import.

`test_packed.py` checks the compact parity held-out proof.
