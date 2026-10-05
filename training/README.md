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

On the October 3 data this kept 10,549,595 of 15,155,075 Lichess positions
(69.6%; 3,313,016 capture best moves, 1,292,464 in check) and 924,362 of
1,255,246 self-play positions from 125 completed shards (73.6%; 218,575
captures, 112,309 in check). No record lacked a best move. Outputs are under
`data/positions-20261003/quiet/` (untracked); rerun the command to pick up
new self-play shards.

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
