# NNUE training environment

The training tools require Python 3.11 or newer, PyTorch, NumPy, and
`python-chess`. Create the local environment from the repository root:

```sh
python3.11 -m venv training/.venv
training/.venv/bin/python -m pip install --upgrade pip
training/.venv/bin/python -m pip install 'torch>=2.0' 'numpy>=1.24' 'python-chess>=1.999'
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
  --transformer-scale 0.001 --dense-scale 0.001 --output-scale 100
```

The manifest records the checkpoint and network SHA-256 hashes, the training
configuration and its hash, the dataset-manifest hash, architecture, feature
layout, quantization scales, and score contract. Candidate files and sidecars
under `networks/` are generated artifacts and are ignored by Git. The match
harness accepts `--nnue-file` and an optional `--nnue-manifest`; it verifies
the sidecar and records both hashes and paths in the result JSON.

## Strength gate

Save the JSON report printed by `training.nnue.train` as validation metrics,
then compare a candidate with the current champion and classical evaluator:

```sh
training/.venv/bin/python -m training.strength_gate \
  --engine build/chess_engine \
  --candidate networks/run.nnue \
  --champion networks/champion.nnue \
  --validation checkpoints/run/metrics.json \
  --seed 42 --output networks/run.gate.json \
  --champion-record networks/champion.json
```

Omit `--champion` when the current champion is classical. The gate searches
`tools/match_positions.epd` with all three evaluators and records their best
moves and scores. It then runs short depth-limited matches and longer timed
matches against each opponent using the fixed opening file. Each match samples
openings from the recorded seed and plays every selected
position once with each color, so game counts must be even. The report stores
engine and network hashes, UCI identities, time controls, seeds, validation
metrics, position results, match JSON and PGN paths, and rejection reasons.
The strength-gate EPD uses immediate mates and hanging-piece captures checked
with Stockfish 19 and the classical engine. The separate
`tests/search/tactical_positions.epd` keeps exact classical-search regression
positions, including positions with several reasonable moves.
The exit status is zero only for a promotion decision. The optional champion
record is written only after a passing report has been saved. A candidate is
rejected for a failed probe, an illegal move, crash, time forfeit, a missed
tactical move solved by either reference evaluator, or a score below 50% in
either longer match. The long match uses 500 ms per move by default and a
30 second hard per-move wall timeout; tune these with the CLI options.
