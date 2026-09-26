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
the versioned `.nnue` format, and compares Python scores with the C++ loader
and inference executable on golden and seeded randomized positions. In runtime
score units, the dequantized C++ `evaluate_float()` result must be within `1.0`
of Python to allow for int16 weight quantization. The rounded integer
`evaluate()` result must be within `2.0`, allowing one additional unit for final
rounding. Missing dependencies are reported as an explicit failure rather
than skipped.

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
