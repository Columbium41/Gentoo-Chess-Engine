#!/bin/sh
set -u

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    printf '%s\n' 'usage: nnue_bench.sh ENGINE NETWORK [POSITIONS_EPD] [OUTPUT_TSV]' >&2
fi
engine=${1:-}
network=${2:-}
positions=${3:-"$script_dir/opening_positions.epd"}
output=${4:-"$script_dir/../build/nnue-bench-results.tsv"}
python=${NNUE_BENCH_PYTHON:-"$script_dir/../training/.venv/bin/python"}
if [ ! -x "$python" ]; then python=python3; fi
exec "$python" "$script_dir/../training/nnue/bench.py" \
    --engine "$engine" --network "$network" --positions "$positions" --output "$output" \
    --transition-test "${NNUE_TRANSITION_TEST:-}" --manifest "${NNUE_MANIFEST:-}" \
    --seed "${NNUE_BENCH_SEED:-0}" \
    --handshake-timeout "${NNUE_BENCH_HANDSHAKE_TIMEOUT:-10}" \
    --search-timeout "${NNUE_BENCH_SEARCH_TIMEOUT:-60}"
