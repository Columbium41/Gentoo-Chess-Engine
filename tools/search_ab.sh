#!/bin/sh
set -eu
if [ "$#" -lt 3 ] || [ "$#" -gt 5 ]; then
    echo "usage: $0 NEW_ENGINE BASELINE_ENGINE OUTPUT_PREFIX [GAMES] [MOVE_TIME_MS]" >&2
    exit 2
fi
new=$1; baseline=$2; prefix=$3; games=${4:-100}; move_time=${5:-200}
# training.match defaults to --depth 3, which would cap every move at depth 3;
# pass the engine maximum so the per-move time limit governs.
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
"$script_dir/../training/.venv/bin/python" -m training.match \
    --engine-a "$new" --engine-b "$baseline" --games "$games" \
    --depth 64 --move-time-ms "$move_time" --openings "$script_dir/search_ab_openings.epd" \
    --paired-openings --seed 0 --output "$prefix.json" --pgn "$prefix.pgn"
