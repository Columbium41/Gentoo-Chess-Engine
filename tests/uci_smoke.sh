#!/bin/sh
set -eu

engine="$1"
output="$(mktemp)"
trap 'rm -f "$output"' EXIT

printf '%s\n' \
  'uci' \
  'isready' \
  'setoption name Hash value 16' \
  'ucinewgame' \
  'position startpos' \
  'go depth 1' \
  'quit' | "$engine" >"$output"

grep -Fqx 'id name chess-engine' "$output"
grep -Fqx 'id author chess-engine' "$output"
grep -Fqx 'uciok' "$output"
grep -Fqx 'readyok' "$output"
grep -Fqx 'bestmove 0000' "$output"
