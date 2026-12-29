#!/bin/sh
# The engine must find the default network next to its executable, whatever
# the working directory, including when started through a symlink.
# Usage: uci_bundled_nnue_test.sh ENGINE WRITE_RANDOM_NETWORK NETWORK_NAME
set -eu

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
work=$(cd "$work" && pwd -P)
mkdir "$work/release package" "$work/bin"
cp "$1" "$work/release package/chess_engine"
"$2" "$work/release package/$3" 1 16 1
ln -s "$work/release package/chess_engine" "$work/bin/engine"

cd /
for engine in "$work/release package/chess_engine" "$work/bin/engine"; do
    output=$(printf 'isready\nquit\n' | "$engine")
    printf '%s\n' "$output" | grep -qFx \
        "info string evaluator nnue file $work/release package/$3" || {
        printf 'bundled network not used by %s:\n%s\n' "$engine" "$output" >&2
        exit 1
    }
done
