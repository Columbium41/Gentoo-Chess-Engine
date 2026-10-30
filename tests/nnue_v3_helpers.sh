#!/bin/sh
# nnue_v3_write_random and nnue_v3_eval work together: a random v3 network
# evaluates every FEN line (blank lines skipped) as out<TAB>runtime, the
# same output twice, a bad FEN fails with a diagnostic, and --build-info
# reports the build identity.
set -eu

writer="$1"
evaluator="$2"
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

"$writer" "$dir/net.nnue" 7 32 8
printf '%s\n' \
    'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1' \
    '' \
    '8/8/3k4/8/8/3K4/4P3/8 b - - 0 1' >"$dir/fens.txt"
"$evaluator" "$dir/net.nnue" "$dir/fens.txt" >"$dir/out1.txt"
"$evaluator" "$dir/net.nnue" "$dir/fens.txt" >"$dir/out2.txt"
test "$(wc -l <"$dir/out1.txt")" -eq 2
tab=$(printf '\t')
grep -Eq "^-?[0-9]+${tab}-?[0-9.e+-]+\$" "$dir/out1.txt"
test "$(grep -Ec "^-?[0-9]+${tab}-?[0-9.e+-]+\$" "$dir/out1.txt")" -eq 2
cmp -s "$dir/out1.txt" "$dir/out2.txt"

# Same seed, same bytes.
"$writer" "$dir/again.nnue" 7 32 8
cmp -s "$dir/net.nnue" "$dir/again.nnue"

printf '%s\n' 'not a fen' >"$dir/bad.txt"
if "$evaluator" "$dir/net.nnue" "$dir/bad.txt" >/dev/null 2>"$dir/err.txt"; then
    echo "bad FEN accepted" >&2
    exit 1
fi
grep -q 'invalid FEN' "$dir/err.txt"
# An invalid width is rejected.
if "$writer" "$dir/odd.nnue" 7 33 8 2>/dev/null; then
    echo "odd width accepted" >&2
    exit 1
fi
# --build-info reports the build identity in the parity-helper TSV schema.
"$evaluator" --build-info >"$dir/build.tsv"
head -n 1 "$dir/build.tsv" | grep -q "^record_type${tab}key${tab}value${tab}unit${tab}status${tab}details\$"
grep -q "^metadata${tab}helper${tab}nnue_v3_eval${tab}" "$dir/build.tsv"
grep -Eq "^metadata${tab}build_identity${tab}[0-9a-f]{64}${tab}sha256${tab}pass${tab}\$" "$dir/build.tsv"
grep -q "^metadata${tab}build_type${tab}" "$dir/build.tsv"
echo "PASS: nnue_v3_helpers"
