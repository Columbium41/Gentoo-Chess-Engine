#!/bin/sh
set -eu

engine="$1"
output="$(mktemp)"
diagnostics="$(mktemp)"
transcript="$(dirname "$0")/uci_transcripts/position_and_go.txt"
trap 'rm -f "$output" "$diagnostics"' EXIT

python3 - "$engine" "$transcript" >"$output" 2>"$diagnostics" <<'PY'
import subprocess
import sys

# A GUI waits for each requested bounded result before changing the position.
# Piping the entire transcript would now cancel those searches immediately.
p = subprocess.Popen([sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     text=True, bufsize=1)
try:
    with open(sys.argv[2]) as transcript:
        for command in transcript:
            p.stdin.write(command)
            p.stdin.flush()
            stripped = command.strip()
            end = ('uciok' if stripped == 'uci' else
                   'readyok' if stripped == 'isready' else
                   'bestmove ' if command.startswith('go ') else None)
            if end:
                while True:
                    line = p.stdout.readline()
                    assert line, 'engine exited before response'
                    print(line, end='')
                    if stripped == 'isready' and line.startswith('info string '):
                        assert (line.startswith('info string build type ') or
                                line.strip() == 'info string evaluator classical' or
                                line.strip() == 'info string evaluator_status backend classical fallback_evals 0' or
                                line.startswith('info string evaluator nnue file ')), line
                        continue
                    if line.startswith(end):
                        break
    assert p.wait(timeout=5) == 0
finally:
    if p.poll() is None:
        p.kill()
    p.wait()
PY

awk '
function fail() { failed = 1; exit }
function info_line(line) {
    return line ~ /^info depth [1-9][0-9]* seldepth [0-9]+ score cp -?[0-9]+ nodes [0-9]+ pv [a-h][1-8][a-h][1-8][qrbn]?( [a-h][1-8][a-h][1-8][qrbn]?)*$/
}
/^info string (build type|evaluator) / { next }
$0 == "info string evaluator_status backend classical fallback_evals 0" { next }
# Tuning builds (CHESS_SEARCH_TUNE) list their search parameters after
# BookFile.
protocol_line == 7 && /^option name [A-Za-z]+ type spin / { next }
{ protocol_line++ }
protocol_line == 1 && $0 != "id name chess-engine" { fail() }
protocol_line == 2 && $0 != "id author chess-engine" { fail() }
protocol_line == 3 && $0 != "option name Hash type spin default 16 min 1 max 1024" { fail() }
protocol_line == 4 && $0 != "option name Threads type spin default 1 min 1 max 64" { fail() }
protocol_line == 5 && $0 !~ /^option name NNUEFile type string default [^ ].*$/ { fail() }
protocol_line == 6 && $0 != "option name OwnBook type check default false" { fail() }
protocol_line == 7 && $0 != "option name BookFile type string default <empty>" { fail() }
protocol_line == 8 && $0 != "uciok" { fail() }
protocol_line == 9 && $0 != "readyok" { fail() }
protocol_line == 10 && $0 != "bestmove b1c3" { fail() }
protocol_line == 11 && !info_line($0) { fail() }
protocol_line == 12 && $0 != "bestmove d1h5" { fail() }
protocol_line == 13 && !info_line($0) { fail() }
protocol_line == 14 && $0 != "bestmove d1d8" { fail() }
protocol_line == 15 && $0 != "bestmove 0000" { fail() }
protocol_line == 16 && $0 != "bestmove 0000" { fail() }
END { exit failed || protocol_line != 16 }
' "$output"

# The transcript selects classical explicitly; a build whose default network
# is missing reports that once at startup.
expected_diagnostics='invalid option: unknown option or value out of range
invalid position: illegal move e2e5'
[ "$(grep -v '^nnue default unavailable: ' "$diagnostics")" = "$expected_diagnostics" ]
