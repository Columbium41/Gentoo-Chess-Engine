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
            end = ('uciok' if command.strip() == 'uci' else
                   'readyok' if command.strip() == 'isready' else
                   'bestmove ' if command.startswith('go ') else None)
            if end:
                while True:
                    line = p.stdout.readline()
                    assert line, 'engine exited before response'
                    print(line, end='')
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
    return line ~ /^info depth [1-9][0-9]* score cp -?[0-9]+ nodes [0-9]+ pv [a-h][1-8][a-h][1-8][qrbn]?( [a-h][1-8][a-h][1-8][qrbn]?)*$/
}
NR == 1 && $0 != "id name chess-engine" { fail() }
NR == 2 && $0 != "id author chess-engine" { fail() }
NR == 3 && $0 != "option name Hash type spin default 16 min 1 max 1024" { fail() }
NR == 4 && $0 != "option name Threads type spin default 1 min 1 max 1" { fail() }
NR == 5 && $0 != "option name NNUEFile type string default <empty>" { fail() }
NR == 6 && $0 != "option name OwnBook type check default false" { fail() }
NR == 7 && $0 != "option name BookFile type string default <empty>" { fail() }
NR == 8 && $0 != "uciok" { fail() }
NR == 9 && $0 != "readyok" { fail() }
NR == 10 && $0 != "bestmove b1c3" { fail() }
NR == 11 && !info_line($0) { fail() }
NR == 12 && $0 != "bestmove d1h5" { fail() }
NR == 13 && !info_line($0) { fail() }
NR == 14 && $0 != "bestmove d1d8" { fail() }
NR == 15 && $0 != "bestmove 0000" { fail() }
NR == 16 && $0 != "bestmove 0000" { fail() }
END { exit failed || NR != 16 }
' "$output"

expected_diagnostics='invalid option: unknown option or value out of range
invalid position: illegal move e2e5'
[ "$(cat "$diagnostics")" = "$expected_diagnostics" ]
