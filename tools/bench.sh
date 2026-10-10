#!/bin/sh
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 3 ]; then
    echo "usage: $0 ENGINE [POSITIONS_EPD] [OUTPUT_TSV]" >&2
    exit 2
fi

engine=$1
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
positions=${2:-"$script_dir/bench_positions.epd"}
output=${3:-"$script_dir/../build/bench-results.tsv"}
seed=${BENCH_SEED:-0}
config=${BENCH_CONFIG:-phase4-default}

if [ ! -x "$engine" ]; then
    echo "benchmark engine is not executable: $engine" >&2
    exit 2
fi
if [ ! -r "$positions" ]; then
    echo "benchmark positions are not readable: $positions" >&2
    exit 2
fi

mkdir -p "$(dirname -- "$output")"

python3 - "$engine" "$positions" "$output" "$config" "$seed" <<'PY'
import csv
import re
import subprocess
import sys
import time
from pathlib import Path


def parse_positions(path: Path):
    records = []
    for line_number, raw_line in enumerate(path.read_text().splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(";", 1)[0].split()
        if len(fields) < 6:
            raise SystemExit(f"{path}:{line_number}: expected six FEN fields")
        operations = line.split(";", 1)[1] if ";" in line else ""
        identifier = re.search(r'\bid\s+"([^"]+)"', operations)
        depth = re.search(r"\bdepth\s+(\d+)", operations)
        if depth is None or int(depth.group(1)) < 1:
            raise SystemExit(f"{path}:{line_number}: missing positive depth")
        records.append((" ".join(fields[:6]),
                        identifier.group(1) if identifier else f"position-{line_number}",
                        int(depth.group(1))))
    if not records:
        raise SystemExit(f"{path}: no benchmark positions")
    return records


def read_until(process, predicate):
    while True:
        line = process.stdout.readline()
        if not line:
            raise RuntimeError("engine exited before completing the UCI handshake")
        line = line.rstrip("\r\n")
        if predicate(line):
            return line


def run_position(engine, fen, depth):
    process = subprocess.Popen(
        [engine],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    try:
        process.stdin.write("uci\n")
        process.stdin.flush()
        read_until(process, lambda line: line == "uciok")
        # This is the classical benchmark; the engine may default to NNUE.
        process.stdin.write("setoption name NNUEFile value\n")
        process.stdin.write("isready\n")
        process.stdin.flush()
        read_until(process, lambda line: line == "readyok")
        process.stdin.write(f"position fen {fen}\n")
        process.stdin.write(f"go depth {depth}\n")
        process.stdin.flush()

        last_info = {}
        start = time.perf_counter_ns()
        while True:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError("engine exited during benchmark search")
            line = line.rstrip("\r\n")
            if line.startswith("info "):
                tokens = line.split()
                for name in ("depth", "nodes", "time", "nps"):
                    try:
                        last_info[name] = int(tokens[tokens.index(name) + 1])
                    except (ValueError, IndexError):
                        pass
            if line.startswith("bestmove "):
                bestmove = line.split()[1] if len(line.split()) > 1 else "0000"
                break
        elapsed_ns = max(1, time.perf_counter_ns() - start)
        process.stdin.write("quit\n")
        process.stdin.flush()
        process.wait(timeout=5)
        nodes = int(last_info.get("nodes", 0))
        measured_depth = int(last_info.get("depth", depth))
        elapsed_ms = elapsed_ns // 1_000_000
        time_ms = int(last_info.get("time", elapsed_ms))
        measured_nps = nodes * 1_000_000_000 // elapsed_ns
        nps = int(last_info.get("nps", measured_nps))
        return measured_depth, nodes, time_ms, nps, bestmove
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


engine, positions_path, output_path, config, seed = sys.argv[1:]
records = parse_positions(Path(positions_path))
Path(output_path).parent.mkdir(parents=True, exist_ok=True)
with open(output_path, "w", newline="") as stream:
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("config", "seed", "position", "depth", "nodes",
                     "time_ms", "nps", "bestmove"))
    for fen, identifier, depth in records:
        measured_depth, nodes, time_ms, nps, bestmove = run_position(
            engine, fen, depth)
        writer.writerow((config, seed, identifier, measured_depth, nodes,
                         time_ms, nps, bestmove))
        print(f"{identifier}: depth {measured_depth}, nodes {nodes}, "
              f"time {time_ms} ms, nps {nps}, bestmove {bestmove}")
print(f"benchmark results: {output_path}")
PY
