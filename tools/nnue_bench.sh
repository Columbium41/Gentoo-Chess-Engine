#!/bin/sh
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "usage: $0 ENGINE NETWORK [POSITIONS_EPD] [OUTPUT_TSV]" >&2
    exit 2
fi

engine=$1
network=$2
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
positions=${3:-"$script_dir/opening_positions.epd"}
output=${4:-"$script_dir/../build/nnue-transition-results.tsv"}
seed=${NNUE_BENCH_SEED:-0}
transition_test=${NNUE_TRANSITION_TEST:-"$(dirname -- "$engine")/nnue_transition_test"}
manifest=${NNUE_MANIFEST:-}

if [ ! -x "$engine" ]; then
    echo "benchmark engine is not executable: $engine" >&2
    exit 2
fi
if [ ! -r "$network" ]; then
    echo "NNUE network is not readable: $network" >&2
    exit 2
fi
if [ ! -x "$transition_test" ]; then
    echo "transition test is not executable: $transition_test" >&2
    exit 2
fi
if [ -z "$manifest" ] && [ -r "$network.manifest.json" ]; then
    manifest=$network.manifest.json
fi
if [ -z "$manifest" ]; then
    network_stem=${network%.*}
    if [ -r "$network_stem.manifest.json" ]; then
        manifest=$network_stem.manifest.json
    fi
fi

mkdir -p "$(dirname -- "$output")"
tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/chess-engine-nnue-bench.XXXXXX")
trap 'rm -rf "$tmpdir"' EXIT HUP INT TERM
transition_output=$tmpdir/transition.tsv
transition_error=$tmpdir/transition.stderr
transition_status=0

if "$transition_test" "$network" --seed "$seed" >"$transition_output" \
    2>"$transition_error"; then
    :
else
    transition_status=$?
fi

python3 - "$engine" "$network" "$script_dir" "$positions" "$output" \
    "$seed" "$transition_output" "$manifest" "$transition_status" \
    "$transition_error" <<'PY'
import csv
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


engine = Path(sys.argv[1]).resolve()
network = Path(sys.argv[2]).resolve()
script_dir = Path(sys.argv[3]).resolve()
opening_positions = Path(sys.argv[4]).resolve()
output = Path(sys.argv[5]).resolve()
seed = sys.argv[6]
transition_output = Path(sys.argv[7])
manifest = Path(sys.argv[8]).resolve() if sys.argv[8] else None
transition_status = int(sys.argv[9])
transition_error = Path(sys.argv[10])

rows = []
search_failures = []


def add(record_type, key, value, unit, status="pass", details=""):
    rows.append((record_type, key, str(value), unit, status, details))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_failure(key, value, details):
    add("manifest", key, value, "contract", "fail", details)
    add("blocker", f"manifest_{key}", value, "contract", "blocked", details)


def number_matches(value, expected):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and math.isclose(value, expected, rel_tol=1.0e-6, abs_tol=1.0e-6)
    )


def validate_manifest(candidate, network_hash, transition_metadata):
    if not isinstance(candidate, dict):
        manifest_failure("root", type(candidate).__name__, "manifest root must be an object")
        return

    network_section = candidate.get("network")
    if not isinstance(network_section, dict):
        manifest_failure("network", "missing", "required object network is absent")
    else:
        manifest_hash = network_section.get("sha256")
        if not isinstance(manifest_hash, str):
            manifest_failure("network_sha256", "missing", "network.sha256 is required")
        elif manifest_hash.lower() != network_hash:
            manifest_failure(
                "network_sha256",
                manifest_hash,
                f"network.sha256 does not match candidate SHA-256 {network_hash}",
            )
        else:
            add("manifest", "network_sha256", manifest_hash, "sha256", "pass")

    expected_layout = transition_metadata.get(
        ("metadata", "feature_layout_id"), ("unknown", "", "", "")
    )[0]
    layout = candidate.get("feature_layout_id")
    if layout is None:
        manifest_failure("feature_layout_id", "missing", "feature_layout_id is required")
    elif str(layout) != expected_layout:
        manifest_failure(
            "feature_layout_id",
            layout,
            f"expected candidate feature layout {expected_layout}",
        )
    else:
        add("manifest", "feature_layout_id", layout, "id", "pass")

    output_units = candidate.get("output_units")
    if output_units != "normalized_evaluator_units":
        manifest_failure(
            "output_units",
            output_units if output_units is not None else "missing",
            "output_units must be normalized_evaluator_units",
        )
    else:
        add("manifest", "output_units", output_units, "units", "pass")

    contract = candidate.get("score_contract")
    if not isinstance(contract, dict):
        manifest_failure("score_contract", "missing", "score_contract object is required")
        return

    expected_output_scale = float(
        transition_metadata.get(("metadata", "output_scale"), ("nan", "", "", ""))[0]
    )
    manifest_output_scale = candidate.get("output_scale")
    contract_output_scale = contract.get("output_scale")
    if not number_matches(manifest_output_scale, expected_output_scale):
        manifest_failure(
            "output_scale",
            manifest_output_scale if manifest_output_scale is not None else "missing",
            f"manifest output_scale must equal candidate output scale {expected_output_scale}",
        )
    elif not number_matches(contract_output_scale, expected_output_scale):
        manifest_failure(
            "score_contract_output_scale",
            contract_output_scale if contract_output_scale is not None else "missing",
            f"score_contract.output_scale must equal candidate output scale {expected_output_scale}",
        )
    else:
        add("manifest", "output_scale", contract_output_scale, "scale", "pass")

    expected_contract = {
        "model_output_units": "normalized_evaluator_units",
        "runtime_score_units": "integer_runtime_score",
        "perspective": "side_to_move",
        "teacher_target_units": "normalized_evaluator_units",
        "runtime_rounding": "half_away_from_zero",
        "uci_cp_conversion": "none",
    }
    for key, expected in expected_contract.items():
        value = contract.get(key)
        if value != expected:
            manifest_failure(
                key,
                value if value is not None else "missing",
                f"score_contract.{key} must be {expected}",
            )
        else:
            add("manifest", key, value, "contract", "pass")

    if number_matches(contract_output_scale, expected_output_scale):
        expected_target_scale = 1.0 / contract_output_scale
        target_scale = contract.get("teacher_target_scale")
        if not number_matches(target_scale, expected_target_scale):
            manifest_failure(
                "teacher_target_scale",
                target_scale if target_scale is not None else "missing",
                f"teacher_target_scale must equal inverse output scale {expected_target_scale}",
            )
        else:
            add("manifest", "teacher_target_scale", target_scale, "scale", "pass")


def read_transition_rows(path):
    result = []
    with path.open() as stream:
        for line_number, raw_line in enumerate(stream, 1):
            line = raw_line.rstrip("\n")
            if not line or line.startswith("record_type\t"):
                continue
            fields = line.split("\t")
            if len(fields) != 6:
                raise RuntimeError(
                    f"transition test line {line_number}: expected six TSV fields"
                )
            result.append(tuple(fields))
    if not result:
        raise RuntimeError("transition test produced no report rows")
    return result


def read_diagnostics(path):
    try:
        return " ".join(path.read_text(errors="replace").split())
    except OSError as error:
        return f"unable to read transition diagnostics: {error}"


def read_until(process, predicate):
    while True:
        line = process.stdout.readline()
        if not line:
            raise RuntimeError("engine exited during the UCI handshake")
        line = line.rstrip("\r\n")
        if predicate(line):
            return line


def parse_info(line, values):
    tokens = line.split()
    for name in ("depth", "nodes"):
        try:
            values[name] = int(tokens[tokens.index(name) + 1])
        except (ValueError, IndexError):
            pass


def run_search(fen, depth):
    process = subprocess.Popen(
        [str(engine)],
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
        process.stdin.write(f"setoption name NNUEFile value {network}\n")
        process.stdin.write("setoption name OwnBook value false\n")
        process.stdin.write("isready\n")
        process.stdin.flush()
        read_until(process, lambda line: line == "readyok")
        process.stdin.write(f"position fen {fen}\n")
        process.stdin.write(f"go depth {depth}\n")
        process.stdin.flush()

        values = {"depth": depth, "nodes": 0}
        started = time.perf_counter()
        bestmove = None
        while True:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError("engine exited during benchmark search")
            line = line.rstrip("\r\n")
            if line.startswith("info "):
                parse_info(line, values)
            elif line.startswith("bestmove "):
                fields = line.split()
                bestmove = fields[1] if len(fields) > 1 else "0000"
                break
        elapsed_seconds = max(time.perf_counter() - started, 1.0e-9)
        elapsed_ms = elapsed_seconds * 1000.0
        nps = values["nodes"] / elapsed_seconds
        process.stdin.write("quit\n")
        process.stdin.flush()
        process.wait(timeout=5)
        if bestmove == "0000":
            raise RuntimeError("engine returned bestmove 0000")
        return values["depth"], values["nodes"], elapsed_ms, nps, bestmove
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def parse_positions(path):
    records = []
    for line_number, raw_line in enumerate(path.read_text().splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        before_operations, separator, operations = line.partition(";")
        fields = before_operations.split()
        if len(fields) < 6:
            raise RuntimeError(f"{path}:{line_number}: expected six FEN fields")
        identifier = re.search(r'\bid\s+"([^"]+)"', operations)
        depth = re.search(r"\bdepth\s+(\d+)", operations)
        if depth is None or int(depth.group(1)) < 1:
            raise RuntimeError(f"{path}:{line_number}: missing positive depth")
        records.append(
            (
                " ".join(fields[:6]),
                identifier.group(1) if identifier else f"position-{line_number}",
                int(depth.group(1)),
            )
        )
    if not records:
        raise RuntimeError(f"{path}: no benchmark positions")
    return records


transition_ready = True
try:
    transition_rows = read_transition_rows(transition_output)
except (OSError, RuntimeError) as error:
    transition_rows = []
    transition_ready = False
    add("blocker", "transition_test_report", "missing", "status", "blocked",
        str(error))
for row in transition_rows:
    rows.append(row)

if transition_status != 0:
    transition_ready = False
    details = read_diagnostics(transition_error)
    add("blocker", "transition_test", transition_status, "exit", "blocked",
        details or "transition test failed without diagnostics")

transition_metadata = {
    (record_type, key): (value, unit, status, details)
    for record_type, key, value, unit, status, details in rows
}

add("metadata", "report_format", "nnue-transition-tsv-v1", "format")
add("metadata", "network_name", network.stem, "name")
network_hash = sha256(network)
add("metadata", "network_sha256", network_hash, "sha256")
add("metadata", "network_hash", network_hash, "sha256")
add("metadata", "engine_path", str(engine), "path")
add("metadata", "benchmark_seed", seed, "seed")
add(
    "metadata",
    "hardware",
    f"{platform.platform()} ({platform.machine()})",
    "host",
)
add(
    "metadata",
    "created_utc",
    datetime.now(timezone.utc).isoformat(),
    "timestamp",
)

if manifest is None or not manifest.is_file():
    add(
        "blocker",
        "network_manifest",
        "missing",
        "status",
        "blocked",
        "supply NNUE_MANIFEST or a .manifest.json sidecar",
    )
else:
    add("metadata", "network_manifest", str(manifest), "path")
    add("metadata", "network_manifest_sha256", sha256(manifest), "sha256")
    try:
        validate_manifest(json.loads(manifest.read_text(encoding="utf-8")),
                          network_hash, transition_metadata)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        manifest_failure("parse", "invalid", f"cannot read manifest: {error}")
build_type = transition_metadata.get(("metadata", "build_type"), ("unknown", "", "", ""))[0]
if build_type.lower() not in {"release", "relwithdebinfo"}:
    add(
        "blocker",
        "optimized_build",
        build_type,
        "build",
        "blocked",
        "run the benchmark from a Release or RelWithDebInfo build",
    )

if not transition_ready:
    add(
        "blocker",
        "search_suites",
        "skipped",
        "status",
        "blocked",
        "candidate transition test did not produce a usable result",
    )
else:
    suite_paths = [
        ("tactical", script_dir.parent / "tests" / "search" / "tactical_positions.epd"),
        ("benchmark", script_dir / "bench_positions.epd"),
        ("opening", opening_positions),
    ]
    for suite_name, suite_path in suite_paths:
        if not suite_path.is_file():
            add(
                "blocker",
                f"suite_{suite_name}",
                "missing",
                "path",
                "blocked",
                str(suite_path),
            )
            continue
        for fen, identifier, depth in parse_positions(suite_path):
            prefix = f"{suite_name}.{identifier}"
            try:
                measured_depth, nodes, elapsed_ms, nps, bestmove = run_search(
                    fen, depth
                )
                details = (
                    f"requested_depth={depth};measured_depth={measured_depth};"
                    f"bestmove={bestmove}"
                )
                add("search", f"{prefix}.nodes", nodes, "nodes", "pass", details)
                add(
                    "search",
                    f"{prefix}.wall_time_ms",
                    f"{elapsed_ms:.3f}",
                    "ms",
                    "pass",
                    details,
                )
                add(
                    "search",
                    f"{prefix}.nps",
                    f"{nps:.3f}",
                    "nodes/s",
                    "pass",
                    details,
                )
                add("search", f"{prefix}.bestmove", bestmove, "uci", "pass", details)
            except Exception as error:
                search_failures.append(f"{prefix}: {error}")
                add("search", prefix, "failed", "status", "fail", str(error))

blocker_count = sum(1 for row in rows if row[0] == "blocker")
add(
    "summary",
    "blocker_status",
    "blocked" if blocker_count else "clear",
    "status",
    "blocked" if blocker_count else "pass",
    f"{blocker_count} blocker(s)",
)
add("summary", "search_failure_count", len(search_failures), "count",
    "fail" if search_failures else "pass")

output.parent.mkdir(parents=True, exist_ok=True)
with output.open("w", newline="") as stream:
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("record_type", "key", "value", "unit", "status", "details"))
    writer.writerows(rows)

for failure in search_failures:
    print(f"benchmark failure: {failure}", file=sys.stderr)
print(f"NNUE transition report: {output}")
print(f"blockers: {blocker_count}; search failures: {len(search_failures)}")
if blocker_count or search_failures:
    sys.exit(1)
PY
