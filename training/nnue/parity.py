"""Run and verify current parity evidence for an exported NNUE candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

try:
    import chess
except ModuleNotFoundError:  # pragma: no cover - diagnosed at the CLI boundary
    chess = None

from .export import _load_checkpoint
from .features import feature_indices
from .format import read_weight_file
from .model import NnueModel
from .network_manifest import verify_network_manifest
from ..artifacts import publish_artifacts, validate_artifact_paths
from ..run_record import build_run_record


PARITY_REPORT_VERSION = 1
PARITY_REPORT_KIND = "nnue-candidate-parity"
POSITIONS_VERSION = 1
POSITION_SET = Path(__file__).with_name("parity-positions-v1.json")
QUANTIZATION_TOLERANCE = 1.0
FLOAT_TOLERANCE = 1.0
INTEGER_TOLERANCE = 2.0
REQUIRED_COVERAGE = (
    "both_sides_to_move",
    "material_probes",
    "heldout_continuations",
    "promotions",
    "en_passant",
    "castling_both_colors",
    "king_moves",
)
MAX_SUBPROCESS_SECONDS = 300


def _parity_code_paths() -> tuple[Path, ...]:
    root = Path(__file__).resolve().parents[2]
    return tuple(root / relative for relative in (
        "training/nnue/parity.py", "training/nnue/export.py", "training/nnue/model.py",
        "training/nnue/features.py", "training/nnue/spec.py", "training/nnue/format.py",
        "training/nnue/network_manifest.py", "training/nnue/dataset.py",
        "training/nnue/manifest.py", "training/nnue/sample_positions.py",
        "training/uci_activation.py", "training/artifacts.py", "training/run_record.py",
    ))


def _source_closure():
    return {"code": {str(path.relative_to(Path(__file__).resolve().parents[2])): _sha256(path)
                     for path in _parity_code_paths()},
            "dependencies": build_run_record(tool="nnue-candidate-parity", config={})["dependencies"]}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(path: Path) -> dict[str, str]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"required parity input is not a file: {resolved}")
    return {"path": str(resolved), "sha256": _sha256(resolved)}


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def _clip(value: float) -> float:
    return max(0.0, min(1.0, value))


def evaluate_exported(header: Any, values: dict[str, Any], board: Any) -> float:
    """Evaluate only the raw network output, before terminal/draw semantics."""
    white_features, black_features = feature_indices(board)
    size = header.accumulator_size

    def accumulate(bias, weights, features):
        return [
            _clip(bias[index] + sum(weights[feature * size + index] for feature in features))
            for index in range(size)
        ]

    white = accumulate(values["white_bias"], values["white_transformer"], white_features)
    black = accumulate(values["black_bias"], values["black_transformer"], black_features)
    inputs = (white + black) if board.turn else (black + white)

    def dense(weights, bias, layer_input, rows, columns):
        return [
            _clip(bias[row] + sum(weights[row * columns + column] * layer_input[column]
                                   for column in range(columns)))
            for row in range(rows)
        ]

    hidden = dense(values["linear1"], values["linear1_bias"], inputs,
                   header.hidden_size, size * 2)
    second = dense(values["linear2"], values["linear2_bias"], hidden,
                   header.hidden_size, header.hidden_size)
    return (values["output_bias"] + sum(weight * value for weight, value in
                                        zip(values["output"], second))) * header.output_scale


def _load_positions() -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    raw = POSITION_SET.read_bytes()
    document = json.loads(raw)
    if document.get("version") != POSITIONS_VERSION or not isinstance(document.get("cases"), list):
        raise ValueError("unsupported predefined parity position set")
    result = []
    for case in document["cases"]:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str):
            raise ValueError("invalid predefined parity position")
        board = chess.Board(case["fen"])
        if not board.is_valid():
            raise ValueError(f"invalid predefined parity position: {case['id']}")
        if "before_fen" in case:
            before = chess.Board(case["before_fen"])
            move = chess.Move.from_uci(case["move"])
            if not before.is_valid() or move not in before.legal_moves:
                raise ValueError(f"parity transition is not legal: {case['id']}")
            before.push(move)
            if before.fen() != board.fen():
                raise ValueError(f"parity transition result differs: {case['id']}")
        result.append({**case, "zobrist_sha256": hashlib.sha256(
            str(_zobrist(board)).encode("ascii")).hexdigest()})
    return result, hashlib.sha256(raw).hexdigest(), document


def _zobrist(board: Any) -> int:
    from .sample_positions import zobrist_key

    return zobrist_key(board)


def _resolve_ref(base: Path, value: object) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("dataset provenance has an invalid path")
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    repo_root = Path(__file__).resolve().parents[2]
    candidates = (Path.cwd() / path, base / path, repo_root / path)
    return next((candidate.resolve() for candidate in candidates if candidate.exists()),
                candidates[0].resolve())


def _parity_inputs(
    checkpoint: Path, network: Path, manifest: Path,
    integration_binary: Path, transition_binary: Path,
    heldout_labels: Path | None, engine: Path | None,
) -> set[Path]:
    inputs = {Path(path).resolve(strict=False) for path in (
        checkpoint, network, manifest, integration_binary, transition_binary,
        POSITION_SET, *_parity_code_paths(),
    )}
    if engine is not None:
        inputs.add(Path(engine).resolve(strict=False))
    if heldout_labels is not None:
        labels = Path(heldout_labels).resolve(strict=False)
        inputs.add(labels)
        inputs.add(labels.with_name("challenge.dataset.manifest.json"))
        inputs.add(labels.with_name("challenge-descendants.label-manifest.json"))
    try:
        candidate = json.loads(Path(manifest).read_text(encoding="utf-8"))
        for name in ("dataset_manifest", "config_manifest"):
            reference = candidate.get(name)
            if isinstance(reference, dict) and isinstance(reference.get("path"), str):
                path = _resolve_ref(Path(manifest).parent, reference["path"])
                inputs.add(path)
                if name == "dataset_manifest" and path.is_file():
                    dataset = json.loads(path.read_text(encoding="utf-8"))
                    for ref in (
                        dataset.get("inputs", {}).get("labeled_positions"),
                        dataset.get("inputs", {}).get("provenance"),
                        dataset.get("split_membership"),
                        dataset.get("outputs", {}).get("train"),
                        dataset.get("outputs", {}).get("validation"),
                    ):
                        if isinstance(ref, dict) and isinstance(ref.get("path"), str):
                            inputs.add(_resolve_ref(path.parent, ref["path"]))
    except (OSError, UnicodeError, json.JSONDecodeError, AttributeError, TypeError, ValueError):
        pass
    return inputs


def _report_inputs(report: dict[str, Any]) -> set[Path]:
    inputs = {POSITION_SET.resolve(), *(path.resolve() for path in _parity_code_paths())}
    for parent, names in (
        (report.get("candidate", {}), ("checkpoint", "network", "manifest")),
        (report.get("binaries", {}), ("integration", "transition")),
    ):
        for name in names:
            identity = parent.get(name) if isinstance(parent, dict) else None
            if isinstance(identity, dict) and isinstance(identity.get("path"), str):
                inputs.add(Path(identity["path"]).resolve(strict=False))
    for name in ("tool", "position_set", "engine"):
        identity = report.get(name)
        if isinstance(identity, dict) and isinstance(identity.get("path"), str):
            inputs.add(Path(identity["path"]).resolve(strict=False))
    heldout = report.get("heldout")
    if isinstance(heldout, dict):
        for identity in heldout.values():
            if isinstance(identity, dict) and isinstance(identity.get("path"), str):
                inputs.add(Path(identity["path"]).resolve(strict=False))
    return inputs


def _heldout_cases(labels_path: Path, candidate_manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from .dataset import read_dataset
    from .manifest import verify_split_membership

    source_hash = _sha256(labels_path)
    challenge_manifest_path = labels_path.with_name("challenge.dataset.manifest.json")
    challenge_manifest = json.loads(challenge_manifest_path.read_text(encoding="utf-8"))
    if (challenge_manifest.get("kind") != "nnue-held-out-continuation-challenge" or
            challenge_manifest.get("input_sha256") != source_hash or
            challenge_manifest.get("excluded_from_training_and_checkpoint_selection") is not True):
        raise ValueError("held-out challenge manifest does not prove exclusion of this source")
    label_manifest_path = labels_path.with_name("challenge-descendants.label-manifest.json")
    label_manifest = json.loads(label_manifest_path.read_text(encoding="utf-8"))
    if label_manifest.get("output_sha256") != source_hash:
        raise ValueError("held-out label manifest does not match this source")

    dataset_ref = candidate_manifest.get("dataset_manifest")
    if not isinstance(dataset_ref, dict):
        raise ValueError("candidate manifest has no dataset split provenance")
    dataset_path = Path(dataset_ref["path"])
    if not dataset_path.is_file() or _sha256(dataset_path) != dataset_ref.get("sha256"):
        raise ValueError("candidate dataset manifest is unavailable or stale")
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    outputs = dataset.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("candidate dataset manifest has no train/validation outputs")
    train_path = _resolve_ref(dataset_path.parent, outputs.get("train", {}).get("path"))
    validation_path = _resolve_ref(dataset_path.parent, outputs.get("validation", {}).get("path"))
    proof = verify_split_membership(train_path, validation_path, dataset_path)
    train_keys = {record.zobrist for record in read_dataset(train_path)}
    validation_keys = {record.zobrist for record in read_dataset(validation_path)}
    source_ref = dataset.get("inputs", {}).get("labeled_positions")
    if not isinstance(source_ref, dict):
        raise ValueError("candidate split proof has no source positions")
    split_source = _resolve_ref(dataset_path.parent, source_ref.get("path"))
    source_rows: dict[int, dict[str, Any]] = {}
    with split_source.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            source_rows[int(row["zobrist"])] = row
    train_roots = {
        source_rows[key].get("root_game_id", source_rows[key]["game_id"])
        for key in train_keys
    }

    ranked: list[tuple[str, dict[str, Any]]] = []
    with labels_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            board = chess.Board(row["fen"])
            key = _zobrist(board)
            if not board.is_valid() or key != int(row["zobrist"]):
                raise ValueError(f"invalid held-out board or key at line {line_number}")
            parent = chess.Board(row["parent_fen"])
            parent_key = _zobrist(parent)
            if not parent.is_valid() or parent_key != int(row["parent_zobrist"]):
                raise ValueError(f"invalid held-out parent board or key at line {line_number}")
            replay = parent.copy()
            moves = row.get("moves")
            if not isinstance(moves, list) or not moves:
                raise ValueError(f"held-out continuation has no moves at line {line_number}")
            for uci in moves:
                move = chess.Move.from_uci(uci)
                if move not in replay.legal_moves:
                    raise ValueError(f"illegal held-out continuation at line {line_number}")
                replay.push(move)
            if replay.fen() != board.fen():
                raise ValueError(f"held-out continuation FEN mismatch at line {line_number}")
            parent_row = source_rows.get(parent_key)
            if (parent_key not in validation_keys or parent_row is None or
                    parent_key in train_keys):
                raise ValueError("held-out parent is not proven to belong to validation")
            parent_game = parent_row["game_id"]
            parent_root = parent_row.get("root_game_id", parent_game)
            challenge_root = row.get("root_game_id")
            if row["game_id"] != parent_game:
                raise ValueError("held-out game identity does not match its validation parent")
            if challenge_root is not None and challenge_root != parent_root:
                raise ValueError("held-out root-game identity contradicts its validation parent")
            if (key in train_keys or parent_root in train_roots or
                    (challenge_root is not None and challenge_root in train_roots)):
                raise ValueError("held-out continuation has training-key or training-root ancestry")
            ranked.append((hashlib.sha256(str(key).encode("ascii")).hexdigest(), {
                "fen": board.fen(),
                "zobrist": key,
                "zobrist_sha256": hashlib.sha256(str(key).encode("ascii")).hexdigest(),
                "game_id": row["game_id"],
                "root_game_id": challenge_root,
                "root_game_id_source": "challenge-label" if challenge_root is not None else "absent-from-challenge-label",
                "parent_zobrist": parent_key,
                "parent_zobrist_sha256": hashlib.sha256(str(parent_key).encode("ascii")).hexdigest(),
                "parent_game_id": parent_row["game_id"],
                "parent_root_game_id": parent_row.get("root_game_id", parent_row["game_id"]),
                "parent_split_role": "validation",
                "selected_by": "sha256(zobrist_decimal), ascending",
            }))
    if len(ranked) < 16:
        raise ValueError("held-out source has fewer than 16 valid continuations")
    selected = [row for _, row in sorted(ranked)[:16]]
    for row in selected:
        row["id"] = "heldout-" + row["zobrist_sha256"][:16]
    proof_value = {
        "proof_status": "verified",
        "labels": {"path": str(labels_path.resolve()), "sha256": source_hash},
        "challenge_manifest": {"path": str(challenge_manifest_path.resolve()),
                                "sha256": _sha256(challenge_manifest_path)},
        "label_manifest": {"path": str(label_manifest_path.resolve()),
                            "sha256": _sha256(label_manifest_path)},
        "candidate_dataset_manifest": {"path": str(dataset_path), "sha256": _sha256(dataset_path)},
        "candidate_split_source_sha256": proof["source_sha256"],
        "candidate_split_membership_sha256": proof["membership_sha256"],
        "candidate_split_proof_method": proof["proof_method"],
        "candidate_split_source": {"path": str(split_source.resolve()),
                                   "sha256": _sha256(split_source)},
        "candidate_train_nnd": {"path": str(train_path), "sha256": _sha256(train_path)},
        "candidate_validation_nnd": {"path": str(validation_path), "sha256": _sha256(validation_path)},
        "validated_parent_count": len(selected),
        "selected": selected,
    }
    return selected, proof_value


def _valid_tolerance(value: float, label: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} tolerance must be finite and non-negative")
    return value


def _make_model(checkpoint_path: Path):
    try:
        import torch
    except ModuleNotFoundError as error:
        raise RuntimeError("actual candidate parity requires PyTorch") from error
    state, metadata = _load_checkpoint(checkpoint_path)
    config = metadata.get("training_config")
    if not isinstance(config, dict):
        raise ValueError("selected checkpoint is missing training configuration")
    architecture = tuple(int(config[name]) for name in ("feature_count", "accumulator_size", "hidden_size"))
    model = NnueModel(*architecture)
    model.load_state_dict(state)
    model.eval()
    return model, architecture, torch


def run_parity(
    checkpoint: Path,
    network: Path,
    manifest: Path,
    integration_binary: Path,
    transition_binary: Path,
    report_path: Path,
    *,
    heldout_labels: Path | None = None,
    engine: Path | None = None,
    quantization_tolerance: float = QUANTIZATION_TOLERANCE,
    float_tolerance: float = FLOAT_TOLERANCE,
    integer_tolerance: float = INTEGER_TOLERANCE,
    invocation: tuple[str, ...] | None = None,
    invocation_source: str = "reconstructed",
) -> dict[str, Any]:
    """Compare selected checkpoint, payload, C++ inference, and search lifecycle."""
    checkpoint, network, manifest = (Path(p).expanduser().resolve() for p in (checkpoint, network, manifest))
    integration_binary = Path(integration_binary).expanduser().resolve()
    transition_binary = Path(transition_binary).expanduser().resolve()
    report_path = Path(report_path).expanduser().resolve(strict=False)
    protected = {checkpoint, network, manifest, integration_binary, transition_binary}
    if report_path in protected:
        raise ValueError("parity report path aliases an input artifact")
    initial_inputs = _parity_inputs(
        checkpoint, network, manifest, integration_binary, transition_binary,
        heldout_labels, engine,
    )
    validate_artifact_paths(initial_inputs, [report_path])
    report: dict[str, Any] = {
        "parity_report_version": PARITY_REPORT_VERSION,
        "kind": PARITY_REPORT_KIND,
        "status": "failed",
        "required_coverage_satisfied": False,
        "evidence_scope": "raw_network_scores; evaluator terminal/draw/mate semantics are outside this helper",
        "tolerances": {},
        "failures": [],
        "source_closure": _source_closure(),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        tolerances = {
            "quantization_runtime_units": _valid_tolerance(quantization_tolerance, "quantization"),
            "float_runtime_units": _valid_tolerance(float_tolerance, "float"),
            "integer_runtime_units": _valid_tolerance(integer_tolerance, "integer"),
        }
        report["tolerances"] = tolerances
        checkpoint_identity, network_identity, manifest_identity = map(
            _identity, (checkpoint, network, manifest)
        )
        manifest_value = verify_network_manifest(network, manifest, allow_fixture=True)
        declared_checkpoint = manifest_value["checkpoint"]
        if declared_checkpoint.get("sha256") != checkpoint_identity["sha256"]:
            raise ValueError("network manifest checkpoint checksum does not match selected checkpoint")
        if Path(declared_checkpoint["path"]).resolve() != checkpoint:
            raise ValueError("network manifest checkpoint path does not match selected checkpoint")
        header, values = read_weight_file(network)
        fixture = manifest_value.get("compatibility") == "fixture-v1"
        architecture = (header.accumulator_size, header.hidden_size)
        if architecture not in {(4, 4), (64, 16), (256, 32)}:
            raise ValueError(f"unsupported parity architecture {architecture}")
        model, model_architecture, torch = _make_model(checkpoint)
        if model_architecture != (header.feature_count, *architecture):
            raise ValueError("selected checkpoint architecture does not match network payload")
        report["candidate"] = {
            "checkpoint": checkpoint_identity,
            "network": network_identity,
            "manifest": manifest_identity,
            "architecture": {"feature_count": header.feature_count,
                             "accumulator_size": header.accumulator_size,
                             "hidden_size": header.hidden_size},
            "fixture": fixture,
        }
        integration_identity = _identity(integration_binary)
        transition_identity = _identity(transition_binary)
        report["binaries"] = {"integration": integration_identity,
                              "transition": transition_identity}
        report["tool"] = _identity(Path(__file__))

        cases, positions_sha, positions_doc = _load_positions()
        heldout_info: dict[str, Any] = {"proof_status": "unavailable"}
        heldout_cases: list[dict[str, Any]] = []
        if heldout_labels is not None:
            heldout_labels = Path(heldout_labels).expanduser().resolve()
            heldout_cases, heldout_info = _heldout_cases(heldout_labels, manifest_value)
            cases.extend({"id": row["id"], "fen": row["fen"], "coverage": ["heldout_continuations"],
                          "heldout": row} for row in heldout_cases)
        coverage = {name: False for name in REQUIRED_COVERAGE}
        coverage["heldout_continuations"] = len(heldout_cases) == 16 and heldout_info.get("proof_status") == "verified"
        for case in cases:
            for category in case.get("coverage", []):
                if category in coverage:
                    coverage[category] = True
        # The special-move entries include both colors and all four promotion types.
        promotions = [case["id"] for case in cases if "promotions" in case.get("coverage", [])]
        coverage["promotions"] = len(promotions) == 8 and all(
            f"{color}-promotion-{piece}" in promotions
            for color in ("white", "black") for piece in ("queen", "rook", "bishop", "knight")
        )
        report["coverage"] = coverage
        report["heldout"] = heldout_info
        with tempfile.TemporaryDirectory(prefix="nnue-parity-") as temporary:
            temp = Path(temporary)
            cases_path = temp / "cases.tsv"
            rows = []
            maximum_quantization_delta = 0.0
            with torch.no_grad():
                for case in cases:
                    board = chess.Board(case["fen"])
                    white, black = feature_indices(board)
                    checkpoint_score = float(model([white], [black], bool(board.turn)).item()) * header.output_scale
                    exported_score = evaluate_exported(header, values, board)
                    delta = exported_score - checkpoint_score
                    maximum_quantization_delta = max(maximum_quantization_delta, abs(delta))
                    rows.append({"id": case["id"], "fen": board.fen(),
                                 "checkpoint_score": checkpoint_score,
                                 "payload_score": exported_score,
                                 "quantization_delta": delta,
                                 "coverage": case.get("coverage", []),
                                 **({"heldout": case["heldout"]} if "heldout" in case else {})})
            cases_path.write_text("".join(f"{row['payload_score']:.9f}\t{row['fen']}\n" for row in rows), encoding="utf-8")
            report["position_set"] = {
                "version": POSITIONS_VERSION,
                "path": str(POSITION_SET.resolve()),
                "sha256": positions_sha,
                "seed": positions_doc["seed"],
                "case_count": len(rows),
                "selected_case_ids": [row["id"] for row in rows],
                "cases": rows,
            }
            report["quantization"] = {
                "max_absolute_delta_runtime_units": maximum_quantization_delta,
                "tolerance_runtime_units": tolerances["quantization_runtime_units"],
                "status": "passed" if maximum_quantization_delta <= tolerances["quantization_runtime_units"] else "failed",
            }
            try:
                integration_result = subprocess.run(
                    [str(integration_binary), str(network), str(cases_path),
                     str(tolerances["float_runtime_units"]),
                     str(tolerances["integer_runtime_units"])],
                    text=True, capture_output=True, timeout=MAX_SUBPROCESS_SECONDS, check=False,
                )
                report["integration"] = {
                    "returncode": integration_result.returncode,
                    "stdout": integration_result.stdout.strip(),
                    "stderr": integration_result.stderr.strip(),
                    "float_tolerance_runtime_units": tolerances["float_runtime_units"],
                    "integer_tolerance_runtime_units": tolerances["integer_runtime_units"],
                    "measured_max_drift_runtime_units": None,
                    "status": "passed" if integration_result.returncode == 0 else "failed",
                }
            except subprocess.TimeoutExpired as error:
                report["integration"] = {"status": "failed", "returncode": None,
                                          "failure": f"timed out after {MAX_SUBPROCESS_SECONDS}s",
                                          "stdout": str(error.stdout or ""), "stderr": str(error.stderr or "")}
            try:
                transition_result = subprocess.run(
                    [str(transition_binary), str(network)], text=True, capture_output=True,
                    timeout=MAX_SUBPROCESS_SECONDS, check=False,
                )
                combined = transition_result.stdout + "\n" + transition_result.stderr
                search_parity = "search_integrated_incremental" in combined and "pass" in combined
                report["transition"] = {
                    "returncode": transition_result.returncode,
                    "stdout": transition_result.stdout.strip(),
                    "stderr": transition_result.stderr.strip(),
                    "candidate_search_rebuild_parity": search_parity,
                    "status": "passed" if transition_result.returncode == 0 and search_parity else "failed",
                }
            except subprocess.TimeoutExpired as error:
                report["transition"] = {"status": "failed", "returncode": None,
                                         "failure": f"timed out after {MAX_SUBPROCESS_SECONDS}s",
                                         "stdout": str(error.stdout or ""), "stderr": str(error.stderr or "")}

        if engine is not None:
            engine = Path(engine).expanduser().resolve()
            engine_identity = _identity(engine)
            try:
                from chess import engine as chess_engine
                from training.uci_activation import verify_engine_activation
                process = chess_engine.SimpleEngine.popen_uci(str(engine), timeout=5.0)
                try:
                    process.configure({"NNUEFile": str(network)})
                    activation = verify_engine_activation(process, network, timeout=5.0)
                finally:
                    process.quit()
            except Exception as error:
                activation = {"status": "failed", "failure": f"{type(error).__name__}: {error}"}
            report["engine"] = {**engine_identity, "activation": activation}
        else:
            report["engine"] = None
        run_inputs = {"checkpoint": checkpoint, "network": network, "manifest": manifest,
                      "integration_binary": integration_binary, "transition_binary": transition_binary,
                      "position_set": POSITION_SET}
        if heldout_labels is not None:
            run_inputs["heldout_labels"] = Path(heldout_labels)
            run_inputs["heldout_challenge_manifest"] = Path(heldout_labels).with_name("challenge.dataset.manifest.json")
            run_inputs["heldout_label_manifest"] = Path(heldout_labels).with_name("challenge-descendants.label-manifest.json")
        if engine is not None:
            run_inputs["engine"] = Path(engine)
        report["run_record"] = build_run_record(
            tool="nnue-candidate-parity-v1",
            config={"quantization_tolerance": tolerances["quantization_runtime_units"],
                    "float_tolerance": tolerances["float_runtime_units"],
                    "integer_tolerance": tolerances["integer_runtime_units"],
                    "max_subprocess_seconds": MAX_SUBPROCESS_SECONDS},
            invocation=invocation or ("run_parity", str(checkpoint), str(network), str(manifest),
                                      str(integration_binary), str(transition_binary), str(report_path)),
            invocation_source=invocation_source, input_paths=run_inputs,
            code_paths=_parity_code_paths(),
        )
        complete = (not fixture and architecture in {(64, 16), (256, 32)} and
                    all(coverage.values()) and heldout_info.get("proof_status") == "verified")
        report["required_coverage_satisfied"] = complete
        report["status"] = "passed" if (
            report["quantization"]["status"] == "passed" and
            report.get("integration", {}).get("status") == "passed" and
            report.get("transition", {}).get("status") == "passed" and
            (report.get("engine") is None or report["engine"]["activation"].get("status") == "confirmed")
        ) else "failed"
        if report["status"] == "passed" and not complete:
            report["evidence_scope"] += "; diagnostic parity passed, production required coverage incomplete"
    except Exception as error:
        report["failures"].append(f"{type(error).__name__}: {error}")
    finally:
        try:
            report["report_sha256"] = _canonical_hash(report)
            validate_artifact_paths(initial_inputs | _report_inputs(report), [report_path])
            descriptor, staged_name = tempfile.mkstemp(
                prefix=f".{report_path.name}.", suffix=".tmp", dir=report_path.parent
            )
            os.close(descriptor)
            staged_report = Path(staged_name)
            try:
                staged_report.write_text(
                    json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                publish_artifacts([(staged_report, report_path)], manifest_last=report_path)
            finally:
                staged_report.unlink(missing_ok=True)
        except Exception as write_error:
            raise RuntimeError(f"unable to write parity evidence to {report_path}: {write_error}") from write_error
    return report


def verify_parity_report(
    report_path: Path,
    candidate_manifest: Path,
    *,
    integration_binary: Path | None = None,
    transition_binary: Path | None = None,
    engine_binary: Path | None = None,
) -> dict[str, Any]:
    """Reject stale, failed, fixture, or incomplete parity evidence for a gate."""
    report_path, candidate_manifest = Path(report_path).resolve(), Path(candidate_manifest).resolve()
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"parity report is missing or invalid: {report_path}") from error
    if (not isinstance(report, dict) or report.get("parity_report_version") != PARITY_REPORT_VERSION
            or report.get("kind") != PARITY_REPORT_KIND):
        raise ValueError("unsupported parity report schema")
    reported_hash = report.get("report_sha256")
    unhashed = dict(report)
    unhashed.pop("report_sha256", None)
    if not isinstance(reported_hash, str) or reported_hash != _canonical_hash(unhashed):
        raise ValueError("parity report digest does not match its contents")
    if report.get("status") != "passed":
        raise ValueError("candidate parity report failed")
    if report.get("required_coverage_satisfied") is not True:
        raise ValueError("candidate parity required coverage is incomplete")
    candidate = report.get("candidate")
    if not isinstance(candidate, dict) or candidate.get("fixture") is True:
        raise ValueError("fixture parity evidence cannot satisfy the production gate")
    manifest = verify_network_manifest(
        Path(json.loads(candidate_manifest.read_text())["network"]["path"]), candidate_manifest
    )
    for key, path in (("checkpoint", Path(manifest["checkpoint"]["path"])),
                      ("network", Path(manifest["network"]["path"])),
                      ("manifest", candidate_manifest)):
        identity = candidate.get(key)
        if not isinstance(identity, dict) or identity.get("path") != str(path.resolve()) or identity.get("sha256") != _sha256(path):
            raise ValueError(f"parity report candidate {key} identity is stale or mismatched")
    if manifest["checkpoint"].get("sha256") != candidate["checkpoint"]["sha256"]:
        raise ValueError("network manifest checkpoint checksum does not match parity report")
    architecture = candidate.get("architecture")
    if not isinstance(architecture, dict) or (
        architecture.get("accumulator_size"), architecture.get("hidden_size")
    ) not in {(64, 16), (256, 32)}:
        raise ValueError("production parity requires supported full-width architecture")
    tolerances = report.get("tolerances")
    ceilings = {"quantization_runtime_units": QUANTIZATION_TOLERANCE,
                "float_runtime_units": FLOAT_TOLERANCE,
                "integer_runtime_units": INTEGER_TOLERANCE}
    if not isinstance(tolerances, dict):
        raise ValueError("parity report tolerances are missing")
    try:
        normalized = {name: float(tolerances[name]) for name in ceilings}
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("parity report tolerances are invalid") from error
    if any(not math.isfinite(value) or value < 0 or value > ceilings[name]
           for name, value in normalized.items()):
        raise ValueError("parity report tolerances exceed required limits")
    coverage = report.get("coverage")
    if not isinstance(coverage, dict) or any(coverage.get(name) is not True for name in REQUIRED_COVERAGE):
        raise ValueError("parity report required coverage is missing")
    heldout = report.get("heldout")
    if not isinstance(heldout, dict) or heldout.get("proof_status") != "verified" or len(heldout.get("selected", [])) != 16:
        raise ValueError("parity report held-out lineage proof is incomplete")
    for name in ("labels", "challenge_manifest", "label_manifest", "candidate_dataset_manifest",
                 "candidate_split_source", "candidate_train_nnd", "candidate_validation_nnd"):
        identity = heldout.get(name)
        if (not isinstance(identity, dict) or not isinstance(identity.get("path"), str) or
                not Path(identity["path"]).is_file() or
                identity.get("sha256") != _sha256(Path(identity["path"]))):
            raise ValueError(f"parity report held-out input {name} is stale")
    for field, path in (("integration", integration_binary), ("transition", transition_binary)):
        identity = report.get("binaries", {}).get(field)
        if not isinstance(identity, dict) or identity.get("path") != str(Path(identity.get("path", "")).resolve()):
            raise ValueError(f"parity report {field} binary identity is invalid")
        if path is not None and (identity["path"] != str(Path(path).resolve()) or identity["sha256"] != _sha256(Path(path))):
            raise ValueError(f"parity report {field} binary is stale or mismatched")
        if not Path(identity["path"]).is_file() or identity["sha256"] != _sha256(Path(identity["path"])):
            raise ValueError(f"parity report {field} binary is stale")
    if (report.get("integration", {}).get("status") != "passed" or
            report.get("transition", {}).get("status") != "passed" or
            report.get("transition", {}).get("candidate_search_rebuild_parity") is not True or
            report.get("quantization", {}).get("status") != "passed"):
        raise ValueError("parity report contains a failed comparison")
    quantization = report["quantization"]
    try:
        measured = float(quantization["max_absolute_delta_runtime_units"])
        bound = float(quantization["tolerance_runtime_units"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("parity report has no quantified quantization drift") from error
    if (not math.isfinite(measured) or not math.isfinite(bound) or measured > bound or
            bound != normalized["quantization_runtime_units"]):
        raise ValueError("parity report quantization drift exceeds its tolerance")
    tool = report.get("tool")
    tool_path = Path(__file__).resolve()
    if (not isinstance(tool, dict) or tool.get("path") != str(tool_path) or
            tool.get("sha256") != _sha256(tool_path)):
        raise ValueError("parity helper source identity is stale")
    closure = report.get("source_closure")
    current_closure = _source_closure()
    if not isinstance(closure, dict) or closure.get("code") != current_closure["code"]:
        raise ValueError("parity behavior source closure is stale")
    if closure.get("dependencies") != current_closure["dependencies"]:
        raise ValueError("parity dependency versions are stale")
    run = report.get("run_record")
    if (not isinstance(run, dict) or run.get("tool") != "nnue-candidate-parity-v1" or
            run.get("code") != {str(path.resolve()): current_closure["code"][
                str(path.relative_to(Path(__file__).resolve().parents[2]))] for path in _parity_code_paths()} or
            run.get("dependencies") != current_closure["dependencies"]):
        raise ValueError("parity run record source or dependency identity is stale")
    position_set = report.get("position_set")
    if (not isinstance(position_set, dict) or
            position_set.get("path") != str(POSITION_SET.resolve()) or
            position_set.get("sha256") != _sha256(POSITION_SET)):
        raise ValueError("parity position set identity is stale")
    engine = report.get("engine")
    if engine_binary is not None:
        expected_engine = Path(engine_binary).resolve()
        if (not isinstance(engine, dict) or engine.get("path") != str(expected_engine) or
                engine.get("sha256") != _sha256(expected_engine) or
                engine.get("activation", {}).get("status") != "confirmed"):
            raise ValueError("parity report engine identity or candidate activation is invalid")
    elif isinstance(engine, dict):
        if not Path(engine["path"]).is_file() or engine.get("sha256") != _sha256(Path(engine["path"])) or engine.get("activation", {}).get("status") != "confirmed":
            raise ValueError("parity report engine activation is stale")
    if engine_binary is not None or isinstance(engine, dict):
        activation = engine.get("activation", {}) if isinstance(engine, dict) else {}
        if (activation.get("evaluator") != "nnue" or
                activation.get("network_sha256") != candidate["network"]["sha256"] or
                not isinstance(activation.get("build_type"), str) or
                not isinstance(activation.get("build_identity"), str) or
                len(activation["build_identity"]) != 64):
            raise ValueError("parity report lacks confirmed candidate evaluator build identity")
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("network", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("integration_binary", type=Path)
    parser.add_argument("transition_binary", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--heldout-labels", type=Path)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--quantization-tolerance", type=float, default=QUANTIZATION_TOLERANCE)
    parser.add_argument("--float-tolerance", type=float, default=FLOAT_TOLERANCE)
    parser.add_argument("--integer-tolerance", type=float, default=INTEGER_TOLERANCE)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = run_parity(
        args.checkpoint, args.network, args.manifest, args.integration_binary,
        args.transition_binary, args.report, heldout_labels=args.heldout_labels,
        engine=args.engine, quantization_tolerance=args.quantization_tolerance,
        float_tolerance=args.float_tolerance, integer_tolerance=args.integer_tolerance,
        invocation=tuple(sys.argv if argv is None else argv), invocation_source="captured",
    )
    print(json.dumps({"status": report["status"],
                      "required_coverage_satisfied": report["required_coverage_satisfied"],
                      "report": str(args.report.resolve()),
                      "failures": report["failures"]}, sort_keys=True))
    return 0 if report["status"] == "passed" and report["required_coverage_satisfied"] else 1


if __name__ == "__main__":
    sys.exit(main())
