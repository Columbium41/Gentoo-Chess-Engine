"""Color-swap/rank-mirror symmetry: unit-labelled reporting, frozen probes, and
training-only augmentation that preserves the original game/root split.

The transform swaps piece colors, mirrors ranks (square ^ 56), swaps the
side to move, swaps white/black castling rights, and mirrors the en passant
square. The side-to-move normalized target is unchanged: the mirrored side to
move stands exactly where the original side to move stood.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import chess

from .dataset import PositionRecord, _board_from_record, read_dataset, write_dataset
from .features import feature_indices
from .sample_positions import zobrist_key
from ..artifacts import publish_artifacts, validate_artifact_paths
from ..run_record import build_run_record

MIRROR_TRANSFORM = "color_swap_rank_mirror"
TARGET_MAPPING = "unchanged side-to-move normalized target under color swap and rank mirror"
PROBE_VERSION = 1
DEFAULT_MIRROR_TOLERANCE_RUNTIME_UNITS = 2.0
# Castling bits: 1=white O-O, 2=white O-O-O, 4=black O-O, 8=black O-O-O.
_CASTLING_SWAP = {1: 4, 2: 8, 4: 1, 8: 2}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _code_paths():
    root = Path(__file__).resolve().parents[2]
    return tuple(root / relative for relative in (
        "training/nnue/mirror_augment.py", "training/nnue/prepare_experiment.py",
        "training/nnue/dataset.py", "training/nnue/manifest.py",
        "training/nnue/features.py", "training/nnue/sample_positions.py",
        "training/nnue/validate.py", "training/nnue/model.py", "training/nnue/spec.py",
        "training/artifacts.py", "training/run_record.py",
    ))


def mirror_record(record: PositionRecord) -> PositionRecord:
    """Return the color-swapped, rank-mirrored record with an unchanged STM target."""
    squares = bytearray(64)
    for square, code in enumerate(record.board):
        if code:
            squares[square ^ 56] = code + 6 if code <= 6 else code - 6
    rights = 0
    for bit, swapped in _CASTLING_SWAP.items():
        if record.castling_rights & bit:
            rights |= swapped
    en_passant = -1 if record.en_passant_square == -1 else record.en_passant_square ^ 56
    mirrored = PositionRecord(0, bytes(squares), 1 - int(record.side_to_move), rights,
                              en_passant, record.ply, record.target, record.source)
    key = zobrist_key(_board_from_record(mirrored))
    return PositionRecord(key, mirrored.board, mirrored.side_to_move, mirrored.castling_rights,
                          mirrored.en_passant_square, mirrored.ply, mirrored.target, mirrored.source)


def mirror_label_row(row: dict, source_zobrist: int | None = None) -> dict:
    """Mirror one labeled JSONL row; game/root/cluster, ply, and target labels are kept."""
    board = chess.Board(row["fen"])
    mirrored = board.mirror()
    result = dict(row)
    result["fen"] = mirrored.fen(en_passant="fen")
    result["zobrist"] = zobrist_key(mirrored)
    result["augmentation"] = {"transform": MIRROR_TRANSFORM,
                              "source_zobrist": int(row["zobrist"] if source_zobrist is None
                                                    else source_zobrist),
                              "target_mapping": TARGET_MAPPING}
    return result


def output_scale_from_config(config: dict) -> float | None:
    """Runtime output scale implied by a checkpoint: export requires target_scale == 1/output_scale."""
    scale = config.get("dataset_target_scale") if isinstance(config, dict) else None
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        return None
    scale = float(scale)
    return 1.0 / scale if math.isfinite(scale) and scale > 0 else None


def mirror_delta_summary(deltas, output_scale: float | None,
                         tolerance_runtime: float | None = DEFAULT_MIRROR_TOLERANCE_RUNTIME_UNITS):
    """Summarize |f(x) - f(mirror(x))| in normalized and runtime units and apply the tolerance."""
    deltas = [float(value) for value in deltas]
    if not deltas:
        return {"count": 0}
    mean, peak = sum(deltas) / len(deltas), max(deltas)
    result = {
        "count": len(deltas),
        # Legacy keys keep their historical (normalized) meaning.
        "mean_abs_delta": mean, "max_abs_delta": peak,
        "target_mapping": TARGET_MAPPING,
        "units": {"normalized": "model output in normalized evaluator units (training target scale)",
                  "runtime": "normalized * output_scale (NNUE runtime units, not classical centipawns)"},
        "normalized": {"mean_abs_delta": mean, "max_abs_delta": peak},
        "output_scale": output_scale,
        "output_scale_source": "1 / checkpoint dataset_target_scale (export enforces the inverse)",
    }
    if output_scale is None:
        result["runtime"] = None
        result["tolerance"] = {"runtime_units": tolerance_runtime, "status": "not_evaluated",
                               "reason": "checkpoint does not declare dataset_target_scale"}
        return result
    runtime = [value * output_scale for value in deltas]
    result["runtime"] = {"mean_abs_delta": mean * output_scale, "max_abs_delta": peak * output_scale}
    if tolerance_runtime is None:
        result["tolerance"] = {"runtime_units": None, "status": "not_evaluated",
                               "reason": "no runtime-unit tolerance declared"}
        return result
    exceeding = sum(value > tolerance_runtime for value in runtime)
    result["tolerance"] = {
        "runtime_units": float(tolerance_runtime),
        "rule": "every probe |delta_runtime| <= tolerance",
        "exceeding": exceeding,
        "within": len(runtime) - exceeding,
        "status": "pass" if exceeding == 0 else "fail",
    }
    return result


def _predict(model, board) -> float:
    import torch
    white, black = feature_indices(board)
    with torch.no_grad():
        return float(model([white], [black], board.turn).item())


def freeze_mirror_probes(datasets: dict[str, Path], limit: int = 256) -> dict:
    """Freeze the first ``limit`` records of each dataset (the audit's mirror selection)."""
    if limit < 1:
        raise ValueError("probe limit must be positive")
    sets = {}
    for name, path in datasets.items():
        path = Path(path)
        probes = []
        for index, record in enumerate(read_dataset(path)):
            if index >= limit:
                break
            board = _board_from_record(record)
            mirrored = board.mirror()
            check = mirror_record(record)
            if check.zobrist != zobrist_key(mirrored):
                raise ValueError("record mirror disagrees with python-chess board.mirror()")
            probes.append({"index": index, "zobrist": record.zobrist,
                           "fen": board.fen(en_passant="fen"),
                           "side_to_move": "white" if record.side_to_move else "black",
                           "target": float(record.target),
                           "mirrored_zobrist": check.zobrist,
                           "mirrored_fen": mirrored.fen(en_passant="fen")})
        sets[name] = {"path": str(path.resolve()), "sha256": _sha256(path),
                      "selection": f"first {limit} records in file order (audit color_mirror selection)",
                      "count": len(probes), "probes": probes,
                      "probes_sha256": _canonical_sha256(probes)}
    document = {"probe_version": PROBE_VERSION, "transform": MIRROR_TRANSFORM,
                "target_mapping": TARGET_MAPPING, "limit": limit, "sets": sets}
    document["content_sha256"] = _canonical_sha256(document)
    return document


def verify_probe_document(document: dict) -> None:
    body = {key: value for key, value in document.items() if key != "content_sha256"}
    if _canonical_sha256(body) != document.get("content_sha256"):
        raise ValueError("mirror probe document content hash mismatch")
    for name, item in document["sets"].items():
        if _canonical_sha256(item["probes"]) != item["probes_sha256"]:
            raise ValueError(f"mirror probe set {name} hash mismatch")
        for probe in item["probes"]:
            board = chess.Board(probe["fen"])
            mirrored = chess.Board(probe["mirrored_fen"])
            if (zobrist_key(board) != probe["zobrist"] or zobrist_key(mirrored) != probe["mirrored_zobrist"]
                    or zobrist_key(board.mirror()) != probe["mirrored_zobrist"]):
                raise ValueError(f"mirror probe set {name} has an inconsistent position")


def evaluate_mirror_probes(model, document: dict, output_scale: float | None,
                           tolerance_runtime: float | None = DEFAULT_MIRROR_TOLERANCE_RUNTIME_UNITS):
    verify_probe_document(document)
    result = {"probe_content_sha256": document["content_sha256"]}
    for name, item in document["sets"].items():
        deltas, by_color = [], {"white": [], "black": []}
        for probe in item["probes"]:
            delta = abs(_predict(model, chess.Board(probe["fen"]))
                        - _predict(model, chess.Board(probe["mirrored_fen"])))
            deltas.append(delta)
            by_color[probe["side_to_move"]].append(delta)
        summary = mirror_delta_summary(deltas, output_scale, tolerance_runtime)
        summary["by_original_side_to_move"] = {
            color: mirror_delta_summary(values, output_scale, tolerance_runtime)
            for color, values in by_color.items()}
        summary["probes_sha256"] = item["probes_sha256"]
        result[name] = summary
    return result


def _raw_rows(labels: Path) -> dict[int, dict]:
    rows = {}
    with Path(labels).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("zobrist")
            if key in rows:
                raise ValueError(f"duplicate labeled source key at line {line_number}")
            rows[key] = row
    return rows


def augment_training_records(train_records, excluded_keys):
    """Interleave each training record with its mirror; skip mirrors that collide.

    Returns ``(records, pairs, skipped)`` where ``pairs`` maps mirrored key to
    source key. A mirror is skipped when its key already exists anywhere in the
    source (train or validation) or in an excluded heldout set, so no held-out
    position can enter training and no original label is overwritten.
    """
    train_records = list(train_records)
    excluded = set(excluded_keys) | {record.zobrist for record in train_records}
    output, pairs = [], {}
    skipped = {"collides_with_source_or_heldout": 0}
    for record in train_records:
        output.append(record)
        mirrored = mirror_record(record)
        if mirrored.zobrist in excluded or mirrored.zobrist in pairs:
            skipped["collides_with_source_or_heldout"] += 1
            continue
        pairs[mirrored.zobrist] = record.zobrist
        output.append(mirrored)
    return output, pairs, skipped


def prepare_mirror_augmented_dataset(labels: Path, provenance: Path, reference_train: Path,
                                     reference_validation: Path, output_dir: Path, *,
                                     reference_manifest: Path | None = None,
                                     excluded_heldouts: dict[str, Path] | None = None,
                                     invocation: tuple[str, ...] | None = None,
                                     invocation_source: str = "reconstructed"):
    """Publish a mirror-augmented training NND; validation stays byte-identical."""
    from .manifest import _load_json
    from .prepare_experiment import (_load_source, _membership_from_reference,
                                     _temporary_path, prepare_fixed_split)
    labels, provenance = Path(labels), Path(provenance)
    reference_train, reference_validation = Path(reference_train), Path(reference_validation)
    output_dir = Path(output_dir)
    heldouts = {name: Path(path) for name, path in (excluded_heldouts or {}).items()}
    info, _, records, _ = _load_source(labels, provenance)
    roles = _membership_from_reference(reference_train, reference_validation)
    if set(records) != set(roles):
        raise ValueError("source keys differ from the fixed reference split")
    split_template = None
    if reference_manifest is not None:
        reference = _load_json(Path(reference_manifest))
        for name, path in (("train", reference_train), ("validation", reference_validation)):
            expected = reference.get("outputs", {}).get(name, {}).get("sha256")
            if expected is not None and _sha256(path) != expected:
                raise ValueError(f"reference {name} dataset does not match its manifest")
        if isinstance(reference.get("split"), dict):
            split_template = dict(reference["split"])
            split_template["reference_manifest_sha256"] = _sha256(Path(reference_manifest))
            split_template["reference_manifest_path"] = str(Path(reference_manifest).resolve())
            outputs_ref = reference.get("outputs", {})
            split_template["reference_dataset_hashes"] = {
                name: outputs_ref.get(name, {}).get("sha256") for name in ("train", "validation")
                if isinstance(outputs_ref.get(name), dict)}
    excluded = set(records)
    heldout_counts = {}
    for name, path in heldouts.items():
        keys = {record.zobrist for record in read_dataset(path)}
        heldout_counts[name] = {"path": str(path.resolve()), "sha256": _sha256(path),
                                "records": len(keys)}
        excluded |= keys
    train_records = list(read_dataset(reference_train))
    augmented, pairs, skipped = augment_training_records(train_records, excluded)
    rows = _raw_rows(labels)
    if set(rows) != set(records):
        raise ValueError("raw labeled rows do not match validated source keys")

    source_out = output_dir / "mirror.labeled.jsonl"
    provenance_out = output_dir / "mirror.labeled.manifest.json"
    train_out, validation_out = output_dir / "train.nnd", output_dir / "validation.nnd"
    manifest_out, policy_out = output_dir / "dataset.manifest.json", output_dir / "augmentation.json"
    membership_out = manifest_out.with_name("dataset.manifest.membership.json")
    outputs = (source_out, provenance_out, train_out, validation_out, manifest_out,
               membership_out, policy_out)
    inputs = (labels, provenance, reference_train, reference_validation, *heldouts.values(),
              *((Path(reference_manifest),) if reference_manifest is not None else ()), *_code_paths())
    validate_artifact_paths(inputs, outputs)
    output_dir.mkdir(parents=True, exist_ok=True)
    staged_source, staged_provenance = _temporary_path(source_out), _temporary_path(provenance_out)
    staged_policy = _temporary_path(policy_out)
    staged_train = _temporary_path(output_dir / ".mirror-reference-train.nnd")
    try:
        with labels.open("rb") as source, staged_source.open("wb") as output:
            for line in source:
                if line.strip():
                    output.write(line if line.endswith(b"\n") else line + b"\n")
            for mirrored_key, source_key in pairs.items():
                row = mirror_label_row(rows[source_key], source_key)
                if row["zobrist"] != mirrored_key:
                    raise ValueError("label-row mirror disagrees with NND record mirror")
                output.write((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))
        revised = dict(info)
        revised["record_count"] = len(records) + len(pairs)
        revised["output_sha256"] = _sha256(staged_source)
        revised["outputs"] = {"positions": {"path": str(source_out.resolve()),
                                             "sha256": revised["output_sha256"]}}
        revised["experiment_source"] = {"path": str(labels.resolve()), "sha256": _sha256(labels),
                                        "provenance_sha256": _sha256(provenance)}
        staged_provenance.write_text(json.dumps(revised, indent=2, sort_keys=True) + "\n")
        write_dataset(staged_train, augmented)
        policy = {
            "policy": "training_only_color_swap_rank_mirror", "transform": MIRROR_TRANSFORM,
            "target_mapping": TARGET_MAPPING,
            "membership": "each mirror inherits its source row's game_id/root_game_id/opening_cluster_id",
            "ordering": "each training record immediately followed by its mirror (reference order)",
            "fields": {"ply": "unchanged", "source": "unchanged", "teacher labels": "copied (STM)",
                       "castling": "white/black rights swapped", "en_passant": "square ^ 56",
                       "side_to_move": "swapped"},
            "source_train_records": len(train_records), "mirrored_records": len(pairs),
            "output_train_records": len(augmented), "skipped": skipped,
            "excluded_heldouts": heldout_counts,
            "validation_records": sum(role == "validation" for role in roles.values()),
            "source_labels_sha256": _sha256(labels), "source_provenance_sha256": _sha256(provenance),
            "reference_train_sha256": _sha256(reference_train),
            "validation_reference_sha256": _sha256(reference_validation),
            "augmented_source_sha256": _sha256(staged_source),
            "augmented_train_sha256": _sha256(staged_train),
            "mirror_pairs_sha256": _canonical_sha256(sorted([m, s] for m, s in pairs.items())),
        }
        staged_policy.write_text(json.dumps(policy, indent=2, sort_keys=True) + "\n")
        result = prepare_fixed_split(
            staged_source, staged_provenance, staged_train, reference_validation,
            train_out, validation_out, manifest_out, membership_out,
            manifest_fields={"data_policy": {**{k: policy[k] for k in (
                "policy", "transform", "target_mapping", "mirrored_records", "skipped")},
                "augmentation_sha256": _sha256(staged_policy),
                "augmentation_path": str(policy_out.resolve())}},
            extra_artifacts=[(staged_source, source_out), (staged_provenance, provenance_out),
                             (staged_policy, policy_out)],
            input_paths_extra=(labels, provenance, reference_train, *heldouts.values(),
                               *((Path(reference_manifest),) if reference_manifest is not None else ())),
            source_identity=(source_out, provenance_out), reference_split=split_template,
            invocation=invocation or ("prepare_mirror_augmented_dataset", str(labels),
                                      str(provenance), str(reference_train),
                                      str(reference_validation), str(output_dir)),
            invocation_source=invocation_source)
        if _sha256(validation_out) != _sha256(reference_validation):
            raise ValueError("augmentation changed the validation dataset")
        return result
    finally:
        for temporary in (staged_source, staged_provenance, staged_policy, staged_train):
            temporary.unlink(missing_ok=True)


def compare_checkpoints(checkpoints: dict[str, Path], heldouts: dict[str, Path],
                        probes_path: Path, tolerance_runtime: float = DEFAULT_MIRROR_TOLERANCE_RUNTIME_UNITS,
                        *, invocation: tuple[str, ...] | None = None,
                        invocation_source: str = "reconstructed"):
    """Same-heldout metrics (overall and by side to move) plus frozen-probe mirror deltas."""
    import torch
    from .model import NnueModel
    from .validate import validate_model
    probes = json.loads(Path(probes_path).read_text(encoding="utf-8"))
    keep = ("count", "mse", "mae", "bias", "sign_accuracy")
    result = {"heldouts": {name: {"path": str(Path(p).resolve()), "sha256": _sha256(p)}
                           for name, p in heldouts.items()},
              "probes": {"path": str(Path(probes_path).resolve()), "sha256": _sha256(probes_path),
                         "content_sha256": probes.get("content_sha256")},
              "checkpoints": {}}
    for label, path in checkpoints.items():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        config = saved["config"]
        model = NnueModel(config["feature_count"], config["accumulator_size"], config["hidden_size"])
        model.load_state_dict(saved["model_state_dict"]); model.eval()
        entry = {"path": str(Path(path).resolve()), "sha256": _sha256(path), "epoch": saved.get("epoch"),
                 "config": config, "dataset_manifest_sha256": saved.get("dataset_manifest_sha256"),
                 "metrics": {}}
        for name, heldout in heldouts.items():
            metrics = validate_model(heldout, model, config)
            entry["metrics"][name] = {**{k: metrics[k] for k in keep},
                                      "by_color": {color: {k: value[k] for k in keep if k in value}
                                                   for color, value in metrics["by_color"].items()}}
        entry["mirror"] = evaluate_mirror_probes(model, probes, output_scale_from_config(config),
                                                 tolerance_runtime)
        result["checkpoints"][label] = entry
    result["run_record"] = build_run_record(
        tool="nnue-mirror-compare-v1", config={"tolerance_runtime_units": tolerance_runtime,
                                               "checkpoints": list(checkpoints), "heldouts": list(heldouts)},
        invocation=invocation or ("compare_checkpoints",), invocation_source=invocation_source,
        input_paths={**{f"checkpoint_{k}": Path(v) for k, v in checkpoints.items()},
                     **{f"heldout_{k}": Path(v) for k, v in heldouts.items()},
                     "probes": Path(probes_path)},
        code_paths=_code_paths())
    return result


def _named_paths(items, flag):
    result = {}
    for item in items:
        name, separator, path = item.partition("=")
        if not separator or not name or name in result:
            raise ValueError(f"{flag} must be unique NAME=PATH")
        result[name] = Path(path)
    return result


def _write_json(path: Path, value) -> None:
    from .prepare_experiment import _temporary_path
    temporary = _temporary_path(Path(path))
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        publish_artifacts(((temporary, Path(path)),))
    finally:
        temporary.unlink(missing_ok=True)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze-probes")
    freeze.add_argument("--dataset", action="append", default=[], metavar="NAME=PATH", required=True)
    freeze.add_argument("--limit", type=int, default=256)
    freeze.add_argument("--output", type=Path, required=True)
    augment = sub.add_parser("augment")
    for name in ("labels", "provenance", "reference_train", "reference_validation", "output_dir"):
        augment.add_argument(name, type=Path)
    augment.add_argument("--reference-manifest", type=Path)
    augment.add_argument("--exclude-heldout", action="append", default=[], metavar="NAME=PATH")
    compare = sub.add_parser("compare")
    compare.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH", required=True)
    compare.add_argument("--heldout", action="append", default=[], metavar="NAME=PATH", required=True)
    compare.add_argument("--probes", type=Path, required=True)
    compare.add_argument("--tolerance-runtime-units", type=float,
                         default=DEFAULT_MIRROR_TOLERANCE_RUNTIME_UNITS)
    compare.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    invocation = tuple(sys.argv if argv is None else argv)
    try:
        if args.command == "freeze-probes":
            datasets = _named_paths(args.dataset, "--dataset")
            validate_artifact_paths(tuple(datasets.values()), (args.output,))
            _write_json(args.output, freeze_mirror_probes(datasets, args.limit))
        elif args.command == "augment":
            prepare_mirror_augmented_dataset(
                args.labels, args.provenance, args.reference_train, args.reference_validation,
                args.output_dir, reference_manifest=args.reference_manifest,
                excluded_heldouts=_named_paths(args.exclude_heldout, "--exclude-heldout"),
                invocation=invocation, invocation_source="captured")
        else:
            checkpoints = _named_paths(args.checkpoint, "--checkpoint")
            heldouts = _named_paths(args.heldout, "--heldout")
            validate_artifact_paths((*checkpoints.values(), *heldouts.values(), args.probes),
                                    (args.output,))
            report = compare_checkpoints(checkpoints, heldouts, args.probes,
                                         args.tolerance_runtime_units, invocation=invocation,
                                         invocation_source="captured")
            _write_json(args.output, report)
    except (OSError, ValueError, KeyError) as error:
        print(f"mirror augmentation failed: {error}", file=sys.stderr)
        return 1
    print(f"mirror {args.command}: done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["augment_training_records", "compare_checkpoints", "evaluate_mirror_probes",
           "freeze_mirror_probes", "main", "mirror_delta_summary", "mirror_label_row",
           "mirror_record", "output_scale_from_config", "prepare_mirror_augmented_dataset"]
