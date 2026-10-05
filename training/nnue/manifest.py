"""Prepare labeled Phase 6 positions for deterministic NNUE training."""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator, Sequence

from .dataset import (
    DATASET_FEATURE_LAYOUT_ID,
    DATASET_HEADER_SIZE,
    DATASET_MAGIC,
    DATASET_RECORD_SIZE,
    DATASET_VERSION,
    PositionRecord,
    read_dataset,
    write_dataset,
)
from .sample_positions import zobrist_key
from ..artifacts import publish_artifacts, validate_artifact_paths


MANIFEST_VERSION = 1
DEFAULT_VALIDATION_FRACTION = 0.2
_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _open_records(path: Path):
    """Open labeled JSONL, transparently decompressing ``.gz`` shards."""
    return gzip.open(path, "rb") if Path(path).suffix == ".gz" else Path(path).open("rb")


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _integer(value: object, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return value


def _positive_float(value: object, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite positive number") from error
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return parsed


def _validate_fraction(value: float) -> float:
    try:
        fraction = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("validation_fraction must be finite in [0, 1)") from error
    if not math.isfinite(fraction) or not 0.0 <= fraction < 1.0:
        raise ValueError("validation_fraction must be finite in [0, 1)")
    return fraction


def _game_ids_hash(game_ids: Sequence[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(game_ids)) + "\n").encode()).hexdigest()


def _load_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid provenance JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError("provenance manifest must contain a JSON object")
    return value


def _provenance_contract(
    provenance: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    teacher = provenance.get("teacher")
    if not isinstance(teacher, dict):
        raise ValueError("provenance manifest is missing teacher metadata")
    identity = teacher.get("identity")
    if not isinstance(identity, dict) or not identity:
        raise ValueError("provenance manifest is missing teacher identity")

    contract = provenance.get("score_contract")
    if not isinstance(contract, dict):
        contract = teacher.get("score_contract")
    if not isinstance(contract, dict):
        raise ValueError("provenance manifest is missing score contract")
    if contract.get("perspective") != "side_to_move":
        raise ValueError("score contract perspective must be side_to_move")
    if contract.get("target_units") != "normalized_evaluator_units":
        raise ValueError(
            "score contract target_units must be normalized_evaluator_units"
        )
    target_scale = _positive_float(contract.get("target_scale"), "target_scale")
    normalized_contract = dict(contract)
    normalized_contract["target_scale"] = target_scale
    return teacher, normalized_contract


def _provenance_output_hash(provenance: dict[str, object]) -> str:
    value = provenance.get("output_sha256")
    if value is None:
        outputs = provenance.get("outputs")
        if isinstance(outputs, dict):
            positions = outputs.get("positions")
            if isinstance(positions, dict):
                value = positions.get("sha256")
    if not isinstance(value, str) or not value:
        raise ValueError("provenance manifest is missing labeled output checksum")
    return value


def _provenance_record_count(provenance: dict[str, object]) -> int:
    value = provenance.get("record_count")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("provenance manifest has an invalid record count")
    return value


def _piece_bytes(board) -> bytes:
    values = bytearray(64)
    for square, piece in board.piece_map().items():
        values[square] = piece.piece_type + (0 if piece.color else 6)
    return bytes(values)


def _castling_rights(board) -> int:
    import chess

    rights = 0
    if board.has_kingside_castling_rights(chess.WHITE):
        rights |= 1
    if board.has_queenside_castling_rights(chess.WHITE):
        rights |= 2
    if board.has_kingside_castling_rights(chess.BLACK):
        rights |= 4
    if board.has_queenside_castling_rights(chess.BLACK):
        rights |= 8
    return rights


def _validated_record(
    value: object, line_number: int, target_scale: float,
    provenance: dict[str, object] | None = None,
) -> tuple[dict[str, object], PositionRecord]:
    if not isinstance(value, dict):
        raise ValueError(f"line {line_number}: record must be a JSON object")

    game_id = value.get("game_id")
    if not isinstance(game_id, str) or not game_id:
        raise ValueError(f"line {line_number}: game_id is required")
    fen = value.get("fen")
    if not isinstance(fen, str) or not fen.strip():
        raise ValueError(f"line {line_number}: fen is required")

    try:
        import chess

        board = chess.Board(fen)
    except (ModuleNotFoundError, ValueError) as error:
        raise ValueError(f"line {line_number}: invalid FEN") from error
    if not board.is_valid():
        raise ValueError(f"line {line_number}: invalid FEN")

    zobrist = _integer(value.get("zobrist"), "zobrist", 0, _UINT64_MAX)
    if zobrist_key(board) != zobrist:
        raise ValueError(f"line {line_number}: Zobrist key does not match FEN")
    source = _integer(value.get("source"), "source", 0, 255)
    ply = _integer(value.get("ply"), "ply", 0, _UINT32_MAX)
    opening_cluster_id = value.get("opening_cluster_id")
    if opening_cluster_id is not None and (
        not isinstance(opening_cluster_id, str) or not opening_cluster_id
    ):
        raise ValueError(f"line {line_number}: opening_cluster_id must be a non-empty string")
    from .sample_positions import _phase
    phase = value.get("phase")
    canonical_phase = _phase(board, ply)
    if phase != canonical_phase:
        raise ValueError(f"line {line_number}: phase must be {canonical_phase}")

    try:
        target = float(value.get("target"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"line {line_number}: target is invalid") from error
    if not math.isfinite(target) or not -1.0 <= target <= 1.0:
        raise ValueError(f"line {line_number}: target must be in [-1, 1]")
    record_scale = _positive_float(value.get("target_scale"), "target_scale")
    if not math.isclose(record_scale, target_scale, rel_tol=1.0e-9, abs_tol=1.0e-12):
        raise ValueError(f"line {line_number}: target scale mismatch")

    semantics = ("teacher_score_cp", "teacher_score", "teacher_depth")
    present = [key in value for key in semantics]
    verified_label = False
    if any(present):
        if not all(present):
            raise ValueError(f"line {line_number}: incomplete teacher label metadata")
        if not isinstance(provenance, dict):
            raise ValueError(f"line {line_number}: teacher provenance is required")
        contract = provenance.get("score_contract")
        config = provenance.get("label_config")
        parser = provenance.get("parser")
        transform = provenance.get("label_transform")
        raw = value["teacher_score"]
        if not isinstance(raw, dict) or raw.get("kind") not in {"cp", "mate"}:
            raise ValueError(f"line {line_number}: teacher score kind is invalid")
        kind, raw_value = raw["kind"], raw.get("value")
        raw_value = _integer(raw_value, "teacher score value", -(1 << 31), (1 << 31) - 1)
        score_cp = _integer(value["teacher_score_cp"], "teacher_score_cp", -30000, 30000)
        expected_cp = raw_value if kind == "cp" else (30000 if raw_value > 0 else -30000)
        stale_mate_zero = (
            kind == "mate" and raw_value == 0 and score_cp == 0
            and target == 0.0
        )
        if kind == "mate" and raw_value == 0 and not board.is_checkmate() and not stale_mate_zero:
            raise ValueError(f"line {line_number}: mate-zero score requires a checkmated position")
        if score_cp != expected_cp and not stale_mate_zero:
            raise ValueError(f"line {line_number}: teacher score value contradicts score_cp")
        if target and expected_cp and math.copysign(1, target) != math.copysign(1, expected_cp):
            raise ValueError(f"line {line_number}: target sign contradicts teacher score")
        complete_contract = (
            isinstance(contract, dict)
            and contract.get("raw_units") == "uci_centipawns"
            and contract.get("formula") == "2 / (1 + exp(-score_cp / 400)) - 1"
            and isinstance(config, dict)
            and isinstance(parser, dict)
            and isinstance(parser.get("version"), int)
            and isinstance(parser.get("teacher_source_sha256"), str)
            and isinstance(parser.get("labeler_source_sha256"), str)
            and len(parser["teacher_source_sha256"]) == 64
            and len(parser["labeler_source_sha256"]) == 64
            and isinstance(contract.get("target_scale"), (float, int))
            and math.isclose(float(contract["target_scale"]), target_scale)
            and isinstance(transform, dict)
            and transform.get("name") == "tanh_score_over_two_temperature"
            and transform.get("temperature_cp") == 400.0
            and math.isclose(float(transform.get("target_scale", -1)), target_scale)
            and transform.get("mate_score_cp") == 30000
        )
        if complete_contract and not stale_mate_zero:
            expected_target = math.tanh(expected_cp / 800.0)
            if not math.isclose(target, expected_target, rel_tol=1.0e-7, abs_tol=1.0e-9):
                raise ValueError(f"line {line_number}: target contradicts teacher score")
            observed_depth = _integer(value["teacher_depth"], "teacher_depth", 0, _UINT32_MAX)
            if config.get("label_source") == "lichess_eval_db":
                # External analyses have variable depth and no teacher process to check.
                if config.get("depth_policy") != "variable_at_least_min_depth":
                    raise ValueError(f"line {line_number}: unknown external depth policy")
                min_depth = _integer(config.get("min_depth"), "min_depth", 1, _UINT32_MAX)
                if observed_depth < min_depth:
                    raise ValueError(f"line {line_number}: teacher depth is below label contract")
            else:
                requested_depth = _integer(config.get("depth"), "teacher depth", 1, _UINT32_MAX)
                if observed_depth != requested_depth and not board.is_game_over(claim_draw=True):
                    raise ValueError(f"line {line_number}: teacher depth does not match label contract")
                teacher = provenance.get("teacher")
                options = teacher.get("effective_options") if isinstance(teacher, dict) else None
                if (config.get("threads") != 1 or config.get("multipv") != 1
                        or config.get("cache_reset") != "ucinewgame_and_isready_before_each_position"
                        or config.get("position_order") != "input_jsonl_order"
                        or not isinstance(options, dict)
                        or options.get("Threads") != 1 or options.get("MultiPV") != 1
                        or options.get("Hash") != config.get("hash_mb")):
                    raise ValueError(f"line {line_number}: teacher options contradict label contract")
            verified_label = True

    position = PositionRecord(
        zobrist=zobrist,
        board=_piece_bytes(board),
        side_to_move=1 if board.turn else 0,
        castling_rights=_castling_rights(board),
        en_passant_square=board.ep_square if board.ep_square is not None else -1,
        ply=ply,
        target=target,
        source=source,
    )
    metadata = {
        "game_id": game_id,
        "root_game_id": value.get("root_game_id", game_id),
        "phase": phase,
        "source": source,
        "verified_teacher_label": verified_label,
    }
    if opening_cluster_id is not None:
        metadata["opening_cluster_id"] = opening_cluster_id
    result_stm = value.get("result_stm")
    if result_stm is not None:
        if isinstance(result_stm, bool) or result_stm not in (-1, 0, 1):
            raise ValueError(f"line {line_number}: result_stm must be -1, 0, 1, or null")
        metadata["result_stm"] = result_stm
    return metadata, position


def _iter_records(
    path: Path, target_scale: float, provenance: dict[str, object] | None = None
) -> Iterator[tuple[dict[str, object], PositionRecord]]:
    try:
        handle = _open_records(path)
    except OSError:
        raise
    with handle:
        for line_number, raw_line in enumerate(handle, 1):
            if not raw_line.strip():
                continue
            try:
                value = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(f"line {line_number}: invalid JSONL record") from error
            yield _validated_record(value, line_number, target_scale, provenance)


def _temporary_path(path: Path) -> Path:
    descriptor, name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    return Path(name)


def _connected_isolation_groups(root_ids: Sequence[str], root_clusters: dict[str, set[str]]):
    """Join root games connected by any shared opening-cluster identity."""
    parents = {root: root for root in root_ids}

    def find(root):
        while parents[root] != root:
            parents[root] = parents[parents[root]]
            root = parents[root]
        return root

    def union(left, right):
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            low, high = sorted((left_root, right_root))
            parents[high] = low

    cluster_roots: dict[str, list[str]] = defaultdict(list)
    for root in root_ids:
        for cluster in root_clusters.get(root, set()):
            cluster_roots[cluster].append(root)
    for roots in cluster_roots.values():
        for root in roots[1:]:
            union(roots[0], root)
    groups: dict[str, list[str]] = defaultdict(list)
    for root in root_ids:
        groups[find(root)].append(root)
    return sorted((tuple(sorted(roots)) for roots in groups.values()))


def prepare_dataset(
    labeled_positions: Path,
    provenance: Path,
    train_output: Path,
    validation_output: Path,
    manifest_output: Path,
    membership_output: Path | None = None,
    *,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    seed: int = 0,
    legacy_policy: str = "classify",
    result_weight: float = 0.0,
) -> dict[str, object]:
    """Publish deterministic binary train/validation datasets and metadata.

    With ``result_weight`` w > 0, each train record with a known game result
    gets the target ``(1 - w) * teacher_target + w * result_stm``. Validation
    targets stay pure teacher scores so validation metrics remain comparable.
    """
    labeled_positions = Path(labeled_positions)
    provenance = Path(provenance)
    train_output = Path(train_output)
    validation_output = Path(validation_output)
    manifest_output = Path(manifest_output)
    if len({train_output, validation_output, manifest_output}) != 3:
        raise ValueError("train, validation, and manifest paths must differ")
    validation_fraction = _validate_fraction(validation_fraction)
    if legacy_policy not in {"classify", "reject"}:
        raise ValueError("legacy_policy must be 'classify' or 'reject'")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    result_weight = float(result_weight)
    if not 0.0 <= result_weight <= 1.0:
        raise ValueError("result_weight must be in [0, 1]")

    provenance_payload = _load_json(provenance)
    if membership_output is None:
        membership_output = manifest_output.with_name(
            f"{manifest_output.stem}.membership.json"
        )
    membership_output = Path(membership_output)
    validate_artifact_paths(
        (labeled_positions, provenance),
        (train_output, validation_output, manifest_output, membership_output),
    )
    teacher, contract = _provenance_contract(provenance_payload)
    target_scale = float(contract["target_scale"])
    input_digest = _sha256(labeled_positions)
    if input_digest != _provenance_output_hash(provenance_payload):
        raise ValueError("provenance checksum mismatch")
    expected_count = _provenance_record_count(provenance_payload)

    groups: dict[str, int] = defaultdict(int)
    roots: dict[str, str] = {}
    root_games: dict[str, set[str]] = defaultdict(set)
    root_clusters: dict[str, set[str]] = defaultdict(set)
    game_clusters: dict[str, str] = {}
    memberships: dict[int, dict[str, str]] = {}
    has_opening_clusters = False
    sources: Counter[str] = Counter()
    phases: Counter[str] = Counter()
    seen: set[int] = set()
    record_count = 0
    verified_labels = 0
    legacy_labels = 0
    for metadata, position in _iter_records(
        labeled_positions, target_scale, provenance_payload
    ):
        if position.zobrist in seen:
            raise ValueError(f"duplicate Zobrist key: {position.zobrist}")
        seen.add(position.zobrist)
        game_id = str(metadata["game_id"])
        root_game_id = metadata["root_game_id"]
        if not isinstance(root_game_id, str) or not root_game_id:
            raise ValueError("root_game_id must be a non-empty string")
        if game_id in roots and roots[game_id] != root_game_id:
            raise ValueError(f"game {game_id} has conflicting root_game_id")
        roots[game_id] = root_game_id
        root_games[root_game_id].add(game_id)
        opening_cluster_id = metadata.get("opening_cluster_id")
        if opening_cluster_id is not None:
            has_opening_clusters = True
            root_clusters[root_game_id].add(opening_cluster_id)
            if game_id in game_clusters and game_clusters[game_id] != opening_cluster_id:
                raise ValueError(f"game {game_id} has conflicting opening_cluster_id")
            game_clusters[game_id] = opening_cluster_id
        groups[game_id] += 1
        memberships[position.zobrist] = {
            "game_id": game_id,
            "root_game_id": root_game_id,
        }
        if opening_cluster_id is not None:
            memberships[position.zobrist]["opening_cluster_id"] = opening_cluster_id
        if metadata["verified_teacher_label"]:
            verified_labels += 1
        else:
            legacy_labels += 1
        sources[str(metadata["source"])] += 1
        phases[str(metadata["phase"])] += 1
        record_count += 1
    if record_count == 0:
        raise ValueError("labeled positions contain no records")
    if record_count != expected_count:
        raise ValueError("provenance record count mismatch")
    if legacy_labels and legacy_policy == "reject":
        raise ValueError(f"{legacy_labels} legacy teacher labels lack raw score evidence")
    if validation_fraction > 0.0 and len(groups) < 2:
        raise ValueError("validation split requires at least two game IDs")

    game_ids = sorted(groups)
    root_ids = sorted(root_games)
    isolation_groups = _connected_isolation_groups(root_ids, root_clusters)
    if validation_fraction > 0.0 and len(isolation_groups) < 2:
        raise ValueError("validation split requires at least two independent split groups")
    shuffled = list(isolation_groups)
    random.Random(seed).shuffle(shuffled)
    validation_count = (
        max(1, math.ceil(len(shuffled) * validation_fraction))
        if validation_fraction > 0.0
        else 0
    )
    validation_roots = {root for group in shuffled[:validation_count] for root in group}
    train_roots = set(root_ids) - validation_roots
    validation_ids = {game for root in validation_roots for game in root_games[root]}
    train_ids = {game for root in train_roots for game in root_games[root]}
    if not train_roots or (validation_fraction > 0.0 and not validation_roots):
        raise ValueError("split must contain both train and validation game IDs")

    config = {
        "feature_layout_id": DATASET_FEATURE_LAYOUT_ID,
        "group_key": "game_id",
        "lineage_group_key": "root_game_id",
        "seed": seed,
        "validation_fraction": validation_fraction,
        "input_sha256": input_digest,
        "provenance_sha256": _sha256(provenance),
        "schema_version": DATASET_VERSION,
    }
    if has_opening_clusters:
        config["opening_cluster_key"] = "opening_cluster_id"
        config["split_isolation_key"] = "connected_components(root_game_id,opening_cluster_id)"
    if result_weight > 0.0:
        config["result_blend"] = {"weight": result_weight, "applies_to": "train",
                                  "formula": "(1 - weight) * target + weight * result_stm"}
    blended = Counter()

    for path in (train_output, validation_output, manifest_output, membership_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    temporary_paths: list[Path] = []
    try:
        temporary_train = _temporary_path(train_output)
        temporary_validation = _temporary_path(validation_output)
        temporary_manifest = _temporary_path(manifest_output)
        temporary_membership = _temporary_path(membership_output)
        temporary_paths.extend((temporary_train, temporary_validation, temporary_manifest,
                                temporary_membership))

        def records_for(wanted: set[str], blend: bool) -> Iterator[PositionRecord]:
            for metadata, position in _iter_records(
                labeled_positions, target_scale, provenance_payload
            ):
                if metadata["root_game_id"] not in wanted:
                    continue
                if blend:
                    result = metadata.get("result_stm")
                    blended["blended" if result is not None else "teacher_only"] += 1
                    if result is not None:
                        mixed = (1.0 - result_weight) * position.target + result_weight * result
                        position = dataclasses.replace(position, target=max(-1.0, min(1.0, mixed)))
                yield position

        train_count = write_dataset(
            temporary_train, records_for(train_roots, result_weight > 0.0)
        )
        validation_count = write_dataset(
            temporary_validation, records_for(validation_roots, False)
        )
        if _sha256(labeled_positions) != input_digest:
            raise ValueError("labeled positions changed during handoff")

        membership_payload = {
            "version": 1,
            "source_jsonl_sha256": input_digest,
            "train": [
                {"zobrist": key, **memberships[key]}
                for key in sorted(memberships)
                if memberships[key]["root_game_id"] in train_roots
            ],
            "validation": [
                {"zobrist": key, **memberships[key]}
                for key in sorted(memberships)
                if memberships[key]["root_game_id"] in validation_roots
            ],
        }
        if has_opening_clusters:
            output_payload_split_clusters = {
                "opening_cluster_count": len({cluster for values in root_clusters.values() for cluster in values}),
                "isolation_group_count": len(isolation_groups),
                "train_isolation_groups": sum(
                    all(root in train_roots for root in group) for group in isolation_groups
                ),
                "validation_isolation_groups": sum(
                    all(root in validation_roots for root in group) for group in isolation_groups
                ),
            }
        else:
            output_payload_split_clusters = {}
        temporary_membership.write_text(
            json.dumps(membership_payload, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        output_payload: dict[str, object] = {
            "manifest_version": MANIFEST_VERSION,
            "kind": "nnue-training-dataset",
            "record_count": record_count,
            "feature_layout_id": DATASET_FEATURE_LAYOUT_ID,
            "schema": {
                "magic": DATASET_MAGIC.decode("ascii"),
                "version": DATASET_VERSION,
                "header_size": DATASET_HEADER_SIZE,
                "record_size": DATASET_RECORD_SIZE,
            },
            "score_contract": contract,
            "teacher": teacher,
            "inputs": {
                "labeled_positions": {
                    "path": str(labeled_positions),
                    "sha256": input_digest,
                    "record_count": record_count,
                },
                "provenance": {
                    "path": str(provenance),
                    "sha256": _sha256(provenance),
                },
            },
            "split": {
                "group_key": "game_id",
                "seed": seed,
                "validation_fraction": validation_fraction,
                "group_count": len(game_ids),
                "train_group_count": len(train_ids),
                "validation_group_count": len(validation_ids),
                "train_game_ids_sha256": _game_ids_hash(sorted(train_ids)),
                "validation_game_ids_sha256": _game_ids_hash(sorted(validation_ids)),
                "root_group_count": len(root_ids),
                "train_root_game_ids_sha256": _game_ids_hash(sorted(train_roots)),
                "validation_root_game_ids_sha256": _game_ids_hash(sorted(validation_roots)),
                **output_payload_split_clusters,
            },
            "records": {
                "total": record_count,
                "train": train_count,
                "validation": validation_count,
                "sources": dict(sorted(sources.items())),
                "phases": dict(sorted(phases.items())),
            },
            "teacher_labels": {
                "verified": verified_labels,
                "legacy_unverified": legacy_labels,
                "legacy_policy": legacy_policy,
            },
            "split_membership": {
                "path": str(membership_output),
                "sha256": _sha256(temporary_membership),
                "record_count": record_count,
                "source_jsonl_sha256": input_digest,
            },
            **({"result_blend": {**config["result_blend"],
                                 "train_blended": blended["blended"],
                                 "train_teacher_only": blended["teacher_only"]}}
               if result_weight > 0.0 else {}),
            "config": config,
            "config_sha256": _sha256_json(config),
            "outputs": {
                "train": {
                    "path": str(train_output),
                    "sha256": _sha256(temporary_train),
                    "record_count": train_count,
                },
                "validation": {
                    "path": str(validation_output),
                    "sha256": _sha256(temporary_validation),
                    "record_count": validation_count,
                },
            },
        }
        temporary_manifest.write_text(
            json.dumps(output_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        publish_artifacts(
            ((temporary_train, train_output), (temporary_validation, validation_output),
             (temporary_membership, membership_output), (temporary_manifest, manifest_output)),
            manifest_last=manifest_output,
        )
        temporary_paths.clear()
        return output_payload
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)


def _resolve_manifest_path(manifest_path: Path, value: object) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("split proof is missing a referenced path")
    path = Path(value)
    if path.is_absolute():
        return path
    candidates = (Path.cwd() / path, manifest_path.parent / path,
                  Path(__file__).resolve().parents[2] / path)
    return next((candidate for candidate in candidates if candidate.exists()), candidates[0])


def verify_split_membership(
    train_path: Path, validation_path: Path, manifest_path: Path
) -> dict[str, object]:
    """Verify NND keys and game/root-game assignments against hashed source JSONL."""
    train_path, validation_path, manifest_path = map(
        Path, (train_path, validation_path, manifest_path)
    )
    manifest = _load_json(manifest_path)
    split_ref = manifest.get("split_membership")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("dataset manifest is missing source identity")
    has_sidecar = isinstance(split_ref, dict)
    membership_path = (
        _resolve_manifest_path(manifest_path, split_ref.get("path"))
        if has_sidecar else None
    )
    source_ref = inputs.get("labeled_positions")
    if not isinstance(source_ref, dict):
        raise ValueError("dataset manifest is missing labeled source identity")
    source_path = _resolve_manifest_path(manifest_path, source_ref.get("path"))
    if has_sidecar and _sha256(membership_path) != split_ref.get("sha256"):
        raise ValueError("split membership sidecar checksum mismatch")
    source_hash = _sha256(source_path)
    if source_hash != source_ref.get("sha256") or (
        has_sidecar and source_hash != split_ref.get("source_jsonl_sha256")
    ):
        raise ValueError("split membership source checksum mismatch")
    if has_sidecar:
        try:
            sidecar = _load_json(membership_path)
        except OSError as error:
            raise ValueError("split membership sidecar is unavailable") from error
        if sidecar.get("version") != 1 or sidecar.get("source_jsonl_sha256") != source_hash:
            raise ValueError("unsupported or contradictory split membership sidecar")

    expected: dict[int, dict[str, str]] = {}
    root_clusters: dict[str, set[str]] = defaultdict(set)
    game_roots: dict[str, str] = {}
    game_clusters: dict[str, str] = {}
    stale_mate_zero_keys: set[int] = set()
    try:
        import chess
    except ModuleNotFoundError as error:
        raise ValueError("python-chess is required to verify split membership") from error
    with _open_records(source_path) as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line.decode("utf-8"))
                game_id, root_game_id = value["game_id"], value.get("root_game_id", value["game_id"])
                opening_cluster_id = value.get("opening_cluster_id")
                board = chess.Board(value["fen"])
                key = _integer(value["zobrist"], "zobrist", 0, _UINT64_MAX)
            except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"invalid split source record at line {line_number}") from error
            if (not isinstance(game_id, str) or not game_id or
                    not isinstance(root_game_id, str) or not root_game_id or
                    (opening_cluster_id is not None and
                     (not isinstance(opening_cluster_id, str) or not opening_cluster_id)) or
                    not board.is_valid() or zobrist_key(board) != key):
                raise ValueError(f"invalid split source board or membership at line {line_number}")
            if game_id in game_roots and game_roots[game_id] != root_game_id:
                raise ValueError(f"conflicting split source root_game_id for game {game_id}")
            game_roots[game_id] = root_game_id
            if opening_cluster_id is not None:
                if game_id in game_clusters and game_clusters[game_id] != opening_cluster_id:
                    raise ValueError(f"conflicting split source opening_cluster_id for game {game_id}")
                game_clusters[game_id] = opening_cluster_id
            if key in expected:
                raise ValueError(f"duplicate source position key: {key}")
            expected[key] = {"game_id": game_id, "root_game_id": root_game_id}
            if opening_cluster_id is not None:
                expected[key]["opening_cluster_id"] = opening_cluster_id
                root_clusters[root_game_id].add(opening_cluster_id)
            raw_score = value.get("teacher_score")
            if (isinstance(raw_score, dict) and raw_score.get("kind") == "mate"
                    and raw_score.get("value") == 0
                    and value.get("teacher_score_cp") == 0
                    and value.get("target") == 0):
                stale_mate_zero_keys.add(key)

    sidecar_memberships: dict[str, dict[int, dict[str, str]]] = {}
    if has_sidecar:
        for label in ("train", "validation"):
            entries = sidecar.get(label)
            if not isinstance(entries, list):
                raise ValueError("split sidecar is missing train/validation memberships")
            mapping: dict[int, dict[str, str]] = {}
            for entry in entries:
                if not isinstance(entry, dict):
                    raise ValueError("invalid split membership entry")
                key = _integer(entry.get("zobrist"), "zobrist", 0, _UINT64_MAX)
                membership = {field: entry.get(field) for field in
                              ("game_id", "root_game_id", "opening_cluster_id")
                              if field in entry or field in expected.get(key, {})}
                if (any(not isinstance(value, str) or not value for value in membership.values()) or
                        set(membership) != set(expected.get(key, {}))):
                    raise ValueError("invalid split game membership")
                if mapping.get(key) is not None or expected.get(key) != membership:
                    raise ValueError("split sidecar contradicts source game membership")
                mapping[key] = membership  # type: ignore[assignment]
            sidecar_memberships[label] = mapping
    train_keys = {record.zobrist for record in read_dataset(train_path)}
    validation_keys = {record.zobrist for record in read_dataset(validation_path)}
    if train_keys & validation_keys or train_keys | validation_keys != set(expected):
        raise ValueError("NND records do not match split membership proof")
    if has_sidecar and (
        set(sidecar_memberships["train"]) != train_keys
        or set(sidecar_memberships["validation"]) != validation_keys
    ):
        raise ValueError("NND records do not match split membership proof")
    outputs = manifest.get("outputs")
    if isinstance(outputs, dict):
        for label, path in (("train", train_path), ("validation", validation_path)):
            reference = outputs.get(label)
            if isinstance(reference, dict) and "sha256" in reference:
                if reference["sha256"] != _sha256(path):
                    raise ValueError(f"{label} NND checksum does not match dataset manifest")
    if not has_sidecar:
        sidecar_memberships = {
            "train": {key: expected[key] for key in train_keys},
            "validation": {key: expected[key] for key in validation_keys},
        }
        split = manifest.get("split")
        if not isinstance(split, dict):
            raise ValueError("legacy dataset manifest is missing split declarations")
        train_games_derived = {item["game_id"] for item in sidecar_memberships["train"].values()}
        valid_games_derived = {item["game_id"] for item in sidecar_memberships["validation"].values()}
        if (_game_ids_hash(sorted(train_games_derived)) != split.get("train_game_ids_sha256")
                or _game_ids_hash(sorted(valid_games_derived)) != split.get("validation_game_ids_sha256")):
            raise ValueError("legacy split game hashes contradict source membership")
    train_games = {entry["game_id"] for entry in sidecar_memberships["train"].values()}
    validation_games = {entry["game_id"] for entry in sidecar_memberships["validation"].values()}
    train_roots = {entry["root_game_id"] for entry in sidecar_memberships["train"].values()}
    validation_roots = {entry["root_game_id"] for entry in sidecar_memberships["validation"].values()}
    if train_games & validation_games or train_roots & validation_roots:
        raise ValueError("train/validation game or root-game membership overlaps")
    train_clusters = {entry["opening_cluster_id"] for entry in sidecar_memberships["train"].values()
                      if "opening_cluster_id" in entry}
    validation_clusters = {entry["opening_cluster_id"] for entry in sidecar_memberships["validation"].values()
                           if "opening_cluster_id" in entry}
    if train_clusters & validation_clusters:
        raise ValueError("train/validation opening-cluster membership overlaps")
    return {
        "source_sha256": source_hash,
        "membership_sha256": split_ref["sha256"] if has_sidecar else None,
        "proof_method": "hashed-sidecar" if has_sidecar else "source-derived-legacy",
        "score_contract": manifest.get("score_contract"),
        "target_scale": (manifest.get("score_contract", {}).get("target_scale")
                         if isinstance(manifest.get("score_contract"), dict) else None),
        "train_records": len(train_keys),
        "validation_records": len(validation_keys),
        "train_games": len(train_games),
        "validation_games": len(validation_games),
        "train_root_games": len(train_roots),
        "validation_root_games": len(validation_roots),
        "train_opening_clusters": len(train_clusters),
        "validation_opening_clusters": len(validation_clusters),
        "train_legacy_mate_zero_labels": len(train_keys & stale_mate_zero_keys),
        "validation_legacy_mate_zero_labels": len(validation_keys & stale_mate_zero_keys),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labeled_positions", type=Path)
    parser.add_argument("provenance", type=Path)
    parser.add_argument("train", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=DEFAULT_VALIDATION_FRACTION,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--legacy-policy", choices=("classify", "reject"), default="classify")
    parser.add_argument(
        "--result-weight", type=float, default=0.0,
        help="blend train targets toward the game result (result_stm) by this weight",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        payload = prepare_dataset(
            args.labeled_positions,
            args.provenance,
            args.train,
            args.validation,
            args.manifest,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            legacy_policy=args.legacy_policy,
            result_weight=args.result_weight,
        )
    except (OSError, ValueError) as error:
        print(f"dataset handoff failed: {error}", file=sys.stderr)
        return 1
    print(
        f"dataset handoff: {args.train} ({payload['records']['train']} records), "
        f"{args.validation} ({payload['records']['validation']} records), "
        f"manifest {args.manifest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_VALIDATION_FRACTION", "MANIFEST_VERSION", "main",
    "prepare_dataset", "verify_split_membership",
]
