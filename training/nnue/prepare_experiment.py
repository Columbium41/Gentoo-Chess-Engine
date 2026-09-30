"""Prepare split-preserving NNUE experiment datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import tempfile
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import chess

from .dataset import PositionRecord, read_dataset, write_dataset
from .manifest import (
    MANIFEST_VERSION, _iter_records, _load_json, _provenance_contract,
    _provenance_output_hash, _provenance_record_count, _game_ids_hash,
    _sha256, _sha256_json, verify_split_membership,
)
from .sample_positions import zobrist_key
from .validate import _material, _sign
from ..artifacts import publish_artifacts, validate_artifact_paths
from ..run_record import build_run_record


def _preparation_code_paths():
    root = Path(__file__).resolve().parents[2]
    return tuple(root / relative for relative in (
        "training/nnue/prepare_experiment.py", "training/nnue/dataset.py",
        "training/nnue/manifest.py", "training/nnue/sample_positions.py",
        "training/nnue/validate.py", "training/nnue/spec.py",
        "training/teacher.py", "training/label_with_teacher.py",
        "training/artifacts.py", "training/run_record.py",
    ))


def _provenance_artifact_paths(info: dict, base: Path):
    result = {}
    teacher = info.get("teacher", {})
    for key in ("path", "resolved_path"):
        value = teacher.get(key) if isinstance(teacher, dict) else None
        if isinstance(value, str) and value:
            result[f"teacher_{key}"] = Path(value)
    for index, component in enumerate(info.get("components", [])):
        if not isinstance(component, dict):
            continue
        for field in ("path", "manifest"):
            value = component.get(field)
            if isinstance(value, str) and value:
                path = Path(value)
                result[f"source_component_{index}_{field}"] = path if path.is_absolute() else base / path
    return result


def _load_source(labels: Path, provenance: Path):
    info = _load_json(provenance)
    _, contract = _provenance_contract(info)
    if _sha256(labels) != _provenance_output_hash(info):
        raise ValueError("labeled source checksum does not match provenance")
    records = {}
    metadata = {}
    for row, record in _iter_records(labels, float(contract["target_scale"]), info):
        if record.zobrist in records:
            raise ValueError(f"duplicate source Zobrist key: {record.zobrist}")
        records[record.zobrist] = record
        metadata[record.zobrist] = row
    if len(records) != _provenance_record_count(info):
        raise ValueError("source record count does not match provenance")
    return info, contract, records, metadata


def _temporary_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                                dir=destination.parent)
    os.close(fd)
    return Path(name)


def _membership_from_reference(train: Path, validation: Path):
    roles = {}
    for role, path in (("train", train), ("validation", validation)):
        for record in read_dataset(path):
            if record.zobrist in roles:
                raise ValueError("reference train and validation keys overlap")
            roles[record.zobrist] = role
    return roles


def prepare_fixed_split(
    labels: Path, provenance: Path, reference_train: Path, reference_validation: Path,
    train_output: Path, validation_output: Path, manifest_output: Path,
    membership_output: Path | None = None,
    *, manifest_fields: dict[str, object] | None = None,
    extra_artifacts: list[tuple[Path, Path]] | None = None,
    input_paths_extra: tuple[Path, ...] = (),
    source_identity: tuple[Path, Path] | None = None,
    reference_manifest: Path | None = None,
    reference_split: dict[str, object] | None = None,
    invocation: tuple[str, ...] | None = None,
    invocation_source: str = "reconstructed",
) -> dict[str, object]:
    """Rebuild NNDs using reference keys, preserving every game's existing role."""
    labels, provenance = Path(labels), Path(provenance)
    reference_train, reference_validation = Path(reference_train), Path(reference_validation)
    train_output, validation_output, manifest_output = map(
        Path, (train_output, validation_output, manifest_output)
    )
    membership_output = Path(membership_output or manifest_output.with_name(
        f"{manifest_output.stem}.membership.json"))
    extras = list(extra_artifacts or ())
    outputs = (train_output, validation_output, manifest_output, membership_output,
               *(destination for _, destination in extras))
    inputs = (labels, provenance, reference_train, reference_validation, *input_paths_extra,
              *((Path(reference_manifest),) if reference_manifest is not None else ()),
              *(source for source, _ in extras), *_preparation_code_paths())
    split_template = reference_split
    if reference_manifest is not None:
        reference = _load_json(Path(reference_manifest))
        for name, path in (("train", reference_train), ("validation", reference_validation)):
            expected = reference.get("outputs", {}).get(name, {}).get("sha256")
            if expected is not None and _sha256(path) != expected:
                raise ValueError(f"reference {name} dataset does not match its manifest")
        if split_template is None and isinstance(reference.get("split"), dict):
            split_template = reference["split"]
        if isinstance(split_template, dict):
            split_template = dict(split_template)
            split_template["reference_manifest_sha256"] = _sha256(Path(reference_manifest))
            split_template["reference_manifest_path"] = str(Path(reference_manifest).resolve())
            outputs_ref = reference.get("outputs", {})
            split_template["reference_dataset_hashes"] = {
                name: outputs_ref.get(name, {}).get("sha256")
                for name in ("train", "validation")
                if isinstance(outputs_ref, dict) and isinstance(outputs_ref.get(name), dict)
            }
    validate_artifact_paths(inputs, outputs)
    staged = {}
    try:
        for destination in outputs:
            staged[destination] = _temporary_path(destination)
        return _prepare_fixed_split_staged(
            labels, provenance, reference_train, reference_validation,
            train_output, validation_output, manifest_output, membership_output,
            staged, extras, manifest_fields or {}, source_identity, split_template,
            input_paths_extra, invocation, invocation_source,
        )
    finally:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)


def _prepare_fixed_split_staged(labels, provenance, reference_train, reference_validation,
                                train_output, validation_output, manifest_output,
                                membership_output, staged, extras, manifest_fields,
                                source_identity, split_template, input_paths_extra,
                                invocation, invocation_source):

    info, contract, records, rows = _load_source(labels, provenance)
    roles = _membership_from_reference(reference_train, reference_validation)
    if set(records) != set(roles):
        raise ValueError("source keys differ from the fixed reference split")
    by_game: dict[str, str] = {}
    by_root: dict[str, str] = {}
    memberships = {}
    for key, role in roles.items():
        row = rows[key]
        game, root = row["game_id"], row.get("root_game_id", row["game_id"])
        for mapping, group, name in ((by_game, game, "game"), (by_root, root, "root game")):
            if group in mapping and mapping[group] != role:
                raise ValueError(f"fixed split leaks {name} {group} across roles")
            mapping[group] = role
        memberships[key] = {"game_id": game, "root_game_id": root}

    train_ids = {g for g, role in by_game.items() if role == "train"}
    validation_ids = set(by_game) - train_ids
    train_roots = {g for g, role in by_root.items() if role == "train"}
    validation_roots = set(by_root) - train_roots
    source_counts = Counter()
    phase_counts = Counter()
    for key, row in rows.items():
        role = roles[key]
        source_counts[str(row["source"])] += 1
        phase_counts[str(row["phase"])] += 1

    temp_train, temp_validation = staged[train_output], staged[validation_output]
    temp_manifest, temp_membership = staged[manifest_output], staged[membership_output]
    train_count = write_dataset(temp_train, (records[k] for k in roles if roles[k] == "train"))
    validation_count = write_dataset(temp_validation, (records[k] for k in roles if roles[k] == "validation"))
    member = {
        "version": 1, "source_jsonl_sha256": _sha256(labels),
        "train": [{"zobrist": k, **memberships[k]} for k in sorted(roles) if roles[k] == "train"],
        "validation": [{"zobrist": k, **memberships[k]} for k in sorted(roles) if roles[k] == "validation"],
    }
    temp_membership.write_text(json.dumps(member, sort_keys=True, separators=(",", ":"))+"\n")
    # Keep the trainer's strict version-1 handoff contract and reference split metadata.
    source_path, provenance_path = source_identity or (labels, provenance)
    source_ref = {"path": str(Path(source_path).resolve()), "sha256": _sha256(labels), "record_count": len(records)}
    provenance_ref = {"path": str(Path(provenance_path).resolve()), "sha256": _sha256(provenance)}
    seed = split_template.get("seed", 53) if split_template else 53
    fraction = split_template.get("validation_fraction", len(validation_roots) / len(by_root)) if split_template else len(validation_roots) / len(by_root)
    reference_policy = split_template.get("policy", {}) if split_template else {}
    policy = dict(reference_policy) if isinstance(reference_policy, dict) else {}
    reference_hashes = split_template.get("reference_dataset_hashes", {}) if split_template else {}
    policy.update({
        "source": "preserved_reference_membership",
        "reference_manifest_sha256": split_template.get("reference_manifest_sha256") if split_template else None,
        "reference_train_sha256": reference_hashes.get("train", _sha256(reference_train)),
        "reference_validation_sha256": reference_hashes.get("validation", _sha256(reference_validation)),
        "selected_train_reference_sha256": _sha256(reference_train),
    })
    config = {"feature_layout_id": 1, "group_key": "game_id", "lineage_group_key": "root_game_id",
              "seed": seed, "validation_fraction": fraction, "input_sha256": source_ref["sha256"],
              "provenance_sha256": provenance_ref["sha256"], "schema_version": 1,
              "split_policy": "preserved_reference_membership"}
    payload = {
        "manifest_version": MANIFEST_VERSION, "kind": "nnue-training-dataset",
        "record_count": len(records), "feature_layout_id": 1,
        "schema": {"magic": "NND1", "version": 1, "header_size": 20, "record_size": 84},
        "score_contract": contract, "teacher": info["teacher"],
        "inputs": {"labeled_positions": source_ref, "provenance": provenance_ref},
        "split": {"group_key": "game_id", "seed": seed, "validation_fraction": fraction,
                  "group_count": len(by_game), "train_group_count": len(train_ids),
                  "validation_group_count": len(validation_ids),
                  "train_game_ids_sha256": _game_ids_hash(sorted(train_ids)),
                  "validation_game_ids_sha256": _game_ids_hash(sorted(validation_ids)),
                  "root_group_count": len(by_root),
                  "train_root_game_ids_sha256": _game_ids_hash(sorted(train_roots)),
                  "validation_root_game_ids_sha256": _game_ids_hash(sorted(validation_roots)),
                  "policy": policy},
        "records": {"total": len(records), "train": train_count, "validation": validation_count,
                    "sources": dict(sorted(source_counts.items())), "phases": dict(sorted(phase_counts.items()))},
        "teacher_labels": {"verified": sum(bool(r["verified_teacher_label"]) for r in rows.values()),
                           "legacy_unverified": sum(not bool(r["verified_teacher_label"]) for r in rows.values()),
                           "legacy_policy": "classify"},
        "split_membership": {"path": str(membership_output.resolve()), "sha256": _sha256(temp_membership),
                             "record_count": len(records), "source_jsonl_sha256": source_ref["sha256"]},
        "config": config, "config_sha256": _sha256_json(config),
        "outputs": {"train": {"path": str(train_output.resolve()), "sha256": _sha256(temp_train), "record_count": train_count},
                    "validation": {"path": str(validation_output.resolve()), "sha256": _sha256(temp_validation), "record_count": validation_count}},
    }
    source_inputs = {"labeled_positions": labels, "provenance": provenance,
                     "reference_train": reference_train, "reference_validation": reference_validation}
    source_inputs.update({f"additional_input_{index}": path
                          for index, path in enumerate(input_paths_extra)})
    if split_template and split_template.get("reference_manifest_path"):
        source_inputs["reference_manifest"] = Path(split_template["reference_manifest_path"])
    for index, (source, _) in enumerate(extras):
        source_inputs[f"extra_artifact_{index}"] = source
    source_inputs.update(_provenance_artifact_paths(info, provenance.parent))
    payload["preparation_run_record"] = build_run_record(
        tool="nnue-experiment-prepare-v1",
        config={"split_policy": "preserved_reference_membership", "seed": seed,
                "validation_fraction": fraction, "record_count": len(records)},
        invocation=invocation or ("prepare_fixed_split", str(labels), str(provenance),
                                  str(reference_train), str(reference_validation)),
        invocation_source=invocation_source, input_paths=source_inputs,
        code_paths=_preparation_code_paths(),
    )
    payload.update(manifest_fields)
    temp_manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    publish = [(staged[destination], destination) for destination in (train_output, validation_output,
                                                                       membership_output)]
    publish.extend(extras)
    publish.append((temp_manifest, manifest_output))
    publish_artifacts(publish, manifest_last=manifest_output)
    verify_split_membership(train_output, validation_output, manifest_output)
    return payload


def quota_mix_records(records: Iterable[PositionRecord], cap: int = 12000, seed: int = 53):
    """Cap only overfull material/sign buckets; keep all sparse buckets."""
    if cap < 1:
        raise ValueError("bucket cap must be positive")
    groups: dict[str, list[PositionRecord]] = defaultdict(list)
    for record in records:
        board = chess.Board(None)
        for square, code in enumerate(record.board):
            if code:
                board.set_piece_at(square, chess.Piece((code - 1) % 6 + 1, code <= 6))
        board.turn = bool(record.side_to_move)
        mat = sum((1, 3, 3, 5, 9)[p.piece_type - 1] * (1 if p.color else -1)
                  for p in board.piece_map().values() if p.piece_type != chess.KING)
        groups[f"{_material(mat, board.turn)}|{_sign(record.target)}"].append(record)
    kept = []
    before, after = {}, {}
    for key, group in sorted(groups.items()):
        before[key] = len(group)
        group.sort(key=lambda item: item.zobrist)
        limit = min(cap, len(group))
        if len(group) > cap:
            random.Random(f"{seed}:{key}").shuffle(group)
        chosen = group[:limit]
        kept.extend(chosen)
        after[key] = len(chosen)
    kept.sort(key=lambda item: item.zobrist)
    return kept, {"policy": "joint_material_target_sign_cap", "cap_per_bucket": cap,
                  "seed": seed, "before": before, "after": after,
                  "discarded": {k: before[k]-after[k] for k in before if before[k] != after[k]},
                  "reason": "cap only dominant joint buckets; retain every bucket at or below cap"}


def prepare_balanced_dataset(labels: Path, provenance: Path, reference_train: Path,
                             reference_validation: Path, output_dir: Path,
                             *, cap: int = 12000, seed: int = 53,
                             reference_manifest: Path | None = None,
                             invocation: tuple[str, ...] | None = None,
                             invocation_source: str = "reconstructed"):
    """Publish a quota-capped training source with the original validation NND intact."""
    labels, provenance = Path(labels), Path(provenance)
    reference_train, reference_validation = Path(reference_train), Path(reference_validation)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    info, _, records, rows = _load_source(labels, provenance)
    roles = _membership_from_reference(reference_train, reference_validation)
    if set(records) != set(roles):
        raise ValueError("source keys differ from the fixed reference split")
    if reference_manifest is not None:
        reference = _load_json(Path(reference_manifest))
        for name, path in (("train", reference_train), ("validation", reference_validation)):
            expected = reference.get("outputs", {}).get(name, {}).get("sha256")
            if expected is not None and _sha256(path) != expected:
                raise ValueError(f"reference {name} dataset does not match its manifest")
        split_template = reference.get("split") if isinstance(reference.get("split"), dict) else None
        if split_template is not None:
            split_template = dict(split_template)
            split_template["reference_manifest_sha256"] = _sha256(Path(reference_manifest))
            split_template["reference_manifest_path"] = str(Path(reference_manifest).resolve())
            outputs_ref = reference.get("outputs", {})
            split_template["reference_dataset_hashes"] = {
                name: outputs_ref.get(name, {}).get("sha256")
                for name in ("train", "validation")
                if isinstance(outputs_ref, dict) and isinstance(outputs_ref.get(name), dict)
            }
    else:
        split_template = None
    selected, quota = quota_mix_records(
        (records[key] for key, role in roles.items() if role == "train"), cap, seed
    )
    selected_keys = {record.zobrist for record in selected}
    selected = [record for record in read_dataset(reference_train) if record.zobrist in selected_keys]
    keep = {record.zobrist for record in selected} | {
        key for key, role in roles.items() if role == "validation"
    }
    source_out = output_dir / "balanced.labeled.jsonl"
    provenance_out = output_dir / "balanced.labeled.manifest.json"
    train_out, validation_out = output_dir / "train.nnd", output_dir / "validation.nnd"
    manifest_out, quota_out = output_dir / "dataset.manifest.json", output_dir / "quota.json"
    membership_out = manifest_out.with_name("dataset.manifest.membership.json")
    all_outputs = (source_out, provenance_out, train_out, validation_out, manifest_out,
                   membership_out, quota_out)
    source_inputs = (labels, provenance, reference_train, reference_validation,
                     *((Path(reference_manifest),) if reference_manifest is not None else ()),
                     *_preparation_code_paths())
    validate_artifact_paths(source_inputs, all_outputs)
    staged_source = _temporary_path(source_out)
    staged_provenance = _temporary_path(provenance_out)
    staged_quota = _temporary_path(quota_out)
    selected_reference = _temporary_path(output_dir / ".selected-reference.nnd")
    try:
      with labels.open("rb") as source, staged_source.open("wb") as output:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                key = json.loads(line)["zobrist"]
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(f"invalid labeled source record at line {line_number}") from error
            if key in keep:
                output.write(line if line.endswith(b"\n") else line + b"\n")
      revised = dict(info)
      revised["record_count"] = len(keep)
      revised["output_sha256"] = _sha256(staged_source)
      revised["outputs"] = {"positions": {"path": str(source_out.resolve()),
                                           "sha256": revised["output_sha256"]}}
      revised["experiment_source"] = {"path": str(labels.resolve()), "sha256": _sha256(labels)}
      staged_provenance.write_text(json.dumps(revised, indent=2, sort_keys=True) + "\n")
      write_dataset(selected_reference, selected)
      quota["source_records"] = len(roles) - sum(role == "validation" for role in roles.values())
      quota["output_records"] = len(selected)
      quota["source_labels_sha256"] = _sha256(labels)
      quota["source_provenance_sha256"] = _sha256(provenance)
      quota["validation_reference_sha256"] = _sha256(reference_validation)
      quota["balanced_source_sha256"] = _sha256(staged_source)
      quota["balanced_provenance_sha256"] = _sha256(staged_provenance)
      quota["train_output_sha256"] = _sha256(selected_reference)
      quota["validation_output_sha256"] = _sha256(reference_validation)
      staged_quota.write_text(json.dumps(quota, indent=2, sort_keys=True) + "\n")
      policy = {"name": quota["policy"], "cap_per_bucket": cap, "seed": seed,
                "discarded": quota["discarded"], "quota_sha256": _sha256(staged_quota),
                "quota_path": str(quota_out.resolve())}
      result = prepare_fixed_split(
          staged_source, staged_provenance, selected_reference, reference_validation,
          train_out, validation_out, manifest_out, membership_out,
          manifest_fields={"data_policy": policy},
          extra_artifacts=[(staged_source, source_out), (staged_provenance, provenance_out),
                           (staged_quota, quota_out)],
          input_paths_extra=(labels, provenance, reference_train,
                             *((Path(reference_manifest),) if reference_manifest is not None else ())),
          source_identity=(source_out, provenance_out),
          reference_split=split_template,
          invocation=invocation, invocation_source=invocation_source,
      )
      return result
    finally:
      for temporary in (staged_source, staged_provenance, staged_quota, selected_reference):
        temporary.unlink(missing_ok=True)


def compare_label_revision(original: Path, corrected: Path, train: Path, validation: Path,
                           *, invocation: tuple[str, ...] | None = None,
                           invocation_source: str = "reconstructed"):
    """Count changed targets against fixed NND role keys without using them to choose policy."""
    def read_targets(path):
        targets = {}
        with Path(path).open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                key, target = row.get("zobrist"), row.get("target")
                if not isinstance(key, int) or isinstance(key, bool) or not isinstance(target, (int, float)):
                    raise ValueError(f"invalid target identity at {path}:{number}")
                if key in targets:
                    raise ValueError(f"duplicate label key in {path}: {key}")
                targets[key] = float(target)
        return targets
    before, after = read_targets(original), read_targets(corrected)
    roles = _membership_from_reference(Path(train), Path(validation))
    if set(before) != set(after) or set(before) != set(roles):
        raise ValueError("label revision changed position membership")
    result = {}
    for role in ("train", "validation"):
        keys = [key for key, value in roles.items() if value == role]
        changed = [key for key in keys if before[key] != after[key]]
        result[role] = {"records": len(keys), "changed_targets": len(changed),
                        "max_abs_delta": max((abs(after[key]-before[key]) for key in changed), default=0.0),
                        "target_delta_sha256": hashlib.sha256("\n".join(
                            f"{key}:{before[key]:.9g}:{after[key]:.9g}" for key in sorted(changed)
                        ).encode()).hexdigest()}
    result["original_sha256"] = _sha256(Path(original))
    result["corrected_sha256"] = _sha256(Path(corrected))
    result["run_record"] = build_run_record(
        tool="nnue-label-revision-compare-v1", config={"roles": ["train", "validation"]},
        invocation=invocation or ("compare_label_revision", str(original), str(corrected),
                                  str(train), str(validation)),
        invocation_source=invocation_source,
        input_paths={"original_labels": Path(original), "corrected_labels": Path(corrected),
                     "reference_train": Path(train), "reference_validation": Path(validation)},
        code_paths=_preparation_code_paths(),
    )
    return result


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fixed = sub.add_parser("fixed-split")
    for name in ("labels", "provenance", "reference_train", "reference_validation", "train", "validation", "manifest"):
        fixed.add_argument(name, type=Path)
    fixed.add_argument("--reference-manifest", type=Path)
    experiment = sub.add_parser("balance-dataset")
    for name in ("labels", "provenance", "reference_train", "reference_validation", "output_dir"):
        experiment.add_argument(name, type=Path)
    experiment.add_argument("--cap", type=int, default=12000)
    experiment.add_argument("--seed", type=int, default=53)
    experiment.add_argument("--reference-manifest", type=Path)
    compare = sub.add_parser("compare-label-revision")
    for name in ("original", "corrected", "reference_train", "reference_validation", "output"):
        compare.add_argument(name, type=Path)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "fixed-split":
            result = prepare_fixed_split(args.labels, args.provenance, args.reference_train,
                                         args.reference_validation, args.train, args.validation, args.manifest,
                                         reference_manifest=args.reference_manifest,
                                         invocation=tuple(sys.argv if argv is None else argv),
                                         invocation_source="captured")
        elif args.command == "compare-label-revision":
            validate_artifact_paths((args.original, args.corrected, args.reference_train,
                                     args.reference_validation, *_preparation_code_paths()), (args.output,))
            result = compare_label_revision(args.original, args.corrected,
                                            args.reference_train, args.reference_validation,
                                            invocation=tuple(sys.argv if argv is None else argv),
                                            invocation_source="captured")
            temporary = _temporary_path(args.output)
            try:
                temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
                publish_artifacts(((temporary, args.output),))
            finally:
                temporary.unlink(missing_ok=True)
        else:
            result = prepare_balanced_dataset(args.labels, args.provenance, args.reference_train,
                                              args.reference_validation, args.output_dir,
                                              cap=args.cap, seed=args.seed,
                                              reference_manifest=args.reference_manifest,
                                              invocation=tuple(sys.argv if argv is None else argv),
                                              invocation_source="captured")
        print(json.dumps(result, indent=2, sort_keys=True))
    except (OSError, ValueError) as error:
        print(f"experiment preparation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["compare_label_revision", "main", "prepare_balanced_dataset",
           "prepare_fixed_split", "quota_mix_records"]
