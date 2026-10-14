"""Train the reference NNUE from a provenance checked Phase 6 handoff."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path

import torch

from ..artifacts import publish_artifacts, validate_artifact_paths
from ..run_record import build_run_record, continuation_differences
from .dataset import (DATASET_FEATURE_LAYOUT_ID, DATASET_HEADER_SIZE, DATASET_MAGIC,
                      DATASET_RECORD_SIZE, DATASET_VERSION, read_dataset,
                      read_validated_boards)
from .features import board_pieces, feature_indices
from .manifest import MANIFEST_VERSION, _resolve_manifest_path, verify_split_membership
from .model import model_from_config, validate_training_architecture
from .sample_positions import _phase
from .spec import (ACCUMULATOR_SIZE, FEATURE_COUNT, HIDDEN_SIZE, SUPPORTED_ARCHITECTURES,
                   describe_architectures)
from .terminal_mask import MASK_KIND, MASK_VERSION, load_terminal_mask
from .validate import (_MATERIAL_VALUES, EVALUATION_GROUP_DEFINITIONS, METRIC_VERSION,
                       _examples, _predictions, validate_model)


DEFAULT_DECISIVE_THRESHOLD = 0.25
DEFAULT_DECISIVE_WEIGHT = 2.0
DEFAULT_SELECTION_METRIC = "mse"
SHUFFLE_BUFFER_SIZE = 4096
MAX_ACCUMULATOR_SIZE = 256
MAX_HIDDEN_SIZE = 32
DEFAULT_MATERIAL_ANCHOR_COEFFICIENT = 0.0
DEFAULT_MATERIAL_ANCHOR_DENOMINATOR_CP = 800.0
MATERIAL_ANCHOR_PIECE_VALUES_CP = {"pawn": 100, "knight": 320, "bishop": 330,
                                   "rook": 500, "queen": 900, "king": 0}
# Indexed by python-chess piece type (1 = pawn ... 6 = king).
_ANCHOR_VALUES_CP = (0, 100, 320, 330, 500, 900, 0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checked_manifest(path: Path, train: Path, validation: Path) -> tuple[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("dataset manifest must be an object")
    try:
        split = data["split"]
        records = data["records"]
        inputs = data["inputs"]
        schema = data["schema"]
        outputs = data["outputs"]
        contract = data["score_contract"]
        if (data["manifest_version"] != MANIFEST_VERSION
                or data["kind"] != "nnue-training-dataset"
                or data["feature_layout_id"] != DATASET_FEATURE_LAYOUT_ID
                or schema["magic"] != DATASET_MAGIC.decode("ascii")
                or schema["version"] != DATASET_VERSION
                or schema["header_size"] != DATASET_HEADER_SIZE
                or schema["record_size"] != DATASET_RECORD_SIZE
                or contract["perspective"] != "side_to_move"
                or contract["target_units"] != "normalized_evaluator_units"
                or not math.isfinite(float(contract["target_scale"]))
                or float(contract["target_scale"]) <= 0
                or split["group_key"] not in {"game_id", "root_game_id"}
                or not isinstance(split["seed"], int)
                or not 0 < split["validation_fraction"] < 1
                or split["train_group_count"] < 1
                or split["validation_group_count"] < 1
                or split["group_count"] != split["train_group_count"] + split["validation_group_count"]
                or len(split["train_game_ids_sha256"]) != 64
                or len(split["validation_game_ids_sha256"]) != 64
                or split["train_game_ids_sha256"] == split["validation_game_ids_sha256"]
                or records["total"] != records["train"] + records["validation"]
                or records["train"] < 1 or records["validation"] < 1
                or not records["sources"] or not records["phases"]
                or sum(records["sources"].values()) != records["total"]
                or sum(records["phases"].values()) != records["total"]
                or data["record_count"] != records["total"]
                or outputs["train"]["record_count"] != records["train"]
                or outputs["validation"]["record_count"] != records["validation"]
                or len(inputs["labeled_positions"]["sha256"]) != 64
                or inputs["labeled_positions"]["record_count"] != records["total"]
                or len(inputs["provenance"]["sha256"]) != 64):
            raise ValueError("incomplete dataset manifest")
        config_hash = hashlib.sha256(json.dumps(
            data["config"], sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        if config_hash != data["config_sha256"]:
            raise ValueError("dataset manifest configuration checksum mismatch")
        related = {"feature_layout_id": data["feature_layout_id"],
                   "group_key": split["group_key"], "seed": split["seed"],
                   "validation_fraction": split["validation_fraction"],
                   "schema_version": schema["version"],
                   "input_sha256": inputs["labeled_positions"]["sha256"],
                   "provenance_sha256": inputs["provenance"]["sha256"]}
        if any(data["config"].get(key) != value for key, value in related.items()):
            raise ValueError("dataset manifest configuration contradicts handoff fields")
        for label, dataset in (("train", train), ("validation", validation)):
            declared_path = _resolve_manifest_path(path, outputs[label]["path"])
            if declared_path.resolve(strict=False) != dataset.resolve(strict=False):
                raise ValueError(f"{label} dataset path does not match manifest")
            if _sha256(dataset) != outputs[label]["sha256"]:
                raise ValueError(f"{label} dataset checksum does not match manifest")
            if sum(1 for _ in read_dataset(dataset)) != outputs[label]["record_count"]:
                raise ValueError(f"{label} dataset count does not match manifest")
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
        raise ValueError("incomplete dataset manifest") from error
    return _sha256(path), data


def _training_loss(predictions, targets, *, decisive_threshold: float,
                   decisive_weight: float):
    """Give larger-magnitude teacher scores more influence in the MSE."""
    weights = torch.where(targets.abs() >= decisive_threshold, decisive_weight, 1.0)
    loss = torch.mean((predictions - targets) ** 2 * weights)
    if not torch.isfinite(loss):
        raise ValueError("training loss must be finite")
    return loss


def stm_material_cp(pieces, white_to_move: bool) -> int:
    """Physical material balance in centipawns from the side to move's view."""
    white = sum(_ANCHOR_VALUES_CP[piece_type] * (1 if color else -1)
                for _, piece_type, color in pieces)
    return white if white_to_move else -white


def material_anchor_target(material_cp: float, denominator_cp: float) -> float:
    return math.tanh(material_cp / denominator_cp)


def _material_anchor_loss(predictions, anchor_targets, eligible):
    """Mean squared anchor error over eligible rows; zero for a batch without any."""
    if not bool(eligible.any()):
        return predictions.sum() * 0.0
    loss = torch.mean((predictions[eligible] - anchor_targets[eligible]) ** 2)
    if not torch.isfinite(loss):
        raise ValueError("material anchor loss must be finite")
    return loss


def _anchor_examples(path: Path, batch_size: int):
    """``validate._examples`` tuples extended with ``(row, zobrist, stm_material_cp)``.

    The first seven fields are built exactly as in ``validate._examples`` so
    predictions and teacher targets are unchanged; the suffix only feeds the
    auxiliary material-anchor term and its terminal-mask lookup.
    """
    batch = []
    for row, (record, board) in enumerate(read_validated_boards(path)):
        pieces = board_pieces(board)
        white, black = feature_indices(board, pieces)
        material = sum(_MATERIAL_VALUES[piece_type] * (1 if color else -1)
                       for _, piece_type, color in pieces)
        white_to_move = bool(record.side_to_move)
        batch.append((white, black, white_to_move, record.target,
                      str(record.source), _phase(board, record.ply), material,
                      row, record.zobrist, stm_material_cp(pieces, white_to_move)))
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _material_anchor_config(sidecar: Path, train: Path, manifest: Path, *,
                            coefficient: float, denominator_cp: float):
    """Load the train-split terminal mask and describe every anchor parameter."""
    mask = load_terminal_mask(sidecar, "train", train, dataset_manifest=manifest)
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    entry = payload["splits"]["train"]
    policy_hash = hashlib.sha256(json.dumps(
        payload["policy"], sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    return mask, {
        "objective": "teacher_weighted_mse + coefficient * material_anchor_mse",
        "coefficient": coefficient,
        "denominator_cp": denominator_cp,
        "target": "tanh(stm_material_cp / denominator_cp)",
        "piece_values_cp": dict(MATERIAL_ANCHOR_PIECE_VALUES_CP),
        "perspective": "side_to_move",
        "reduction": "mean over terminal-mask-eligible rows of each minibatch; "
                     "zero for a minibatch without eligible rows",
        "terminal_mask": {
            "kind": MASK_KIND, "mask_version": MASK_VERSION,
            "sidecar_sha256": _sha256(sidecar),
            "dataset_manifest_sha256": payload["inputs"]["dataset_manifest"]["sha256"],
            "policy_sha256": policy_hash,
            "eligible_status": payload["policy"]["eligible_status"],
            "split": "train", "nnd_sha256": mask.nnd_sha256,
            "zobrist_sequence_sha256": entry["zobrist_sequence_sha256"],
            "records": entry["records"], "eligible_records": entry["eligible_records"],
            "excluded_records": entry["excluded_records"]},
    }


def _latest_path(checkpoint: Path) -> Path:
    return checkpoint.with_name(f"{checkpoint.stem}.latest{checkpoint.suffix}")


def _metrics_path(checkpoint: Path) -> Path:
    return checkpoint.with_name(f"{checkpoint.stem}.metrics.json")


def _manifest_source_paths(path: Path) -> list[Path]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return []
    paths = []
    inputs = data.get("inputs")
    if isinstance(inputs, dict):
        for name in ("labeled_positions", "provenance"):
            reference = inputs.get(name)
            if isinstance(reference, dict) and "path" in reference:
                paths.append(_resolve_manifest_path(path, reference["path"]))
    membership = data.get("split_membership")
    if isinstance(membership, dict) and "path" in membership:
        paths.append(_resolve_manifest_path(path, membership["path"]))
    return paths


def _publish_torch_payloads(payloads: dict[Path, dict]) -> None:
    staged = []
    try:
        for destination, payload in payloads.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            descriptor, name = tempfile.mkstemp(dir=destination.parent,
                                                prefix=f".{destination.name}.", suffix=".tmp")
            os.close(descriptor)
            temporary = Path(name)
            staged.append((temporary, destination))
            torch.save(payload, temporary)
        publish_artifacts(staged)
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)


def _publish_torch_and_json(torch_payload: dict, json_payload: dict,
                            torch_destination: Path, json_destination: Path) -> str:
    staged = []
    try:
        for destination, payload in ((torch_destination, torch_payload),
                                     (json_destination, json_payload)):
            destination.parent.mkdir(parents=True, exist_ok=True)
            descriptor, name = tempfile.mkstemp(dir=destination.parent,
                                                prefix=f".{destination.name}.", suffix=".tmp")
            os.close(descriptor)
            temporary = Path(name)
            staged.append((temporary, destination))
            if destination == torch_destination:
                torch.save(payload, temporary)
            else:
                temporary.write_text(json.dumps(payload, indent=2, sort_keys=True,
                                                allow_nan=False) + "\n", encoding="utf-8")
        checkpoint_hash = _sha256(staged[0][0])
        metrics = json.loads(staged[1][0].read_text(encoding="utf-8"))
        metrics["checkpoint_sha256"] = checkpoint_hash
        staged[1][0].write_text(json.dumps(metrics, indent=2, sort_keys=True,
                                           allow_nan=False) + "\n", encoding="utf-8")
        publish_artifacts(staged)
        return checkpoint_hash
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)


def _bounded_shuffle(path: Path, batch_size: int, buffer_size: int,
                     rng: random.Random, examples=None):
    """Shuffle a stream with at most buffer_size feature examples resident."""
    buffer = []
    for batch in (examples or _examples)(path, batch_size):
        for example in batch:
            if len(buffer) < buffer_size:
                buffer.append(example)
                continue
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = example
    rng.shuffle(buffer)
    yield from buffer


def _batches(examples, batch_size: int):
    batch = []
    for example in examples:
        batch.append(example)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def train_model(train: Path, validation: Path, manifest: Path, checkpoint: Path,
                *, epochs: int, batch_size: int = 256, learning_rate: float = 0.001,
                seed: int = 0, accumulator_size: int = ACCUMULATOR_SIZE,
                hidden_size: int = HIDDEN_SIZE, resume: bool = False,
                allow_fixture: bool = False,
                decisive_threshold: float = DEFAULT_DECISIVE_THRESHOLD,
                decisive_weight: float = DEFAULT_DECISIVE_WEIGHT,
                selection_metric: str = DEFAULT_SELECTION_METRIC,
                ordering: str = "fixed", shuffle_buffer_size: int = SHUFFLE_BUFFER_SIZE,
                patience: int | None = None, invocation: list[str] | None = None,
                new_experiment: bool = False, terminal_mask: Path | None = None,
                material_anchor_coefficient: float = DEFAULT_MATERIAL_ANCHOR_COEFFICIENT,
                material_anchor_denominator_cp: float = DEFAULT_MATERIAL_ANCHOR_DENOMINATOR_CP,
                tied_perspectives: bool = False, factorizer: bool = False,
                weight_decay: float = 0.0, track_train_metrics: bool = False):
    """Train through ``epochs`` total epochs, selecting the lowest validation metric."""
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("epochs and batch_size must be positive integers")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive integers")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    fixture_only = validate_training_architecture(
        accumulator_size, hidden_size, allow_fixture=allow_fixture
    )
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if (not math.isfinite(decisive_threshold)
            or not 0.0 < decisive_threshold <= 1.0):
        raise ValueError("decisive_threshold must be finite and in (0, 1]")
    if not math.isfinite(decisive_weight) or decisive_weight < 1.0:
        raise ValueError("decisive_weight must be finite and at least 1")
    if selection_metric not in {"mse", "mae"}:
        raise ValueError("selection_metric must be mse or mae")
    if ordering not in {"fixed", "shuffle"}:
        raise ValueError("ordering must be fixed or shuffle")
    if (not isinstance(shuffle_buffer_size, int) or isinstance(shuffle_buffer_size, bool)
            or shuffle_buffer_size < 1):
        raise ValueError("shuffle_buffer_size must be positive")
    if patience is not None and (not isinstance(patience, int) or isinstance(patience, bool)
                                 or patience < 1):
        raise ValueError("patience must be a positive integer or None")
    if (isinstance(material_anchor_coefficient, bool)
            or not math.isfinite(material_anchor_coefficient)
            or material_anchor_coefficient < 0):
        raise ValueError("material_anchor_coefficient must be finite and non-negative")
    if (isinstance(material_anchor_denominator_cp, bool)
            or not math.isfinite(material_anchor_denominator_cp)
            or material_anchor_denominator_cp <= 0):
        raise ValueError("material_anchor_denominator_cp must be finite and positive")
    if material_anchor_coefficient > 0 and terminal_mask is None:
        raise ValueError("a material anchor requires a terminal mask sidecar")

    train, validation, manifest, checkpoint = map(
        lambda item: Path(item).expanduser().resolve(strict=False),
        (train, validation, manifest, checkpoint))
    if terminal_mask is not None:
        terminal_mask = Path(terminal_mask).expanduser().resolve(strict=False)
    latest, metrics_path = _latest_path(checkpoint), _metrics_path(checkpoint)
    source_paths = _manifest_source_paths(manifest)
    validate_artifact_paths(
        (train, validation, manifest, *source_paths,
         *(() if terminal_mask is None else (terminal_mask,))),
        (checkpoint, latest, metrics_path),
    )
    # This is a source + record + game/root-game proof, before any model creation.
    manifest_hash, manifest_data = _checked_manifest(manifest, train, validation)
    split_proof = verify_split_membership(train, validation, manifest)
    target_scale = float(manifest_data["score_contract"]["target_scale"])
    if (not math.isclose(float(split_proof["target_scale"]), target_scale,
                         rel_tol=1e-9, abs_tol=1e-12)
            or split_proof["score_contract"] != manifest_data["score_contract"]):
        raise ValueError("split proof score contract does not match the dataset manifest")
    config = {"seed": seed, "batch_size": batch_size, "learning_rate": learning_rate,
              "feature_count": FEATURE_COUNT, "accumulator_size": accumulator_size,
              "hidden_size": hidden_size, "decisive_threshold": decisive_threshold,
              "decisive_weight": decisive_weight, "dataset_target_scale": target_scale,
              "selection_metric": selection_metric, "ordering": ordering,
              "shuffle_buffer_size": shuffle_buffer_size, "patience": patience}
    if fixture_only:
        config["fixture_only"] = True
    # Optional model/optimizer choices are present only when enabled, so
    # baseline configs (and their resume checks) are unchanged.
    if tied_perspectives:
        config["tied_perspectives"] = True
    if factorizer:
        config["factorizer"] = True
    if weight_decay:
        config["weight_decay"] = weight_decay
    anchor_mask = None
    if terminal_mask is not None:
        # Present only when the anchor is configured, so baseline configs (and
        # their resume checks) are unchanged.
        anchor_mask, config["material_anchor"] = _material_anchor_config(
            terminal_mask, train, manifest,
            coefficient=float(material_anchor_coefficient),
            denominator_cp=float(material_anchor_denominator_cp))
    config_bytes = json.dumps(config, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False, allow_nan=False).encode()
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    validation_hash = _sha256(validation)
    evaluation_config = {"batch_size": batch_size, "metric_version": METRIC_VERSION,
                         "group_definitions": EVALUATION_GROUP_DEFINITIONS}
    evaluation_hash = hashlib.sha256(json.dumps(
        evaluation_config, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    previous_rng = torch.get_rng_state()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(seed)
        with torch.device("cpu"):
            model = model_from_config(config)
        model = model.to(device="cpu", dtype=torch.float32)
        if weight_decay:
            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                          weight_decay=weight_decay)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        py_rng = random.Random(seed)
        start_epoch = 0
        history = []
        best_epoch = 0
        best_score = math.inf
        stale_epochs = 0
        resume_path = latest if latest.exists() else checkpoint
        resume_info = None
        saved = None
        if resume:
            parent_hash = _sha256(resume_path)  # before this run replaces it
            try:
                saved = torch.load(resume_path, map_location="cpu", weights_only=False)
            except TypeError:
                saved = torch.load(resume_path, map_location="cpu")
            if saved["config"] != config or saved["dataset_manifest_sha256"] != manifest_hash:
                raise ValueError("checkpoint configuration or dataset manifest mismatch")
            start_epoch = saved["epoch"]
            resume_info = {"parent_checkpoint_path": str(resume_path),
                           "parent_checkpoint_sha256": parent_hash,
                           "start_epoch": start_epoch}
            if start_epoch > epochs:
                raise ValueError("checkpoint epoch exceeds requested epochs")
            model.load_state_dict(saved["model_state_dict"])
            optimizer.load_state_dict(saved["optimizer_state_dict"])
            torch.set_rng_state(saved["torch_rng_state"])
            py_rng.setstate(saved["shuffle_rng_state"])
            history = saved.get("history", [])
            best_epoch = saved.get("best_epoch", 0)
            best_score = saved.get("best_score", math.inf)
            stale_epochs = saved.get("stale_epochs", 0)

        run_record = build_run_record(
            tool="training.nnue.train", config=config, seed=seed,
            invocation=invocation if invocation is not None else [],
            invocation_source="captured" if invocation is not None else "reconstructed",
            input_paths={"train": train, "validation": validation, "manifest": manifest,
                         **{f"proof_source_{index}": path
                            for index, path in enumerate(source_paths)},
                         **({} if terminal_mask is None
                            else {"terminal_mask": terminal_mask})},
            code_paths=(
                Path(__file__), Path(__file__).with_name("validate.py"),
                Path(__file__).with_name("model.py"),
                Path(__file__).with_name("dataset.py"),
                Path(__file__).with_name("manifest.py"),
                Path(__file__).with_name("features.py"),
                Path(__file__).with_name("sample_positions.py"),
                Path(__file__).parents[1] / "teacher.py",
                Path(__file__).with_name("spec.py"),
                Path(__file__).with_name("terminal_mask.py"),
                Path(__file__).parents[1] / "run_record.py",
                Path(__file__).parents[1] / "artifacts.py",
            ), resume=resume_info)
        if resume_info is not None:
            parent_record = saved.get("metadata", {}).get("run_record")
            differences = continuation_differences(parent_record, run_record)
            if differences and not new_experiment:
                raise ValueError("incompatible continuation (pass new_experiment/"
                                 "--new-experiment to declare a new experiment): "
                                 + "; ".join(differences))
            parent_resume = (parent_record.get("resume")
                             if isinstance(parent_record, dict) else None)
            resume_info.update({
                "continuation": "new_experiment" if differences else "same_environment",
                "differences": differences,
                "parent_resume": parent_resume})
            run_record["resume"] = resume_info

        def identity(epoch: int) -> dict:
            count = split_proof["validation_records"]
            return {"config_sha256": config_hash,
                    "validation_dataset_sha256": validation_hash,
                    "count": count, "metric_version": METRIC_VERSION,
                    "evaluation_config": evaluation_config,
                    "evaluation_config_sha256": evaluation_hash, "epoch": epoch}

        def payload(epoch: int, *, is_selected: bool) -> dict:
            metadata = {"dataset_manifest": {"path": str(manifest),
                                               "sha256": manifest_hash,
                                               "verification": "verified_local"},
                        "dataset_target_scale": target_scale,
                        "dataset_score_contract": manifest_data["score_contract"],
                        "validation_identity": identity(best_epoch if is_selected else epoch),
                        "run_record": run_record}
            if is_selected:
                metadata["selection"] = {
                    "epoch": best_epoch, "criterion": selection_metric,
                    "ordering": ordering, "stopping": {"patience": patience},
                    "history": history}
            return {"epoch": epoch, "config": config,
                    "dataset_manifest_sha256": manifest_hash,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "torch_rng_state": torch.get_rng_state(),
                    "shuffle_rng_state": py_rng.getstate(), "history": history,
                    "best_epoch": best_epoch, "best_score": best_score,
                    "stale_epochs": stale_epochs, "split_proof": split_proof,
                    "metadata": metadata}

        remaining_epochs = (range(start_epoch + 1, epochs + 1)
                            if patience is None or stale_epochs < patience else ())
        for epoch in remaining_epochs:
            model.train()
            source = _examples if anchor_mask is None else _anchor_examples
            if ordering == "shuffle":
                epoch_examples = _bounded_shuffle(train, batch_size, shuffle_buffer_size,
                                                  py_rng, source)
            else:
                epoch_examples = (example for batch in source(train, batch_size)
                                  for example in batch)
            totals = {"batches": 0, "rows": 0, "eligible_rows": 0,
                      "teacher_loss_sum": 0.0, "anchor_loss_sum": 0.0}
            for batch in _batches(epoch_examples, batch_size):
                targets = torch.tensor([example[3] for example in batch],
                                       dtype=torch.float32, device="cpu")
                optimizer.zero_grad()
                predictions = _predictions(model, batch)
                loss = _training_loss(predictions, targets,
                                      decisive_threshold=decisive_threshold,
                                      decisive_weight=decisive_weight)
                if anchor_mask is not None:
                    eligible = torch.tensor(anchor_mask.eligibility(
                        [example[7] for example in batch],
                        [example[8] for example in batch]), dtype=torch.bool)
                    anchor_targets = torch.tensor(
                        [material_anchor_target(example[9], material_anchor_denominator_cp)
                         for example in batch], dtype=torch.float32, device="cpu")
                    anchor = _material_anchor_loss(predictions, anchor_targets, eligible)
                    totals["batches"] += 1
                    totals["rows"] += len(batch)
                    totals["eligible_rows"] += int(eligible.sum())
                    totals["teacher_loss_sum"] += loss.item()
                    totals["anchor_loss_sum"] += anchor.item()
                    loss = loss + material_anchor_coefficient * anchor
                loss.backward()
                optimizer.step()
            validation_metrics = validate_model(validation, model, config)
            metric = float(validation_metrics[selection_metric])
            if not math.isfinite(metric):
                raise ValueError("validation selection metric must be finite")
            improved = metric < best_score
            entry = {"epoch": epoch, "validation": validation_metrics}
            if track_train_metrics:
                entry["train"] = validate_model(train, model, config)
            if anchor_mask is not None and totals["batches"]:
                entry["training_objective"] = {
                    "batches": totals["batches"], "rows": totals["rows"],
                    "anchor_eligible_rows": totals["eligible_rows"],
                    "mean_batch_teacher_loss": totals["teacher_loss_sum"] / totals["batches"],
                    "mean_batch_material_anchor_loss":
                        totals["anchor_loss_sum"] / totals["batches"]}
            history.append(entry)
            if improved:
                best_score, best_epoch, stale_epochs = metric, epoch, 0
            else:
                stale_epochs += 1
            saves = {latest: payload(epoch, is_selected=False)}
            if improved:
                saves[checkpoint] = payload(epoch, is_selected=True)
            _publish_torch_payloads(saves)
            if patience is not None and stale_epochs >= patience:
                break

        if best_epoch == 0:
            raise ValueError("training completed without a selected checkpoint")
        best = torch.load(checkpoint, map_location="cpu", weights_only=False)
        best["metadata"]["selection"] = {
            "epoch": best_epoch, "criterion": selection_metric,
            "ordering": ordering,
            "stopping": {"patience": patience, "epochs_run": len(history),
                         "stopped_by_patience": (patience is not None
                                                 and stale_epochs >= patience)},
            "history": history}
        model.load_state_dict(best["model_state_dict"])
        report = {"metric_version": METRIC_VERSION, "epoch": best_epoch,
                  "seed": seed, "dataset_manifest_sha256": manifest_hash,
                  "split_proof": split_proof, "selection_metric": selection_metric,
                  "history": history,
                  "train": validate_model(train, model, config),
                  "validation": validate_model(validation, model, config)}
        external_metrics = {"checkpoint_sha256": "",
                            "config_sha256": config_hash,
                            "dataset_manifest_sha256": manifest_hash,
                            "validation_dataset_sha256": validation_hash,
                            "count": split_proof["validation_records"],
                            "metric_version": METRIC_VERSION,
                            "evaluation_config": evaluation_config,
                            "evaluation_config_sha256": evaluation_hash,
                            "epoch": best_epoch, "selection_metric": selection_metric,
                            "metrics": report["validation"]}
        checkpoint_hash = _publish_torch_and_json(best, external_metrics,
                                                 checkpoint, metrics_path)
        report["checkpoint_sha256"] = checkpoint_hash
        report["metrics_path"] = str(metrics_path)
        return report
    finally:
        torch.set_rng_state(previous_rng)
        torch.use_deterministic_algorithms(previous_deterministic)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "validation", "manifest", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--accumulator-size", type=int, choices=(64, 256, 512), default=256)
    parser.add_argument("--hidden-size", type=int, choices=(16, 32), default=32)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--new-experiment", action="store_true",
                        help="allow resuming across changed code/dependency/thread settings")
    parser.add_argument("--selection-metric", choices=("mse", "mae"), default="mse")
    parser.add_argument("--ordering", choices=("fixed", "shuffle"), default="fixed")
    parser.add_argument("--shuffle-buffer-size", type=int, default=SHUFFLE_BUFFER_SIZE)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--decisive-threshold", type=float,
                        default=DEFAULT_DECISIVE_THRESHOLD)
    parser.add_argument("--decisive-weight", type=float,
                        default=DEFAULT_DECISIVE_WEIGHT)
    parser.add_argument("--terminal-mask", type=Path,
                        help="terminal-mask sidecar for the training split; enables "
                             "the material-anchor term")
    parser.add_argument("--material-anchor-coefficient", type=float,
                        default=DEFAULT_MATERIAL_ANCHOR_COEFFICIENT)
    parser.add_argument("--material-anchor-denominator-cp", type=float,
                        default=DEFAULT_MATERIAL_ANCHOR_DENOMINATOR_CP)
    parser.add_argument("--tied-perspectives", action="store_true",
                        help="share one transformer between both perspectives")
    parser.add_argument("--factorizer", action="store_true",
                        help="train shared piece-square rows folded into HalfKP at export")
    parser.add_argument("--weight-decay", type=float, default=0.0,
                        help="AdamW decoupled weight decay; 0 keeps plain Adam")
    parser.add_argument("--track-train-metrics", action="store_true",
                        help="record training-split metrics in every history entry")
    args = parser.parse_args(argv)
    if (args.accumulator_size, args.hidden_size) not in SUPPORTED_ARCHITECTURES:
        print(f"training failed: supported dimensions are {describe_architectures()}",
              file=sys.stderr)
        return 2
    try:
        report = train_model(args.train, args.validation, args.manifest, args.checkpoint,
                             epochs=args.epochs, batch_size=args.batch_size,
                             learning_rate=args.learning_rate, seed=args.seed,
                             accumulator_size=args.accumulator_size,
                             hidden_size=args.hidden_size, resume=args.resume,
                             new_experiment=args.new_experiment,
                             selection_metric=args.selection_metric,
                             ordering=args.ordering,
                             shuffle_buffer_size=args.shuffle_buffer_size,
                             patience=args.patience,
                             decisive_threshold=args.decisive_threshold,
                             decisive_weight=args.decisive_weight,
                             terminal_mask=args.terminal_mask,
                             material_anchor_coefficient=args.material_anchor_coefficient,
                             material_anchor_denominator_cp=args.material_anchor_denominator_cp,
                             tied_perspectives=args.tied_perspectives,
                             factorizer=args.factorizer,
                             weight_decay=args.weight_decay,
                             track_train_metrics=args.track_train_metrics,
                             invocation=list(sys.argv if argv is None else [sys.argv[0], *argv]))
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"training failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
