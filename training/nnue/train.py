"""Train the reference NNUE from a provenance checked Phase 6 handoff."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import torch

from .dataset import (DATASET_FEATURE_LAYOUT_ID, DATASET_HEADER_SIZE, DATASET_MAGIC,
                      DATASET_RECORD_SIZE, DATASET_VERSION, read_dataset)
from .manifest import MANIFEST_VERSION
from .model import NnueModel
from .spec import ACCUMULATOR_SIZE, FEATURE_COUNT, HIDDEN_SIZE
from .validate import _examples, _predictions, validate_model


DEFAULT_DECISIVE_THRESHOLD = 0.25
DEFAULT_DECISIVE_WEIGHT = 2.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checked_manifest(path: Path, train: Path, validation: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("dataset manifest must be an object")
    try:
        split, records, outputs, schema, inputs = (data[key] for key in
                                                   ("split", "records", "outputs", "schema", "inputs"))
        complete = (
            data["manifest_version"] == MANIFEST_VERSION
            and data["kind"] == "nnue-training-dataset"
            and data["feature_layout_id"] == DATASET_FEATURE_LAYOUT_ID
            and schema["magic"] == DATASET_MAGIC.decode("ascii")
            and schema["version"] == DATASET_VERSION
            and schema["header_size"] == DATASET_HEADER_SIZE
            and schema["record_size"] == DATASET_RECORD_SIZE
            and data["score_contract"]["perspective"] == "side_to_move"
            and data["score_contract"]["target_units"] == "normalized_evaluator_units"
            and data["score_contract"]["target_scale"] > 0
            and bool(data["teacher"]["identity"])
            and split["group_key"] == "game_id"
            and isinstance(split["seed"], int)
            and 0 < split["validation_fraction"] < 1
            and split["train_group_count"] > 0
            and split["validation_group_count"] > 0
            and split["group_count"] == split["train_group_count"] + split["validation_group_count"]
            and len(split["train_game_ids_sha256"]) == 64
            and len(split["validation_game_ids_sha256"]) == 64
            and split["train_game_ids_sha256"] != split["validation_game_ids_sha256"]
            and records["total"] == records["train"] + records["validation"]
            and records["train"] > 0 and records["validation"] > 0
            and bool(records["sources"]) and bool(records["phases"])
            and sum(records["sources"].values()) == records["total"]
            and sum(records["phases"].values()) == records["total"]
            and data["record_count"] == records["total"]
            and outputs["train"]["record_count"] == records["train"]
            and outputs["validation"]["record_count"] == records["validation"]
            and len(inputs["labeled_positions"]["sha256"]) == 64
            and inputs["labeled_positions"]["record_count"] == records["total"]
            and len(inputs["provenance"]["sha256"]) == 64
            and bool(inputs["labeled_positions"]["path"])
            and bool(inputs["provenance"]["path"])
            and all(key in data for key in ("config", "config_sha256"))
        )
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise ValueError("incomplete dataset manifest") from error
    if not complete:
        raise ValueError("incomplete dataset manifest")
    config_hash = hashlib.sha256(json.dumps(data["config"], sort_keys=True,
                                         separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    if config_hash != data["config_sha256"]:
        raise ValueError("dataset manifest configuration checksum mismatch")
    related_fields = {
        "feature_layout_id": data["feature_layout_id"],
        "group_key": split["group_key"],
        "seed": split["seed"],
        "validation_fraction": split["validation_fraction"],
        "schema_version": schema["version"],
        "input_sha256": inputs["labeled_positions"]["sha256"],
        "provenance_sha256": inputs["provenance"]["sha256"],
    }
    try:
        consistent = all(data["config"][key] == value
                         for key, value in related_fields.items())
    except (KeyError, TypeError) as error:
        raise ValueError("incomplete dataset manifest configuration") from error
    if not consistent:
        raise ValueError("dataset manifest configuration contradicts handoff fields")
    for label, dataset in (("train", train), ("validation", validation)):
        if _sha256(dataset) != outputs[label]["sha256"]:
            raise ValueError(f"{label} dataset checksum does not match manifest")
        if sum(1 for _ in read_dataset(dataset)) != records[label]:
            raise ValueError(f"{label} dataset count does not match manifest")
    return _sha256(path)


def _training_loss(predictions, targets, *, decisive_threshold: float,
                   decisive_weight: float):
    """Give larger-magnitude teacher scores more influence in the MSE."""
    weights = torch.where(
        targets.abs() >= decisive_threshold,
        decisive_weight,
        1.0,
    )
    return torch.mean((predictions - targets) ** 2 * weights)


def train_model(train: Path, validation: Path, manifest: Path, checkpoint: Path,
                *, epochs: int, batch_size: int = 256, learning_rate: float = 0.001,
                seed: int = 0, accumulator_size: int = ACCUMULATOR_SIZE,
                hidden_size: int = HIDDEN_SIZE, resume: bool = False,
                decisive_threshold: float = DEFAULT_DECISIVE_THRESHOLD,
                decisive_weight: float = DEFAULT_DECISIVE_WEIGHT):
    """Train through ``epochs`` total epochs and save an epoch-boundary checkpoint."""
    if not isinstance(epochs, int) or epochs < 1 or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive integers")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if (not math.isfinite(decisive_threshold)
            or not 0.0 < decisive_threshold <= 1.0):
        raise ValueError("decisive_threshold must be finite and in (0, 1]")
    if not math.isfinite(decisive_weight) or decisive_weight < 1.0:
        raise ValueError("decisive_weight must be finite and at least 1")
    train, validation, manifest, checkpoint = map(Path, (train, validation, manifest, checkpoint))
    manifest_hash = _checked_manifest(manifest, train, validation)
    config = {"seed": seed, "batch_size": batch_size, "learning_rate": learning_rate,
              "feature_count": FEATURE_COUNT, "accumulator_size": accumulator_size,
              "hidden_size": hidden_size,
              "decisive_threshold": decisive_threshold,
              "decisive_weight": decisive_weight}
    previous_rng = torch.get_rng_state()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(seed)
        with torch.device("cpu"):
            model = NnueModel(FEATURE_COUNT, accumulator_size, hidden_size)
        model = model.to(device="cpu", dtype=torch.float32)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        start_epoch = 0
        if resume:
            try:
                saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            except TypeError:
                saved = torch.load(checkpoint, map_location="cpu")
            if saved["config"] != config or saved["dataset_manifest_sha256"] != manifest_hash:
                raise ValueError("checkpoint configuration or dataset manifest mismatch")
            start_epoch = saved["epoch"]
            if start_epoch > epochs:
                raise ValueError("checkpoint epoch exceeds requested epochs")
            model.load_state_dict(saved["model_state_dict"])
            optimizer.load_state_dict(saved["optimizer_state_dict"])
            torch.set_rng_state(saved["torch_rng_state"])

        def save_checkpoint(epoch: int, metrics: dict | None = None) -> None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                dir=checkpoint.parent, prefix=f".{checkpoint.name}.", suffix=".tmp"
            )
            os.close(descriptor)
            temporary = Path(temporary_name)
            try:
                payload = {"epoch": epoch, "config": config,
                           "dataset_manifest_sha256": manifest_hash,
                           "model_state_dict": model.state_dict(),
                           "optimizer_state_dict": optimizer.state_dict(),
                           "torch_rng_state": torch.get_rng_state(),
                           "metadata": {"dataset_manifest": {"path": str(manifest),
                                                              "sha256": manifest_hash}}}
                if metrics is not None:
                    payload["metrics"] = metrics
                torch.save(payload, temporary)
                os.replace(temporary, checkpoint)
            finally:
                temporary.unlink(missing_ok=True)

        for epoch in range(start_epoch + 1, epochs + 1):
            model.train()
            for batch in _examples(train, batch_size):
                targets = torch.tensor([example[3] for example in batch],
                                       dtype=torch.float32, device="cpu")
                optimizer.zero_grad()
                predictions = _predictions(model, batch)
                loss = _training_loss(
                    predictions, targets,
                    decisive_threshold=decisive_threshold,
                    decisive_weight=decisive_weight,
                )
                loss.backward()
                optimizer.step()
            save_checkpoint(epoch)
        report = {"epoch": epochs, "seed": seed, "dataset_manifest_sha256": manifest_hash,
                  "train": validate_model(train, model, config),
                  "validation": validate_model(validation, model, config)}
        save_checkpoint(epochs, report)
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
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--decisive-threshold", type=float,
                        default=DEFAULT_DECISIVE_THRESHOLD)
    parser.add_argument("--decisive-weight", type=float,
                        default=DEFAULT_DECISIVE_WEIGHT)
    args = parser.parse_args(argv)
    try:
        report = train_model(args.train, args.validation, args.manifest, args.checkpoint,
                             epochs=args.epochs, batch_size=args.batch_size,
                             learning_rate=args.learning_rate, seed=args.seed,
                             resume=args.resume,
                             decisive_threshold=args.decisive_threshold,
                             decisive_weight=args.decisive_weight)
    except (OSError, ValueError, KeyError) as error:
        print(f"training failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main", "train_model"]
