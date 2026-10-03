"""Compact, standard-library run identities shared by training tools."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from collections.abc import Mapping, Sequence, Iterable
from importlib import metadata
from pathlib import Path
from typing import Any


_THREAD_ENV = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS",
)
_DEPENDENCIES = {
    "torch": "torch", "numpy": "numpy", "python-chess": "python-chess",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _torch_settings() -> tuple[int | None, int | None, bool | None]:
    try:
        import torch
    except ImportError:
        return None, None, None
    return (
        torch.get_num_threads(), torch.get_num_interop_threads(),
        torch.are_deterministic_algorithms_enabled(),
    )


def build_run_record(
    *, tool: str, config: Mapping[str, object], seed: int | None = None,
    invocation: Sequence[str] | None = None,
    invocation_source: str = "captured",
    input_paths: Mapping[str, Path] | None = None,
    code_paths: Iterable[Path] = (),
    resume: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """Capture configuration, invocation, source/input hashes, and runtime IDs."""
    if invocation_source not in {"captured", "reconstructed"}:
        raise ValueError("invocation_source must be captured or reconstructed")
    config_value = dict(config)
    try:
        config_hash = hashlib.sha256(_canonical_json(config_value)).hexdigest()
    except (TypeError, ValueError) as error:
        raise ValueError("run config must be finite JSON data") from error
    code = {str(Path(path).resolve()): _sha256(Path(path)) for path in code_paths}
    inputs: dict[str, dict[str, str | None]] = {}
    for name, raw_path in (input_paths or {}).items():
        path = Path(raw_path).expanduser().resolve(strict=False)
        present = path.is_file()
        inputs[str(name)] = {
            "path": str(path), "sha256": _sha256(path) if present else None,
            "verification": "verified_local" if present else "identity_only",
        }
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name, distribution in _DEPENDENCIES.items():
        try:
            versions[name] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            versions[name] = None
    deterministic = config_value.get(
        "deterministic", config_value.get("deterministic_algorithms")
    )
    torch_threads, torch_interop_threads, torch_deterministic = _torch_settings()
    if deterministic is None:
        deterministic = torch_deterministic
    record = {
        "run_record_version": 1,
        "tool": tool,
        "config": config_value,
        "config_sha256": config_hash,
        "seed": seed,
        "invocation": {
            "argv": list(invocation if invocation is not None else sys.argv),
            "source": invocation_source,
            "python_executable": str(Path(sys.executable).resolve()),
        },
        "code": code,
        "inputs": inputs,
        "dependencies": versions,
        "threads": {
            "cpu_count": os.cpu_count(),
            "torch_intraop": torch_threads,
            "torch_interop": torch_interop_threads,
            "environment": {name: os.environ.get(name) for name in _THREAD_ENV},
        },
        "deterministic": deterministic,
    }
    if resume is not None:
        record["resume"] = dict(resume)
    return record


def continuation_differences(previous: object, current: Mapping[str, Any]) -> list[str]:
    """List behavior, dependency, determinism, and thread differences between records.

    Code is compared by file name so relocating a checkout is not a difference.
    An absent or malformed parent record is itself a difference.
    """
    if not isinstance(previous, Mapping) or previous.get("run_record_version") != 1:
        return ["parent run record is missing or unsupported"]
    differences = []

    def names(record: Mapping[str, Any]) -> dict[str, object]:
        code = record.get("code")
        return {Path(path).name: digest for path, digest in code.items()} \
            if isinstance(code, Mapping) else {}

    old_code, new_code = names(previous), names(current)
    for name in sorted(old_code.keys() | new_code.keys()):
        if old_code.get(name) != new_code.get(name):
            differences.append(f"code changed: {name}")
    for section, keys in (("dependencies", None), ("threads", ("torch_intraop",
                          "torch_interop", "environment"))):
        old, new = previous.get(section), current.get(section)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            differences.append(f"{section} missing from parent run record")
            continue
        for key in sorted(set(keys or (old.keys() | new.keys()))):
            if old.get(key) != new.get(key):
                differences.append(f"{section} changed: {key}")
    if previous.get("deterministic") != current.get("deterministic"):
        differences.append("deterministic setting changed")
    return differences


__all__ = ["build_run_record", "continuation_differences"]
