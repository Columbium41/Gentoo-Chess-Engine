"""Collision checks and rollback-safe publication for related artifacts."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path


def _canonical(path: Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


_MAX_PROVENANCE_JSON_BYTES = 64 * 1024 * 1024
_REFERENCE_KEYS = frozenset({"dataset_manifest", "config_manifest"})


def _reference_paths(value: object, base: Path) -> list[Path]:
    """Collect path references (mappings with path+sha256, or named manifest refs)."""
    found: list[Path] = []
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            raw = node.get("path")
            if isinstance(raw, str) and raw and "sha256" in node:
                found.append(_resolve_reference(raw, base))
            for key, child in node.items():
                if key in _REFERENCE_KEYS and isinstance(child, str) and child:
                    found.append(_resolve_reference(child, base))
                elif isinstance(child, (dict, list)):
                    stack.append(child)
        elif isinstance(node, list):
            stack.extend(child for child in node if isinstance(child, (dict, list)))
    return found


def _resolve_reference(raw: str, base: Path) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else Path(base) / path


def transitive_provenance_paths(
    roots: Iterable[Path] = (), documents: Iterable[tuple[object, Path]] = (),
) -> list[Path]:
    """Return referenced provenance inputs, following JSON manifests transitively.

    ``roots`` are JSON manifests to read; ``documents`` are already-loaded
    ``(metadata, base_directory)`` pairs such as checkpoint metadata.
    Referenced paths need not exist: a missing path is still a forbidden
    output. Non-JSON or oversized references are returned but not followed.
    """
    result: dict[Path, Path] = {}
    pending: list[tuple[object, Path]] = list(documents)
    visited: set[Path] = set()

    def visit_file(path: Path) -> None:
        canonical = _canonical(path)
        if canonical in visited:
            return
        visited.add(canonical)
        try:
            if (canonical.suffix.lower() != ".json" or not canonical.is_file()
                    or canonical.stat().st_size > _MAX_PROVENANCE_JSON_BYTES):
                return
            pending.append((json.loads(canonical.read_text(encoding="utf-8")), canonical.parent))
        except (OSError, ValueError):
            return

    for root in roots:
        result[_canonical(root)] = Path(root)
        visit_file(Path(root))
    while pending:
        document, base = pending.pop()
        for path in _reference_paths(document, base):
            key = _canonical(path)
            result.setdefault(key, path)
            visit_file(path)
    return list(result.values())


def validate_artifact_paths(
    inputs: Iterable[Path], outputs: Iterable[Path]
) -> None:
    """Reject destinations that alias an input or another destination."""
    input_paths = {_canonical(path) for path in inputs}
    output_paths: set[Path] = set()
    for path in outputs:
        canonical = _canonical(path)
        if canonical in input_paths:
            raise ValueError(f"artifact output collides with input: {path}")
        if canonical in output_paths:
            raise ValueError(f"artifact output paths collide: {path}")
        output_paths.add(canonical)


def publish_artifacts(
    staged: Iterable[tuple[Path, Path]], *, manifest_last: Path | None = None
) -> None:
    """Move staged files into place as one rollback-safe publication set.

    Existing destinations are backed up beside themselves. Any replacement
    failure removes installed files and restores the old set.
    """
    files = [(Path(source), Path(destination)) for source, destination in staged]
    validate_artifact_paths((source for source, _ in files), (destination for _, destination in files))
    destinations = [_canonical(destination) for _, destination in files]
    if len(set(destinations)) != len(destinations):
        raise ValueError("artifact output paths collide")
    if manifest_last is not None:
        manifest_key = _canonical(manifest_last)
        if manifest_key not in destinations:
            raise ValueError("manifest_last must be one of the staged destinations")
        files.sort(key=lambda pair: _canonical(pair[1]) == manifest_key)

    backups: dict[Path, Path] = {}
    installed: list[Path] = []
    unrecovered: set[Path] = set()
    try:
        for source, destination in files:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() or destination.is_symlink():
                fd, name = tempfile.mkstemp(
                    prefix=f".{destination.name}.", suffix=".bak", dir=destination.parent
                )
                os.close(fd)
                backup = Path(name)
                backup.unlink()
                os.replace(destination, backup)
                backups[destination] = backup
            os.replace(source, destination)
            installed.append(destination)
    except BaseException as publication_error:
        for destination in reversed(installed):
            try:
                destination.unlink(missing_ok=True)
            except OSError as remove_error:
                publication_error.add_note(
                    f"could not remove partially installed artifact {destination}: {remove_error}"
                )
        for destination, backup in backups.items():
            if backup.exists():
                try:
                    os.replace(backup, destination)
                except OSError as restore_error:
                    unrecovered.add(backup)
                    publication_error.add_note(
                        f"could not restore {destination}: {restore_error}; "
                        f"prior artifact retained at {backup}"
                    )
        raise
    finally:
        for source, _ in files:
            source.unlink(missing_ok=True)
        for backup in backups.values():
            if backup not in unrecovered:
                backup.unlink(missing_ok=True)


__all__ = ["publish_artifacts", "transitive_provenance_paths", "validate_artifact_paths"]
