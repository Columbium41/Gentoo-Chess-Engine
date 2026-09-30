"""Collision checks and rollback-safe publication for related artifacts."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path


def _canonical(path: Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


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


__all__ = ["publish_artifacts", "validate_artifact_paths"]
