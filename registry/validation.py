from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence


def validate_directory_structure(
    directory_map: Mapping[str, Path],
    metadata: Mapping[str, Any],
) -> dict:
    """Validate all registered directories."""

    missing = [
        str(path)
        for path in directory_map.values()
        if not path.is_dir()
    ]

    return {
        **dict(metadata),
        "expected_directory_count": len(directory_map),
        "missing_directory_count": len(missing),
        "missing_directories": missing,
        "valid": len(missing) == 0,
    }


def validate_manifest(
    manifest: Mapping[str, Any],
    required_fields: Sequence[str],
) -> dict:
    """Validate required manifest fields."""

    missing = [
        field
        for field in required_fields
        if field not in manifest
    ]

    return {
        "required_field_count": len(required_fields),
        "missing_field_count": len(missing),
        "missing_fields": missing,
        "valid": len(missing) == 0,
    }


def validate_source_files(
    source_files: Mapping[str, Path],
) -> dict:
    """Report Source Dataset file availability."""

    details = {}

    for split, path in source_files.items():
        details[split] = {
            "path": str(path),
            "exists": path.is_file(),
            "size_bytes": (
                path.stat().st_size
                if path.is_file()
                else None
            ),
        }

    missing = [
        split
        for split, detail in details.items()
        if not detail["exists"]
    ]

    return {
        "files": details,
        "missing_splits": missing,
        "valid": len(missing) == 0,
    }
