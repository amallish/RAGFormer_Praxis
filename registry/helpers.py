from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence


def validate_choice(
    value: str,
    allowed: Sequence[str],
    field_name: str,
) -> str:
    """Validate an experimental dimension value."""

    if value not in allowed:
        raise ValueError(
            f"Invalid {field_name}: {value!r}. "
            f"Expected one of {tuple(allowed)}."
        )

    return value


def resolve_directory(
    directory_map: Mapping[str, Path],
    logical_key: str,
    create: bool = False,
) -> Path:
    """Resolve a registered directory by logical key."""

    try:
        path = directory_map[logical_key]
    except KeyError as exc:
        raise KeyError(
            f"Unknown registry directory key: {logical_key}"
        ) from exc

    if create:
        path.mkdir(parents=True, exist_ok=True)

    return path
