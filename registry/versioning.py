from __future__ import annotations


def major_version(version: str) -> int:
    """Extract the semantic-version major component."""

    return int(version.split(".", maxsplit=1)[0])


def check_compatibility(
    current_version: str,
    artifact_version: str,
) -> dict:
    """Check registry compatibility by major version."""

    compatible = (
        major_version(current_version)
        == major_version(artifact_version)
    )

    return {
        "current_registry_version": current_version,
        "artifact_registry_version": artifact_version,
        "compatible": compatible,
        "migration_required": not compatible,
    }
