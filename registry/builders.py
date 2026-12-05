from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence


def build_directory_map(
    project_root: Path,
    static_paths: Sequence[str],
    ratios: Sequence[str],
    models: Sequence[str],
    prepared_subdirectories: Sequence[str],
    cache_subdirectories: Sequence[str],
    debug_subdirectories: Sequence[str],
    evaluation_subdirectories: Sequence[str],
    explainability_subdirectories: Sequence[str],
) -> Dict[str, Path]:
    """Build the complete logical-key-to-path directory map."""

    directory_map: Dict[str, Path] = {}

    for relative in static_paths:
        logical_key = relative.replace("/", ".")
        directory_map[logical_key] = project_root / relative

    for ratio in ratios:
        prepared_root = project_root / "data" / "prepared_model_inputs" / ratio
        directory_map[
            f"data.prepared_model_inputs.{ratio}"
        ] = prepared_root

        for subdirectory in prepared_subdirectories:
            directory_map[
                f"data.prepared_model_inputs.{ratio}.{subdirectory}"
            ] = prepared_root / subdirectory

        for model in models:
            cache_root = project_root / "cache" / ratio / model
            directory_map[f"cache.{ratio}.{model}"] = cache_root

            for subdirectory in cache_subdirectories:
                directory_map[
                    f"cache.{ratio}.{model}.{subdirectory}"
                ] = cache_root / subdirectory

            output_root = project_root / "model_outputs" / ratio / model
            directory_map[
                f"model_outputs.{ratio}.{model}"
            ] = output_root

            stage_map = {
                "debug": debug_subdirectories,
                "evaluation": evaluation_subdirectories,
                "explainability": explainability_subdirectories,
            }

            for stage, stage_subdirectories in stage_map.items():
                stage_root = output_root / stage
                directory_map[
                    f"model_outputs.{ratio}.{model}.{stage}"
                ] = stage_root

                for subdirectory in stage_subdirectories:
                    directory_map[
                        f"model_outputs.{ratio}.{model}."
                        f"{stage}.{subdirectory}"
                    ] = stage_root / subdirectory

    return directory_map


def create_directories(
    directory_map: Mapping[str, Path],
) -> dict:
    """Create all registered directories."""

    created = 0
    existing = 0

    for path in directory_map.values():
        if path.is_dir():
            existing += 1
        else:
            path.mkdir(parents=True, exist_ok=True)
            created += 1

    return {
        "created": created,
        "existing": existing,
        "total": len(directory_map),
    }
