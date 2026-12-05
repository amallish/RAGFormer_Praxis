from __future__ import annotations

import json
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional


def utc_now_iso() -> str:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def create_experiment_id(
    ratio: str,
    representation: str,
    model: str,
) -> str:
    """Create a readable experiment identifier."""

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    return (
        f"{ratio}_{representation}_{model}_{timestamp}"
    )


def create_run_id(
    model_version: str = "v1.0.0",
) -> str:
    """Create a unique run identifier."""

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    suffix = uuid.uuid4().hex[:8]

    return f"{model_version}_{timestamp}_{suffix}"


def build_experiment_manifest(
    *,
    project_name: str,
    registry_version: str,
    schema_version: str,
    spec_fingerprint: str,
    ratio: str,
    representation: str,
    model: str,
    experiment_purpose: str,
    source_test_path: Path,
    prepared_train_path: Path,
    prepared_validation_path: Path,
    output_root: Path,
    experiment_id: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict:
    """Create an experiment manifest."""

    manifest = {
        "experiment_id": (
            experiment_id
            or create_experiment_id(
                ratio,
                representation,
                model,
            )
        ),
        "project_name": project_name,
        "registry_version": registry_version,
        "schema_version": schema_version,
        "spec_fingerprint_sha256": spec_fingerprint,
        "created_at_utc": utc_now_iso(),
        "ratio": ratio,
        "representation": representation,
        "model": model,
        "experiment_purpose": experiment_purpose,
        "source_test_path": str(source_test_path),
        "prepared_train_path": str(prepared_train_path),
        "prepared_validation_path": str(
            prepared_validation_path
        ),
        "output_root": str(output_root),
    }

    if extra:
        manifest["extra"] = dict(extra)

    return manifest


def build_run_manifest(
    *,
    experiment_manifest: Mapping[str, Any],
    registry_version: str,
    schema_version: str,
    spec_fingerprint: str,
    seed: int,
    run_type: str,
    status: str,
    configuration: Mapping[str, Any],
    inputs: Mapping[str, Any],
    outputs: Mapping[str, Any],
    run_id: Optional[str] = None,
    model_version: str = "v1.0.0",
    completed_at_utc: Optional[str] = None,
    software: Optional[Mapping[str, Any]] = None,
    hardware: Optional[Mapping[str, Any]] = None,
) -> dict:
    """Create a run manifest."""

    return {
        "run_id": (
            run_id
            or create_run_id(model_version)
        ),
        "experiment_id": experiment_manifest[
            "experiment_id"
        ],
        "run_type": run_type,
        "status": status,
        "started_at_utc": utc_now_iso(),
        "completed_at_utc": completed_at_utc,
        "registry_version": registry_version,
        "schema_version": schema_version,
        "spec_fingerprint_sha256": spec_fingerprint,
        "ratio": experiment_manifest["ratio"],
        "representation": experiment_manifest[
            "representation"
        ],
        "model": experiment_manifest["model"],
        "model_version": model_version,
        "seed": seed,
        "configuration": dict(configuration),
        "inputs": dict(inputs),
        "outputs": dict(outputs),
        "software": dict(
            software
            or {
                "python": platform.python_version(),
                "platform": platform.platform(),
            }
        ),
        "hardware": dict(hardware or {}),
    }


def save_manifest(
    manifest: Mapping[str, Any],
    output_path: Path,
    overwrite: bool = False,
) -> Path:
    """Write a manifest as formatted JSON."""

    output_path = Path(output_path)

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Manifest already exists: {output_path}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(dict(manifest), indent=2),
        encoding="utf-8",
    )

    return output_path
