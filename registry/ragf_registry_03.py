from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional

from .builders import (
    build_directory_map,
    create_directories,
)
from .helpers import (
    resolve_directory,
    validate_choice,
)
from .manifests import (
    build_experiment_manifest,
    build_run_manifest,
    save_manifest,
)
from .validation import (
    validate_directory_structure,
    validate_manifest as validate_manifest_fields,
    validate_source_files as validate_source_file_paths,
)
from .versioning import check_compatibility


# =============================================================================
# Load specification
# =============================================================================

REGISTRY_DIR = Path(__file__).resolve().parent
PROJECT_SPEC_PATH = REGISTRY_DIR / "project_spec.json"

with PROJECT_SPEC_PATH.open(
    "r",
    encoding="utf-8",
) as handle:
    PROJECT_SPEC = json.load(handle)


# =============================================================================
# Project constants
# =============================================================================

PROJECT_NAME = PROJECT_SPEC["project"]["name"]
PROJECT_ROOT = Path(
    PROJECT_SPEC["project"]["project_root"]
)
REGISTRY_VERSION = PROJECT_SPEC[
    "project"
]["registry_version"]
REGISTRY_SCHEMA_VERSION = PROJECT_SPEC[
    "project"
]["schema_version"]
RANDOM_SEED = int(
    PROJECT_SPEC["project"]["random_seed"]
)
LABEL_COLUMN = PROJECT_SPEC[
    "project"
]["label_column"]
ROW_ID_COLUMN = PROJECT_SPEC[
    "project"
]["row_id_column"]

_normalized_spec = json.dumps(
    PROJECT_SPEC,
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=False,
)

PROJECT_SPEC_FINGERPRINT = hashlib.sha256(
    _normalized_spec.encode("utf-8")
).hexdigest()


# =============================================================================
# Experimental dimensions
# =============================================================================

RATIOS = tuple(
    PROJECT_SPEC[
        "experimental_dimensions"
    ]["ratios"]
)
REPRESENTATIONS = tuple(
    PROJECT_SPEC[
        "experimental_dimensions"
    ]["representations"]
)
MODELS = tuple(
    PROJECT_SPEC[
        "experimental_dimensions"
    ]["models"]
)
OUTPUT_STAGES = tuple(
    PROJECT_SPEC[
        "experimental_dimensions"
    ]["stages"]
)
ENTITY_TYPES = tuple(
    PROJECT_SPEC[
        "experimental_dimensions"
    ]["entity_types"]
)


# =============================================================================
# Source Dataset paths
# =============================================================================

SOURCE_TRAIN_PATH = (
    PROJECT_ROOT
    / PROJECT_SPEC["source_files"]["train"]
)
SOURCE_VALIDATION_PATH = (
    PROJECT_ROOT
    / PROJECT_SPEC["source_files"]["validation"]
)
SOURCE_TEST_PATH = (
    PROJECT_ROOT
    / PROJECT_SPEC["source_files"]["test"]
)

TRAIN_PATH = SOURCE_TRAIN_PATH
VAL_PATH = SOURCE_VALIDATION_PATH
VALIDATION_PATH = SOURCE_VALIDATION_PATH
TEST_PATH = SOURCE_TEST_PATH

# =============================================================================
# Certified entity-aware membership paths
# =============================================================================

ENTITY_AWARE_SAMPLING_ROOT = (
    PROJECT_ROOT
    / "data"
    / "datasets"
    / "00B_entity_aware_sampling"
)

MEMBERSHIP_ROOT = (
    ENTITY_AWARE_SAMPLING_ROOT
    / "memberships"
)

MEMBERSHIP_CHECKSUM_ROOT = (
    ENTITY_AWARE_SAMPLING_ROOT
    / "checksums"
)

MEMBERSHIP_MANIFEST_ROOT = (
    ENTITY_AWARE_SAMPLING_ROOT
    / "manifests"
)

MEMBERSHIP_VALIDATION_ROOT = (
    ENTITY_AWARE_SAMPLING_ROOT
    / "validation_reports"
)

# Membership folders already present in the frozen Foundation Stage.
TRAIN_MEMBERSHIP_DIRS = {
    ratio: MEMBERSHIP_ROOT / ratio
    for ratio in RATIOS
}

DEBUG_VALIDATION_MEMBERSHIP_DIR = (
    MEMBERSHIP_ROOT
    / "debug_validation"
)
# =============================================================================
# Directory map
# =============================================================================

_contract = PROJECT_SPEC["directory_contract"]

DIRECTORY_MAP = build_directory_map(
    project_root=PROJECT_ROOT,
    static_paths=_contract["static"],
    ratios=RATIOS,
    models=MODELS,
    prepared_subdirectories=(
        _contract[
            "prepared_ratio_subdirectories"
        ]
    ),
    cache_subdirectories=(
        _contract[
            "cache_model_subdirectories"
        ]
    ),
    debug_subdirectories=(
        _contract["debug_subdirectories"]
    ),
    evaluation_subdirectories=(
        _contract[
            "evaluation_subdirectories"
        ]
    ),
    explainability_subdirectories=(
        _contract[
            "explainability_subdirectories"
        ]
    ),
)


# =============================================================================
# Evaluation contracts
# =============================================================================

SELECTION_METRIC_FIELDS = tuple(
    PROJECT_SPEC[
        "evaluation_contract"
    ]["selection_metrics"]
)
FINAL_METRIC_FIELDS = tuple(
    PROJECT_SPEC[
        "evaluation_contract"
    ]["final_metrics"]
)
PREDICTION_FIELDS = tuple(
    PROJECT_SPEC[
        "evaluation_contract"
    ]["prediction_fields"]
)


# =============================================================================
# Public directory helpers
# =============================================================================

def ensure_structure() -> dict:
    """Create the full registered directory structure."""

    return create_directories(DIRECTORY_MAP)


def get_directory(
    logical_key: str,
    create: bool = False,
) -> Path:
    """Resolve a registered directory."""

    return resolve_directory(
        DIRECTORY_MAP,
        logical_key,
        create=create,
    )


def get_prepared_ratio_dir(
    ratio: str,
    create: bool = False,
) -> Path:
    """Return the prepared-input root for a ratio."""

    validate_choice(
        ratio,
        RATIOS,
        "ratio",
    )

    return get_directory(
        f"data.prepared_model_inputs.{ratio}",
        create=create,
    )


def get_prepared_representation_dir(
    ratio: str,
    representation: str,
    create: bool = False,
) -> Path:
    """Return a prepared representation directory."""

    validate_choice(
        ratio,
        RATIOS,
        "ratio",
    )
    validate_choice(
        representation,
        REPRESENTATIONS,
        "representation",
    )

    return get_directory(
        (
            f"data.prepared_model_inputs."
            f"{ratio}.{representation}"
        ),
        create=create,
    )


def get_prepared_graph_dir(
    ratio: str,
    create: bool = False,
) -> Path:
    """Return the prepared graph directory."""

    return get_prepared_representation_dir(
        ratio,
        "graph",
        create=create,
    )


def get_sampled_train_path(
    ratio: str,
) -> Path:
    """Return the sampled training file path."""

    return (
        get_prepared_ratio_dir(ratio)
        / PROJECT_SPEC[
            "prepared_file_names"
        ]["train"]
    )


def get_sampled_validation_path(
    ratio: str,
) -> Path:
    """Return the sampled validation file path."""

    return (
        get_prepared_ratio_dir(ratio)
        / PROJECT_SPEC[
            "prepared_file_names"
        ]["validation"]
    )

def get_train_membership_dir(
    ratio: str,
    create: bool = False,
) -> Path:
    """Return the certified training-membership directory."""

    validate_choice(
        ratio,
        RATIOS,
        "ratio",
    )

    path = TRAIN_MEMBERSHIP_DIRS[
        ratio
    ]

    if create:
        path.mkdir(
            parents=True,
            exist_ok=True,
        )

    return path


def get_train_membership_path(
    ratio: str,
) -> Path:
    """Return the certified training-membership file."""

    return (
        get_train_membership_dir(
            ratio,
            create=False,
        )
        / TRAIN_MEMBERSHIP_FILENAME
    )


def get_debug_validation_membership_dir(
    create: bool = False,
) -> Path:
    """Return the certified debug-validation membership directory."""

    path = DEBUG_VALIDATION_MEMBERSHIP_DIR

    if create:
        path.mkdir(
            parents=True,
            exist_ok=True,
        )

    return path
def get_model_cache_dir(
    ratio: str,
    model: str,
    subdirectory: Optional[str] = None,
    create: bool = True,
) -> Path:
    """Return a model cache directory."""

    validate_choice(ratio, RATIOS, "ratio")
    validate_choice(model, MODELS, "model")

    key = f"cache.{ratio}.{model}"

    if subdirectory:
        key = f"{key}.{subdirectory}"

    return get_directory(key, create=create)


def get_model_output_root(
    ratio: str,
    model: str,
    create: bool = True,
) -> Path:
    """Return the model output root."""

    validate_choice(ratio, RATIOS, "ratio")
    validate_choice(model, MODELS, "model")

    return get_directory(
        f"model_outputs.{ratio}.{model}",
        create=create,
    )


def get_model_stage_dir(
    ratio: str,
    model: str,
    stage: str,
    subdirectory: Optional[str] = None,
    create: bool = True,
) -> Path:
    """Return a model-stage output directory."""

    validate_choice(ratio, RATIOS, "ratio")
    validate_choice(model, MODELS, "model")
    validate_choice(
        stage,
        OUTPUT_STAGES,
        "stage",
    )

    key = (
        f"model_outputs.{ratio}."
        f"{model}.{stage}"
    )

    if subdirectory:
        key = f"{key}.{subdirectory}"

    return get_directory(key, create=create)


def get_debug_dir(
    ratio: str,
    model: str,
    subdirectory: Optional[str] = None,
    create: bool = True,
) -> Path:
    return get_model_stage_dir(
        ratio,
        model,
        "debug",
        subdirectory,
        create,
    )


def get_evaluation_dir(
    ratio: str,
    model: str,
    subdirectory: Optional[str] = None,
    create: bool = True,
) -> Path:
    return get_model_stage_dir(
        ratio,
        model,
        "evaluation",
        subdirectory,
        create,
    )


def get_explainability_dir(
    ratio: str,
    model: str,
    subdirectory: Optional[str] = None,
    create: bool = True,
) -> Path:
    return get_model_stage_dir(
        ratio,
        model,
        "explainability",
        subdirectory,
        create,
    )


def get_checkpoint_dir(
    ratio: str,
    model: str,
) -> Path:
    return get_debug_dir(
        ratio,
        model,
        "checkpoints",
    )


# =============================================================================
# Validation
# =============================================================================

def validate_structure() -> dict:
    """Validate the full directory structure."""

    return validate_directory_structure(
        DIRECTORY_MAP,
        {
            "project_name": PROJECT_NAME,
            "project_root": str(PROJECT_ROOT),
            "registry_version": REGISTRY_VERSION,
            "registry_schema_version": (
                REGISTRY_SCHEMA_VERSION
            ),
            "spec_fingerprint_sha256": (
                PROJECT_SPEC_FINGERPRINT
            ),
            "source_test_path": str(
                SOURCE_TEST_PATH
            ),
            "sampled_test_paths_defined": False,
        },
    )


def validate_source_files() -> dict:
    """Validate Source Dataset file availability."""

    return validate_source_file_paths(
        {
            "train": SOURCE_TRAIN_PATH,
            "validation": (
                SOURCE_VALIDATION_PATH
            ),
            "test": SOURCE_TEST_PATH,
        }
    )

def validate_membership_files() -> dict:
    """Validate availability of certified membership files."""

    paths = {
        ratio: get_train_membership_path(
            ratio
        )
        for ratio in RATIOS
    }

    results = {
        ratio: {
            "path": str(path),
            "exists": path.exists(),
            "is_file": path.is_file(),
        }
        for ratio, path in paths.items()
    }

    missing = [
        ratio
        for ratio, result
        in results.items()
        if not result[
            "exists"
        ]
    ]

    return {
        "membership_root": str(
            MEMBERSHIP_ROOT
        ),
        "ratios": results,
        "all_membership_files_present": (
            len(
                missing
            )
            == 0
        ),
        "missing_ratios": missing,
    }
# =============================================================================
# Manifest helpers
# =============================================================================

def create_experiment_manifest(
    *,
    ratio: str,
    representation: str,
    model: str,
    experiment_purpose: str,
    experiment_id: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict:
    """Create an experiment manifest."""

    validate_choice(ratio, RATIOS, "ratio")
    validate_choice(
        representation,
        REPRESENTATIONS,
        "representation",
    )
    validate_choice(model, MODELS, "model")
    membership_metadata = {
        "train_membership_path": str(
            get_train_membership_path(
                ratio
            )
        ),
        "membership_root": str(
            MEMBERSHIP_ROOT
        ),
        "membership_authority": (
            "certified_foundation_population"
        ),
        "sampled_dataset_role": (
            "materialized_cache_derived_from_membership"
        ),
    }

    merged_extra = {
        **membership_metadata,
        **dict(
            extra or {}
        ),
    }
    return build_experiment_manifest(
        project_name=PROJECT_NAME,
        registry_version=REGISTRY_VERSION,
        schema_version=REGISTRY_SCHEMA_VERSION,
        spec_fingerprint=(
            PROJECT_SPEC_FINGERPRINT
        ),
        ratio=ratio,
        representation=representation,
        model=model,
        experiment_purpose=(
            experiment_purpose
        ),
        source_test_path=SOURCE_TEST_PATH,
        prepared_train_path=(
            get_sampled_train_path(ratio)
        ),
        prepared_validation_path=(
            get_sampled_validation_path(
                ratio
            )
        ),
        output_root=get_model_output_root(
            ratio,
            model,
        ),
        experiment_id=experiment_id,
        extra=merged_extra,
    )


def create_run_manifest(
    *,
    experiment_manifest: Mapping[str, Any],
    run_type: str,
    status: str,
    configuration: Mapping[str, Any],
    inputs: Mapping[str, Any],
    outputs: Mapping[str, Any],
    run_id: Optional[str] = None,
    model_version: str = "v1.0.0",
    completed_at_utc: Optional[str] = None,
    software: Optional[
        Mapping[str, Any]
    ] = None,
    hardware: Optional[
        Mapping[str, Any]
    ] = None,
) -> dict:
    """Create a run manifest."""

    return build_run_manifest(
        experiment_manifest=(
            experiment_manifest
        ),
        registry_version=REGISTRY_VERSION,
        schema_version=REGISTRY_SCHEMA_VERSION,
        spec_fingerprint=(
            PROJECT_SPEC_FINGERPRINT
        ),
        seed=RANDOM_SEED,
        run_type=run_type,
        status=status,
        configuration=configuration,
        inputs=inputs,
        outputs=outputs,
        run_id=run_id,
        model_version=model_version,
        completed_at_utc=completed_at_utc,
        software=software,
        hardware=hardware,
    )


def validate_manifest(
    manifest: Mapping[str, Any],
    manifest_type: str,
) -> dict:
    """Validate an experiment or run manifest."""

    if manifest_type == "experiment":
        required_fields = PROJECT_SPEC[
            "manifest_contract"
        ]["experiment_required_fields"]

    elif manifest_type == "run":
        required_fields = PROJECT_SPEC[
            "manifest_contract"
        ]["run_required_fields"]

    else:
        raise ValueError(
            "manifest_type must be "
            "'experiment' or 'run'."
        )

    return validate_manifest_fields(
        manifest,
        required_fields,
    )


def check_registry_compatibility(
    artifact_registry_version: str,
) -> dict:
    """Check registry compatibility."""

    return check_compatibility(
        REGISTRY_VERSION,
        artifact_registry_version,
    )
