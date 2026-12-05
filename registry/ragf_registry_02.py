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


from .ragf_registry import (
    PROJECT_SPEC,
    PROJECT_ROOT,
    REGISTRY_VERSION,
    REGISTRY_SCHEMA_VERSION,
    RANDOM_SEED,
    LABEL_COLUMN,
    ROW_ID_COLUMN,
    DATA_DIR,
    DATASET_DIR,
    REPRESENTATION_DIR,
    PREPARED_MODEL_INPUT_DIR,
    MODEL_OUTPUT_DIR,
    REPORT_DIR,
    FIGURE_DIR,
    LOG_DIR,
)
from .versioning import check_compatibility
# =============================================================================
# Registry Snapshot Metadata
# =============================================================================

REGISTRY_SNAPSHOT = "02"

REGISTRY_FILENAME = "ragf_registry_02.py"

PIPELINE_STAGE = "01A Unsupervised Entity Embeddings"

ACTIVE_TRACK = "unsupervised_entity_embeddings"

STATUS = "ACTIVE_DEVELOPMENT_V02"

IS_FROZEN = False

PREVIOUS_REGISTRY = "ragf_registry_01.py"


# =============================================================================
# Registry Lineage
# =============================================================================

REGISTRY_LINEAGE = {
    "00": {
        "registry_file": "ragf_registry.py",
        "milestone": "Initial Praxis_RAGFormer infrastructure",
        "status": "superseded",
    },
    "01": {
        "registry_file": "ragf_registry_01.py",
        "milestone": (
            "Source Dataset registration, integrity validation, "
            "and Simple Feature Preparation"
        ),
        "status": "current_frozen",
    },
}
# =============================================================================
# Core Project Directories
# =============================================================================
PROJECT_ROOT = Path(
    "/content/drive/MyDrive/RAGFormer_Praxis"
)

REGISTRY_DIR = (
    PROJECT_ROOT
    / "registry"
)

DATA_DIR = (
    PROJECT_ROOT
    / "data"
)

DATASET_DIR = DATA_DIR / "datasets"

REPRESENTATION_DIR = (
    DATA_DIR
    / "representations"
)

PREPARED_MODEL_INPUT_DIR = (
    DATA_DIR
    / "prepared_model_inputs"
)

MODEL_OUTPUT_DIR = (
    PROJECT_ROOT
    / "model_outputs"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "figures"
)

LOG_DIR = (
    PROJECT_ROOT
    / "logs"
)


# =============================================================================
# 01A — Unsupervised Entity Embeddings
# =============================================================================

FINAL_01A_ROOT = (
    DATASET_DIR
    / "01A_unsupervised_entity_embeddings"
)

FINAL_01A_ENTITY_MAP_DIR = (
    FINAL_01A_ROOT
    / "entity_maps"
)

FINAL_01A_RELATION_CACHE_DIR = (
    FINAL_01A_ROOT
    / "relation_caches"
)

FINAL_01A_EMBEDDING_DIR = (
    FINAL_01A_ROOT
    / "embeddings"
)

FINAL_01A_MODEL_DIR = (
    FINAL_01A_ROOT
    / "models"
)

FINAL_01A_CHECKPOINT_DIR = (
    FINAL_01A_ROOT
    / "checkpoints"
)

FINAL_01A_VALIDATION_DIR = (
    FINAL_01A_ROOT
    / "validation"
)

FINAL_01A_MANIFEST_DIR = (
    FINAL_01A_ROOT
    / "manifests"
)

FINAL_01A_CHECKSUM_DIR = (
    FINAL_01A_ROOT
    / "checksums"
)

FINAL_01A_REPORT_DIR = (
    FINAL_01A_ROOT
    / "reports"
)

FINAL_01A_LOG_DIR = (
    FINAL_01A_ROOT
    / "logs"
)

FINAL_01A_TEMP_DIR = (
    FINAL_01A_ROOT
    / "_temporary"
)

FINAL_01A_WORK_DIR = (
    FINAL_01A_ROOT
    / "_work"
)


FINAL_01A_GLOBAL_ENTITY_MAP_PATH = (
    FINAL_01A_ENTITY_MAP_DIR
    / "global_entity_map.parquet"
)

FINAL_01A_ENTITY_STATISTICS_PATH = (
    FINAL_01A_ENTITY_MAP_DIR
    / "entity_statistics.parquet"
)

FINAL_01A_GLOBAL_ENTITY_EMBEDDINGS_PATH = (
    FINAL_01A_EMBEDDING_DIR
    / "global_entity_embeddings.parquet"
)

FINAL_01A_ENTITY_ENCODER_PATH = (
    FINAL_01A_MODEL_DIR
    / "unsupervised_entity_encoder.pt"
)

FINAL_01A_BEST_CHECKPOINT_PATH = (
    FINAL_01A_CHECKPOINT_DIR
    / "best_checkpoint.pt"
)

FINAL_01A_LAST_CHECKPOINT_PATH = (
    FINAL_01A_CHECKPOINT_DIR
    / "last_checkpoint.pt"
)

FINAL_01A_VALIDATION_REPORT_PATH = (
    FINAL_01A_VALIDATION_DIR
    / "validation_report.json"
)

FINAL_01A_EMBEDDING_VALIDATION_PATH = (
    FINAL_01A_VALIDATION_DIR
    / "embedding_validation.parquet"
)

FINAL_01A_COVERAGE_PATH = (
    FINAL_01A_VALIDATION_DIR
    / "entity_embedding_coverage.parquet"
)

FINAL_01A_RELATION_RECONSTRUCTION_AUDIT_PATH = (
    FINAL_01A_VALIDATION_DIR
    / "relation_reconstruction_audit.parquet"
)

FINAL_01A_MANIFEST_PATH = (
    FINAL_01A_MANIFEST_DIR
    / "01A_manifest.json"
)

FINAL_01A_CHECKSUM_INDEX_PATH = (
    FINAL_01A_CHECKSUM_DIR
    / "checksums.parquet"
)

FINAL_01A_TRAINING_SUMMARY_PATH = (
    FINAL_01A_REPORT_DIR
    / "training_summary.json"
)

FINAL_01A_TRAINING_LOG_PATH = (
    FINAL_01A_LOG_DIR
    / "training_log.csv"
)

FINAL_01A_RUNTIME_LOG_PATH = (
    FINAL_01A_LOG_DIR
    / "runtime_log.jsonl"
)

FINAL_01A_COMPLETE = (
    FINAL_01A_ROOT
    / "01A_COMPLETE.json"
)

FINAL_01A_ENTITY_TYPES = (
    "ip",
    "app",
    "device",
    "os",
    "channel",
)

FINAL_01A_ENTITY_MAP_PATHS = {
    entity_type: (
        FINAL_01A_ENTITY_MAP_DIR
        / f"{entity_type}_entity_map.parquet"
    )
    for entity_type in FINAL_01A_ENTITY_TYPES
}

FINAL_01A_ENTITY_EMBEDDING_PATHS = {
    entity_type: (
        FINAL_01A_EMBEDDING_DIR
        / f"{entity_type}_embeddings.parquet"
    )
    for entity_type in FINAL_01A_ENTITY_TYPES
}

FINAL_01A_DIRECTORY_MAP = {
    "root": FINAL_01A_ROOT,
    "entity_maps": FINAL_01A_ENTITY_MAP_DIR,
    "relation_caches": FINAL_01A_RELATION_CACHE_DIR,
    "embeddings": FINAL_01A_EMBEDDING_DIR,
    "models": FINAL_01A_MODEL_DIR,
    "checkpoints": FINAL_01A_CHECKPOINT_DIR,
    "validation": FINAL_01A_VALIDATION_DIR,
    "manifests": FINAL_01A_MANIFEST_DIR,
    "checksums": FINAL_01A_CHECKSUM_DIR,
    "reports": FINAL_01A_REPORT_DIR,
    "logs": FINAL_01A_LOG_DIR,
    "temporary": FINAL_01A_TEMP_DIR,
    "work": FINAL_01A_WORK_DIR,
}

# =============================================================================
# Experimental Tracks
# =============================================================================

TRACK_SIMPLE_FEATURES = "simple_features"

TRACK_UNSUPERVISED_ENTITY_EMBEDDINGS = (
    "unsupervised_entity_embeddings"
)

TRACK_ENGINEERED_FEATURES = "engineered_features"

TRACK_CONTRASTIVE_LEARNING = "contrastive_learning"

TRACK_EXPLAINABILITY = "explainability"


SUPPORTED_TRACKS = (
    TRACK_SIMPLE_FEATURES,
    TRACK_UNSUPERVISED_ENTITY_EMBEDDINGS,
    TRACK_ENGINEERED_FEATURES,
    TRACK_CONTRASTIVE_LEARNING,
    TRACK_EXPLAINABILITY,
)


TRACK_DESCRIPTIONS = {
    TRACK_SIMPLE_FEATURES: (
        "Direct source-derived entity and temporal features without "
        "behavioral feature engineering."
    ),
    TRACK_UNSUPERVISED_ENTITY_EMBEDDINGS: (
        "Entity representations learned without using fraud labels."
    ),
    TRACK_ENGINEERED_FEATURES: (
        "Explicitly constructed statistical, frequency, rate, and "
        "contextual features."
    ),
    TRACK_CONTRASTIVE_LEARNING: (
        "Representation-learning experiments that add a contrastive "
        "objective to the supervised modeling framework."
    ),
    TRACK_EXPLAINABILITY: (
        "Post-training model interpretation, explanation generation, "
        "visualization, and analysis."
    ),
}


if ACTIVE_TRACK not in SUPPORTED_TRACKS:
    raise ValueError(
        f"Unsupported ACTIVE_TRACK: {ACTIVE_TRACK}. "
        f"Expected one of: {SUPPORTED_TRACKS}"
    )


# =============================================================================
# Track Categories
# =============================================================================

REPRESENTATION_TRACKS = (
    TRACK_SIMPLE_FEATURES,
    TRACK_UNSUPERVISED_ENTITY_EMBEDDINGS,
    TRACK_ENGINEERED_FEATURES,
)

LEARNING_OBJECTIVE_TRACKS = (
    TRACK_CONTRASTIVE_LEARNING,
)

ANALYSIS_TRACKS = (
    TRACK_EXPLAINABILITY,
)
# =============================================================================
# Model Families
# =============================================================================

MODEL_FAMILY_ML = "ML"

MODEL_FAMILY_MLP = "MLP"

MODEL_FAMILY_HGAT = "HGAT"

MODEL_FAMILY_RAGFORMER = "RAGFormer"

MODEL_FAMILY_RAGFORMER_CONTRASTIVE = (
    "RAGFormer_Contrastive"
)


SUPPORTED_MODEL_FAMILIES = (
    MODEL_FAMILY_ML,
    MODEL_FAMILY_MLP,
    MODEL_FAMILY_HGAT,
    MODEL_FAMILY_RAGFORMER,
    MODEL_FAMILY_RAGFORMER_CONTRASTIVE,
)

# =============================================================================
# Dataset Split Contract
# =============================================================================

TRAIN_SPLIT = "train"

VALIDATION_SPLIT = "validation"

TEST_SPLIT = "test"


SUPPORTED_SPLITS = (
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
    TEST_SPLIT,
)


# =============================================================================
# Training Profiles
# =============================================================================

TRAINING_PROFILE_3TO1 = "3to1"

TRAINING_PROFILE_10TO1 = "10to1"

TRAINING_PROFILE_30TO1 = "30to1"


SUPPORTED_TRAINING_PROFILES = (
    TRAINING_PROFILE_3TO1,
    TRAINING_PROFILE_10TO1,
    TRAINING_PROFILE_30TO1,
)


DEFAULT_TRAINING_PROFILE = TRAINING_PROFILE_3TO1

# =============================================================================
# Dataset Profiles
# =============================================================================

DATASET_PROFILE_3TO1 = "3to1"

DATASET_PROFILE_10TO1 = "10to1"

DATASET_PROFILE_30TO1 = "30to1"

DATASET_PROFILE_FINAL_EVALUATION = "final_evaluation"


SUPPORTED_DATASET_PROFILES = (
    DATASET_PROFILE_3TO1,
    DATASET_PROFILE_10TO1,
    DATASET_PROFILE_30TO1,
    DATASET_PROFILE_FINAL_EVALUATION,
)

# =============================================================================
# Shared Column Contract
# =============================================================================

SOURCE_CLICK_ID_COLUMN = "source_click_id"

ROW_ID_COLUMN = SOURCE_CLICK_ID_COLUMN

TARGET_COLUMN = "is_attributed"

LABEL_COLUMN = TARGET_COLUMN

TIMESTAMP_COLUMN = "click_time"

SOURCE_SPLIT_COLUMN = "source_split"

SOURCE_ROW_ORDINAL_COLUMN = "source_row_ordinal"

HOUR_BUCKET_COLUMN = "hour_bucket"


# =============================================================================
# Entity Column Contract
# =============================================================================

IP_COLUMN = "ip"

APP_COLUMN = "app"

DEVICE_COLUMN = "device"

OS_COLUMN = "os"

CHANNEL_COLUMN = "channel"


ENTITY_COLUMNS = (
    IP_COLUMN,
    APP_COLUMN,
    DEVICE_COLUMN,
    OS_COLUMN,
    CHANNEL_COLUMN,
)


ENTITY_TYPES = (
    "ip",
    "app",
    "device",
    "os",
    "channel",
)

# =============================================================================
# Simple Feature Contract
# =============================================================================

HOUR_COLUMN = "hour"

MINUTE_COLUMN = "minute"

HOUR_SIN_COLUMN = "hour_sin"

HOUR_COS_COLUMN = "hour_cos"


SIMPLE_TEMPORAL_FEATURE_COLUMNS = (
    HOUR_COLUMN,
    MINUTE_COLUMN,
    HOUR_SIN_COLUMN,
    HOUR_COS_COLUMN,
)


SIMPLE_MODEL_FEATURE_COLUMNS = (
    *ENTITY_COLUMNS,
    *SIMPLE_TEMPORAL_FEATURE_COLUMNS,
)


SIMPLE_FEATURE_OUTPUT_COLUMNS = (
    SOURCE_CLICK_ID_COLUMN,
    *ENTITY_COLUMNS,
    TIMESTAMP_COLUMN,
    *SIMPLE_TEMPORAL_FEATURE_COLUMNS,
    TARGET_COLUMN,
)

# =============================================================================
# Excluded Feature Contract
# =============================================================================

DAY_COLUMN = "day"

DAY_OF_WEEK_COLUMN = "day_of_week"


EXCLUDED_MODEL_FEATURE_COLUMNS = (
    DAY_COLUMN,
    DAY_OF_WEEK_COLUMN,
)


if any(
    column in SIMPLE_MODEL_FEATURE_COLUMNS
    for column in EXCLUDED_MODEL_FEATURE_COLUMNS
):
    raise ValueError(
        "An excluded feature was found in "
        "SIMPLE_MODEL_FEATURE_COLUMNS."
    )
    
    
# =============================================================================
# 00B — Source Dataset Registration and Integrity Validation
# =============================================================================

DATASET_DIR = DATA_DIR / "datasets"

SOURCE_DATASET_SPLIT_DIR = (
    DATASET_DIR
    / "Source_Dataset_Splits"
)


SOURCE_TRAIN_PATH = (
    SOURCE_DATASET_SPLIT_DIR
    / "train_full.parquet"
)

SOURCE_VALIDATION_PATH = (
    SOURCE_DATASET_SPLIT_DIR
    / "validation_full.parquet"
)

SOURCE_TEST_PATH = (
    SOURCE_DATASET_SPLIT_DIR
    / "test_full.parquet"
)


SOURCE_DATASET_SPLIT_PATHS = {
    TRAIN_SPLIT: SOURCE_TRAIN_PATH,
    VALIDATION_SPLIT: SOURCE_VALIDATION_PATH,
    TEST_SPLIT: SOURCE_TEST_PATH,
}

# =============================================================================
# 00C — Simple Feature Dataset
# =============================================================================

FINAL_00C_ROOT = (
    DATASET_DIR
    / "00C_simple_features"
)

FINAL_00C_DATASET_DIR = (
    FINAL_00C_ROOT
    / "datasets"
)

FINAL_00C_VALIDATION_DIR = (
    FINAL_00C_ROOT
    / "validation"
)

FINAL_00C_MANIFEST_DIR = (
    FINAL_00C_ROOT
    / "manifests"
)

FINAL_00C_CHECKSUM_DIR = (
    FINAL_00C_ROOT
    / "checksums"
)

FINAL_00C_LOG_DIR = (
    FINAL_00C_ROOT
    / "logs"
)

FINAL_00C_TEMP_DIR = (
    FINAL_00C_ROOT
    / "_temporary"
)


FINAL_00C_TRAIN_PATH = (
    FINAL_00C_DATASET_DIR
    / "train_simple_features.parquet"
)

FINAL_00C_VALIDATION_PATH = (
    FINAL_00C_DATASET_DIR
    / "validation_simple_features.parquet"
)

FINAL_00C_TEST_PATH = (
    FINAL_00C_DATASET_DIR
    / "test_simple_features.parquet"
)


FINAL_00C_SPLIT_PATHS = {
    TRAIN_SPLIT: FINAL_00C_TRAIN_PATH,
    VALIDATION_SPLIT: FINAL_00C_VALIDATION_PATH,
    TEST_SPLIT: FINAL_00C_TEST_PATH,
}


FINAL_00C_VALIDATION_REPORT_PATH = (
    FINAL_00C_VALIDATION_DIR
    / "validation_report.json"
)

FINAL_00C_MANIFEST_PATH = (
    FINAL_00C_MANIFEST_DIR
    / "00C_manifest.json"
)

FINAL_00C_CHECKSUM_INDEX_PATH = (
    FINAL_00C_CHECKSUM_DIR
    / "checksums.parquet"
)

FINAL_00C_RUNTIME_LOG_PATH = (
    FINAL_00C_LOG_DIR
    / "runtime_log.jsonl"
)

FINAL_00C_COMPLETE = (
    FINAL_00C_ROOT
    / "00C_COMPLETE.json"
)


# =============================================================================
# Backward-Compatible 00C Aliases
# =============================================================================

SIMPLE_FEATURE_ROOT = FINAL_00C_ROOT

SIMPLE_FEATURE_DATASET_DIR = FINAL_00C_DATASET_DIR

SIMPLE_FEATURE_VALIDATION_DIR = FINAL_00C_VALIDATION_DIR

SIMPLE_FEATURE_MANIFEST_DIR = FINAL_00C_MANIFEST_DIR

SIMPLE_FEATURE_CHECKSUM_DIR = FINAL_00C_CHECKSUM_DIR

SIMPLE_FEATURE_LOG_DIR = FINAL_00C_LOG_DIR

SIMPLE_FEATURE_TEMP_DIR = FINAL_00C_TEMP_DIR

SIMPLE_FEATURE_COMPLETE_MARKER = FINAL_00C_COMPLETE

SIMPLE_FEATURE_TRAIN_PATH = FINAL_00C_TRAIN_PATH
SIMPLE_FEATURE_VALIDATION_PATH = FINAL_00C_VALIDATION_PATH
SIMPLE_FEATURE_TEST_PATH = FINAL_00C_TEST_PATH
# =============================================================================
# Registry Contract Validation
# =============================================================================

def validate_registry_contract() -> None:
    """Validate the internal consistency of this registry snapshot."""

    errors = []

    if REGISTRY_VERSION != "01":
        errors.append(
            f"Unexpected registry version: {REGISTRY_VERSION}"
        )

    if ACTIVE_TRACK not in SUPPORTED_TRACKS:
        errors.append(
            f"Unsupported active track: {ACTIVE_TRACK}"
        )

    if ROW_ID_COLUMN != "source_click_id":
        errors.append(
            "ROW_ID_COLUMN must be 'source_click_id'."
        )

    if TARGET_COLUMN != "is_attributed":
        errors.append(
            "TARGET_COLUMN must be 'is_attributed'."
        )

    if set(SOURCE_DATASET_SPLIT_PATHS) != set(SUPPORTED_SPLITS):
        errors.append(
            "SOURCE_DATASET_SPLIT_PATHS does not contain "
            "the complete split contract."
        )

    if set(FINAL_00C_SPLIT_PATHS) != set(SUPPORTED_SPLITS):
        errors.append(
            "FINAL_00C_SPLIT_PATHS does not contain "
            "the complete split contract."
        )

    forbidden_present = sorted(
        set(EXCLUDED_MODEL_FEATURE_COLUMNS)
        & set(SIMPLE_MODEL_FEATURE_COLUMNS)
    )

    if forbidden_present:
        errors.append(
            "Excluded model features are present in the "
            f"simple-feature contract: {forbidden_present}"
        )

    if SIMPLE_FEATURE_OUTPUT_COLUMNS[0] != SOURCE_CLICK_ID_COLUMN:
        errors.append(
            "source_click_id must be the first 00C output column."
        )

    if SIMPLE_FEATURE_OUTPUT_COLUMNS[-1] != TARGET_COLUMN:
        errors.append(
            "The target column must be the final 00C output column."
        )

    if errors:
        raise RuntimeError(
            "Registry contract validation failed:\n- "
            + "\n- ".join(errors)
        )


validate_registry_contract()


# =============================================================================
# Registry Directory Map — 00C Additions
# =============================================================================

FINAL_00C_DIRECTORY_MAP = {
    "00C_root": FINAL_00C_ROOT,
    "00C_datasets": FINAL_00C_DATASET_DIR,
    "00C_validation": FINAL_00C_VALIDATION_DIR,
    "00C_manifests": FINAL_00C_MANIFEST_DIR,
    "00C_checksums": FINAL_00C_CHECKSUM_DIR,
    "00C_logs": FINAL_00C_LOG_DIR,
    "00C_temporary": FINAL_00C_TEMP_DIR,
}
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
        extra=extra,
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
REGISTRY_VERSION = PROJECT_SPEC[
    "project"
]["registry_version"]
# Example: "4.2.0"

REGISTRY_SCHEMA_VERSION = PROJECT_SPEC[
    "project"
]["schema_version"]
# Example: "1.0.0"

REGISTRY_SNAPSHOT = "01"
REGISTRY_FILENAME = "ragf_registry_01.py"

PIPELINE_STAGE = "00C Simple Feature Preparation Complete"
ACTIVE_TRACK = "simple_features"

STATUS = "FROZEN_FOUNDATION_CONTRACT_V01"
IS_FROZEN = True

PREVIOUS_REGISTRY = "ragf_registry.py"