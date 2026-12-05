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

PROJECT_SPEC_TEXT = json.dumps(
    PROJECT_SPEC,
    sort_keys=True,
    separators=(",", ":"),
)

PROJECT_SPEC_FINGERPRINT = hashlib.sha256(
    PROJECT_SPEC_TEXT.encode("utf-8")
).hexdigest()

# =============================================================================
# Registry metadata
# =============================================================================

def get_registry_metadata() -> dict[str, str]:
    """
    Return the active registry identity and frozen-contract status.
    """

    return {
        "name": REGISTRY_NAME,
        "version": REGISTRY_VERSION,
        "status": REGISTRY_STATUS,
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "spec_fingerprint": PROJECT_SPEC_FINGERPRINT,
    }
# =============================================================================
# Project and registry identity
# =============================================================================

PROJECT_NAME = PROJECT_SPEC[
    "project"
]["name"]

PROJECT_ROOT = Path(
    PROJECT_SPEC[
        "project"
    ]["project_root"]
)
REGISTRY_NAME = PROJECT_SPEC[
    "project"
]["registry_name"]

REGISTRY_STATUS = PROJECT_SPEC[
    "project"
]["registry_status"]



REGISTRY_VERSION = PROJECT_SPEC[
    "project"
]["registry_version"]



REGISTRY_SCHEMA_VERSION = PROJECT_SPEC[
    "project"
]["schema_version"]

RANDOM_SEED = int(
    PROJECT_SPEC[
        "project"
    ]["random_seed"]
)

LABEL_COLUMN = PROJECT_SPEC[
    "project"
]["label_column"]

ROW_ID_COLUMN = PROJECT_SPEC[
    "project"
]["row_id_column"]

DATA_DIR = PROJECT_ROOT / "data"

# =============================================================================
# Representation Layer Contracts
# =============================================================================

REPRESENTATION_ROOT = DATA_DIR / "representations"

SUPPORTED_REPRESENTATIONS = (
    "01A_simple_features",
    "01B_unsupervised_entity_embeddings",
    "01C_engineered_features",
    "01D_Best_15MLP_features",
    "01E_hybrid_representations",
)


MODEL_REPRESENTATIONS = (
    "simple_features",
    "unsupervised_entity_embeddings",
    "engineered_features",
    "Best_15MLP_features",
    "engineered_best_15ML_features_with_unsupervised_embeddings",
    "engineered_best_15MLP_features_with_unsupervised_embeddings",
)

REPRESENTATION_DIRECTORY_NAMES = (
    "training",
    "evaluation",
    "embedding_tables",
    "source_training_entity_encoders",
    "relation_edges",
    "checkpoints",
    "logs",
    "temporary",
    "figures",
    "manifests",
    "checksums",
    "certification",
    "validation_reports",
)

REPRESENTATION_DIRECTORY_MAP = {
    "01A_simple_features": {
        "root": REPRESENTATION_ROOT / "01A_simple_features",
        "training": (
            REPRESENTATION_ROOT
            / "01A_simple_features"
            / "training"
        ),
        "evaluation": (
            REPRESENTATION_ROOT
            / "01A_simple_features"
            / "evaluation"
        ),
        "source_training_entity_encoders": (
            REPRESENTATION_ROOT
            / "01A_simple_features"
            / "source_training_entity_encoders"
        ),
        "manifests": (
            REPRESENTATION_ROOT
            / "01A_simple_features"
            / "manifests"
        ),
        "checksums": (
            REPRESENTATION_ROOT
            / "01A_simple_features"
            / "checksums"
        ),
        "certification": (
            REPRESENTATION_ROOT
            / "01A_simple_features"
            / "certification"
        ),
        "validation_reports": (
            REPRESENTATION_ROOT
            / "01A_simple_features"
            / "validation_reports"
        ),
    },

    "01B_unsupervised_entity_embeddings": {
        "root": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
        ),
        "training": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
            / "training"
        ),
        "evaluation": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
            / "evaluation"
        ),
        "embedding_tables": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
            / "embedding_tables"
        ),
        "source_training_entity_encoders": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
            / "source_training_entity_encoders"
        ),
        "relation_edges": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
            / "relation_edges"
        ),
        "checkpoints": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
            / "training"
            / "checkpoints"
        ),
        "logs": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
            / "training"
            / "logs"
        ),
        "temporary": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
            / "training"
            / "temporary"
        ),
        "figures": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
            / "evaluation"
            / "figures"
        ),
        "manifests": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
            / "manifests"
        ),
        "checksums": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
            / "checksums"
        ),
        "certification": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
            / "certification"
        ),
        "validation_reports": (
            REPRESENTATION_ROOT
            / "01B_unsupervised_entity_embeddings"
            / "validation_reports"
        ),
    },

    "01C_engineered_features": {
        "root": (
            REPRESENTATION_ROOT
            / "01C_engineered_features"
        ),
        "training": (
            REPRESENTATION_ROOT
            / "01C_engineered_features"
            / "training"
        ),
        "evaluation": (
            REPRESENTATION_ROOT
            / "01C_engineered_features"
            / "evaluation"
        ),
        "source_training_entity_encoders": (
            REPRESENTATION_ROOT
            / "01C_engineered_features"
            / "source_training_entity_encoders"
        ),
        "manifests": (
            REPRESENTATION_ROOT
            / "01C_engineered_features"
            / "manifests"
        ),
        "checksums": (
            REPRESENTATION_ROOT
            / "01C_engineered_features"
            / "checksums"
        ),
        "certification": (
            REPRESENTATION_ROOT
            / "01C_engineered_features"
            / "certification"
        ),
        "validation_reports": (
            REPRESENTATION_ROOT
            / "01C_engineered_features"
            / "validation_reports"
        ),
    },

    "01D_Best_15MLP_features": {
        "root": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
        ),

        "training": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
            / "training"
        ),

        "evaluation": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
            / "evaluation"
        ),

        "manifests": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
            / "manifests"
        ),

        "checksums": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
            / "checksums"
        ),

        "certification": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
            / "certification"
        ),

        "validation_reports": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
            / "validation_reports"
        ),
    },

    "01E_hybrid_representations": {
        "root": (
            REPRESENTATION_ROOT
            / "01E_hybrid_representations"
        ),

        "engineered_best_15ML_features_with_unsupervised_embeddings": (
            REPRESENTATION_ROOT
            / "01E_hybrid_representations"
            / "engineered_best_15ML_features_with_unsupervised_embeddings"
        ),

        "engineered_best_15MLP_features_with_unsupervised_embeddings": (
            REPRESENTATION_ROOT
            / "01E_hybrid_representations"
            / "engineered_best_15MLP_features_with_unsupervised_embeddings"
        ),

        "manifests": (
            REPRESENTATION_ROOT
            / "01E_hybrid_representations"
            / "manifests"
        ),

        "checksums": (
            REPRESENTATION_ROOT
            / "01E_hybrid_representations"
            / "checksums"
        ),

        "certification": (
            REPRESENTATION_ROOT
            / "01E_hybrid_representations"
            / "certification"
        ),

        "validation_reports": (
            REPRESENTATION_ROOT
            / "01E_hybrid_representations"
            / "validation_reports"
        ),
    },

}

REPRESENTATION_ARTIFACT_MAP = {

    "01A_simple_features": {

        "manifest": (
            REPRESENTATION_DIRECTORY_MAP[
                "01A_simple_features"
            ]["manifests"]
            / "01A_simple_features_manifest.json"
        ),

        "checksums": (
            REPRESENTATION_DIRECTORY_MAP[
                "01A_simple_features"
            ]["checksums"]
            / "01A_simple_features_checksums.json"
        ),

        "final_certification": (
            REPRESENTATION_DIRECTORY_MAP[
                "01A_simple_features"
            ]["certification"]
            / "final_certification.json"
        ),
    },

    "01B_unsupervised_entity_embeddings": {
        # Core notebook state
        "representation_state": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["manifests"]
            / "representation_state.json"
        ),

        # Foundation and graph validation
        "foundation_schema_report": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "foundation_schema_report.json"
        ),
        "relation_schema": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "relation_schema.csv"
        ),
        "graph_source_population": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["manifests"]
            / "graph_source_population.json"
        ),
        "node_counts": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "node_counts.json"
        ),
        "relation_edge_report": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "relation_edge_report.csv"
        ),

        # Runtime and training
        "graph_database": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["temporary"]
            / "heterogeneous_graph.duckdb"
        ),
        "training_checkpoint": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["checkpoints"]
            / "heterogeneous_embeddings_latest.pt"
        ),
        "training_history": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "training_history.csv"
        ),

        # Export and validation
        "embedding_export_report": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "embedding_export_report.csv"
        ),
        "embedding_validation": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "embedding_validation.csv"
        ),

        # Diagnostics
        "relation_vector_diagnostics": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "relation_vector_diagnostics.csv"
        ),
        "relation_reconstruction_diagnostics": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "relation_reconstruction_diagnostics.csv"
        ),
        "relation_reconstruction_summary": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "relation_reconstruction_summary.json"
        ),
        "relation_training_exposure_summary": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "relation_training_exposure_summary.csv"
        ),
        "frequency_stratified_embedding_diagnostics": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "frequency_stratified_embedding_diagnostics.csv"
        ),
        "diagnostic_contract": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "diagnostic_contract.json"
        ),
        "foundation_population_exclusion_contract": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["validation_reports"]
            / "foundation_population_exclusion_contract.json"
        ),

        # Final certification
        "manifest": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["manifests"]
            / "manifest.json"
        ),
        "checksums": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["checksums"]
            / "checksums.json"
        ),
        "final_certification": (
            REPRESENTATION_DIRECTORY_MAP[
                "01B_unsupervised_entity_embeddings"
            ]["certification"]
            / "final_certification.json"
        ),
    },

    "01C_engineered_features": {

        "manifest": (
            REPRESENTATION_DIRECTORY_MAP[
                "01C_engineered_features"
            ]["manifests"]
            / "01C_engineered_features_manifest.json"
        ),

        "checksums": (
            REPRESENTATION_DIRECTORY_MAP[
                "01C_engineered_features"
            ]["checksums"]
            / "01C_engineered_features_checksums.json"
        ),

        "final_certification": (
            REPRESENTATION_DIRECTORY_MAP[
                "01C_engineered_features"
            ]["certification"]
            / "final_certification.json"
        ),
    },
    
    "01D_Best_15MLP_features": {
        "root": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
        ),

        "training": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
            / "training"
        ),

        "evaluation": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
            / "evaluation"
        ),

        "manifests": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
            / "manifests"
        ),

        "checksums": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
            / "checksums"
        ),

        "certification": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
            / "certification"
        ),

        "validation_reports": (
            REPRESENTATION_ROOT
            / "01D_Best_15MLP_features"
            / "validation_reports"
        ),
    },

    "01E_hybrid_representations": {
        "engineered_best_15ML_features_with_unsupervised_embeddings": {
            "train": "engineered_best_15ML_features_with_unsupervised_embeddings_train.parquet",
            "validation": "engineered_best_15ML_features_with_unsupervised_embeddings_validation.parquet",
            "test": "engineered_best_15ML_features_with_unsupervised_embeddings_test.parquet",
        },

        "engineered_best_15MLP_features_with_unsupervised_embeddings": {
            "train": "engineered_best_15MLP_features_with_unsupervised_embeddings_train.parquet",
            "validation": "engineered_best_15MLP_features_with_unsupervised_embeddings_validation.parquet",
            "test": "engineered_best_15MLP_features_with_unsupervised_embeddings_test.parquet",
        },
    },
}




# ============================================================
# 01E — HYBRID ROOT CONSTANTS
# ============================================================

_01E_ROOT = (
    REPRESENTATION_ROOT
    / "01E_hybrid_representations"
)

_01E_ML_HYBRID_ROOT = (
    _01E_ROOT
    / "engineered_best_15ML_features_with_unsupervised_embeddings"
)

_01E_MLP_HYBRID_ROOT = (
    _01E_ROOT
    / "engineered_best_15MLP_features_with_unsupervised_embeddings"
)
# ============================================================
# Representation aliases
# ============================================================

_01A_KEY = "01A_simple_features"
_01A_DIRS = REPRESENTATION_DIRECTORY_MAP[_01A_KEY]
_01A_ARTIFACTS = REPRESENTATION_ARTIFACT_MAP[_01A_KEY]

_01B_KEY = "01B_unsupervised_entity_embeddings"
_01B_DIRS = REPRESENTATION_DIRECTORY_MAP[_01B_KEY]
_01B_ARTIFACTS = REPRESENTATION_ARTIFACT_MAP[_01B_KEY]

_01C_KEY = "01C_engineered_features"
_01C_DIRS = REPRESENTATION_DIRECTORY_MAP[_01C_KEY]
_01C_ARTIFACTS = REPRESENTATION_ARTIFACT_MAP[_01C_KEY]

_01D_KEY = "01D_Best_15MLP_features"
_01D_DIRS = REPRESENTATION_DIRECTORY_MAP[_01D_KEY]
_01D_ARTIFACTS = REPRESENTATION_ARTIFACT_MAP[_01D_KEY]

_01E_KEY = "01E_hybrid_representations"
_01E_DIRS = REPRESENTATION_DIRECTORY_MAP[_01E_KEY]
_01E_ARTIFACTS = REPRESENTATION_ARTIFACT_MAP[_01E_KEY]

# =============================================================================
# 01B Row-Level Representation Artifacts
# =============================================================================

_01B_ARTIFACTS.update(
    {
        "row_representation_manifest": (
            _01B_DIRS["manifests"]
            / "row_representation_manifest.json"
        ),

        "row_representation_checksums": (
            _01B_DIRS["checksums"]
            / "row_representation_checksums.json"
        ),

        "row_representation_certification": (
            _01B_DIRS["certification"]
            / "row_representation_certification.json"
        ),

        "row_representation_membership_validation": (
            _01B_DIRS["validation_reports"]
            / "row_representation_membership_validation.csv"
        ),

        "row_representation_population_validation": (
            _01B_DIRS["validation_reports"]
            / "row_representation_population_validation.csv"
        ),

        "row_representation_schema_validation": (
            _01B_DIRS["validation_reports"]
            / "row_representation_schema_validation.json"
        ),

        "row_representation_build_summary": (
            _01B_DIRS["validation_reports"]
            / "row_representation_build_summary.csv"
        ),

        "row_representation_database": (
            _01B_DIRS["temporary"]
            / "row_representation.duckdb"
        ),
    }
)
for entity in ("ip", "app", "device", "os", "channel"):
    _01B_ARTIFACTS[f"{entity}_embedding_table"] = (
        _01B_DIRS["embedding_tables"]
        / f"{entity}_embeddings.parquet"
    )

    _01B_ARTIFACTS[
        f"{entity}_source_training_entity_encoder"
    ] = (
        _01B_DIRS["source_training_entity_encoders"]
        / f"{entity}_node_map.parquet"
    )

    _01B_ARTIFACTS[f"{entity}_frequency_diagnostics"] = (
        _01B_DIRS["evaluation"]
        / f"{entity}_frequency.parquet"
    )

_01B_ARTIFACTS["pca_figure"] = (
    _01B_DIRS["figures"]
    / "pca.png"
)

_01B_ARTIFACTS["umap_figure"] = (
    _01B_DIRS["figures"]
    / "umap.png"
)

_01B_ARTIFACTS["tsne_figure"] = (
    _01B_DIRS["figures"]
    / "tsne.png"
)

_01B_DIRECTED_RELATIONS = (
    ("ip", "app"),
    ("app", "ip"),
    ("ip", "device"),
    ("device", "ip"),
    ("ip", "os"),
    ("os", "ip"),
    ("ip", "channel"),
    ("channel", "ip"),
    ("app", "device"),
    ("device", "app"),
    ("app", "os"),
    ("os", "app"),
    ("app", "channel"),
    ("channel", "app"),
    ("device", "os"),
    ("os", "device"),
    ("device", "channel"),
    ("channel", "device"),
    ("os", "channel"),
    ("channel", "os"),
)

for source_type, destination_type in _01B_DIRECTED_RELATIONS:
    relation_key = f"{source_type}_to_{destination_type}"

    _01B_ARTIFACTS[
        f"{relation_key}_relation_edges"
    ] = (
        _01B_DIRS["relation_edges"]
        / f"{relation_key}.parquet"
    )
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

# ============================================================
# SOURCE DATASET CONTRACT
# ============================================================

SOURCE_ID_COLUMN = "source_click_id"
TARGET_COLUMN = "is_attributed"
TIMESTAMP_COLUMN = "click_time"

SOURCE_ENTITY_COLUMNS = (
    "ip",
    "app",
    "device",
    "os",
    "channel",
)

SOURCE_TEMPORAL_COLUMNS = (
    "minute",
    "hour",
    "hour_sin",
    "hour_cos",
)

# ============================================================
# SOURCE ENTITY DATA TYPES
# ============================================================

SOURCE_ENTITY_DTYPES = {
    "ip": "uint32",
    "app": "uint16",
    "device": "uint16",
    "os": "uint16",
    "channel": "uint16",
}

SOURCE_TEMPORAL_DTYPES = {
    "minute": "uint8",
    "hour": "uint8",
    "hour_sin": "float32",
    "hour_cos": "float32",
}


BEST_15MLP_FEATURES = (
    "app",
    "ip_log_freq",
    "channel",
    "device",
    "ip_os_log_freq",
    "ip_device_log_freq",
    "app_channel_log_freq",
    "ip_freq",
    "ip_device_freq_ratio",
    "app_log_freq",
    "os",
    "ip_app_log_freq",
    "app_channel_freq_ratio",
    "app_os_log_freq",
    "ip_os_freq",
)
# =============================================================================
# Registered Source Dataset — authoritative 00A outputs
# =============================================================================

REGISTERED_SOURCE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "datasets"
    / "00A_source_registration"
)

REGISTERED_SOURCE_TRAIN_PATH = (
    REGISTERED_SOURCE_ROOT
    / "train"
    / "train_registered.parquet"
)

REGISTERED_SOURCE_VALIDATION_PATH = (
    REGISTERED_SOURCE_ROOT
    / "validation"
    / "validation_registered.parquet"
)

REGISTERED_SOURCE_TEST_PATH = (
    REGISTERED_SOURCE_ROOT
    / "test"
    / "test_registered.parquet"
)

# Backward-compatible aliases.
# Existing notebooks using SOURCE_* continue to work,
# but they now resolve to the authoritative 00A registered files.
SOURCE_TRAIN_PATH = (
    REGISTERED_SOURCE_TRAIN_PATH
)

SOURCE_VALIDATION_PATH = (
    REGISTERED_SOURCE_VALIDATION_PATH
)

SOURCE_TEST_PATH = (
    REGISTERED_SOURCE_TEST_PATH
)

TRAIN_PATH = SOURCE_TRAIN_PATH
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

TRAIN_MEMBERSHIP_FILENAME = "train_membership.parquet"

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
# MODEL ADAPTER CONTRACT
# =============================================================================

SUPPORTED_MODEL_ADAPTERS = (
    "ml_adapter",
    "mlp_adapter",
    "hgat_adapter",
    "ragformer_adapter",
)
MODEL_ADAPTER_ROOTS = {
    "ml_adapter":
        DATA_DIR / "prepared_model_inputs" / "ml_adapter",

    "mlp_adapter":
        DATA_DIR / "prepared_model_inputs" / "mlp_adapter",

    "hgat_adapter":
        DATA_DIR / "prepared_model_inputs" / "hgat_adapter",

    "ragformer_adapter":
        DATA_DIR / "prepared_model_inputs" / "ragformer_adapter",
}
# =============================================================================
# MODEL-FACING REPRESENTATIONS
# =============================================================================

MODEL_REPRESENTATIONS = (
    "simple_features",
    "unsupervised_entity_embeddings",
    "engineered_features",
    "Best_15MLP_features",
    "engineered_best_15ML_features_with_unsupervised_embeddings",
    "engineered_best_15MLP_features_with_unsupervised_embeddings",
)


# =============================================================================
# MODEL REPRESENTATION -> REPRESENTATION STAGE
# =============================================================================

MODEL_REPRESENTATION_STAGE_MAP = {

    "simple_features":
        "01A_simple_features",

    "unsupervised_entity_embeddings":
        "01B_unsupervised_entity_embeddings",

    "engineered_features":
        "01C_engineered_features",

    "Best_15MLP_features":
        "01D_Best_15MLP_features",

    "engineered_best_15ML_features_with_unsupervised_embeddings":
        "01E_hybrid_representations",

    "engineered_best_15MLP_features_with_unsupervised_embeddings":
        "01E_hybrid_representations",
}



# =============================================================================
# MODEL ADAPTER ROOTS
# =============================================================================

PREPARED_MODEL_INPUT_ROOT = (
    DATA_DIR
    / "prepared_model_inputs"
)


MODEL_ADAPTER_ROOTS = {

    "ml_adapter":
        PREPARED_MODEL_INPUT_ROOT
        / "ml_adapter",

    "mlp_adapter":
        PREPARED_MODEL_INPUT_ROOT
        / "mlp_adapter",

    "hgat_adapter":
        PREPARED_MODEL_INPUT_ROOT
        / "hgat_adapter",

    "ragformer_adapter":
        PREPARED_MODEL_INPUT_ROOT
        / "ragformer_adapter",
}

# =============================================================================
# ADAPTER -> MODEL FAMILY
# =============================================================================

PREPARED_INPUT_ADAPTER_MODEL_FAMILY_MAP = {

    "02A_ml_adapter":
        "ML",

    "02B_mlp_adapter":
        "MLP",

    "02C_hgat_adapter":
        "HGAT",

    "02D_ragformer_adapter":
        "RAGFormer",
}
# ============================================================
# MODEL-FACING REPRESENTATION CONTRACT
# ============================================================

MODEL_REPRESENTATIONS = (
    "simple_features",
    "unsupervised_entity_embeddings",
    "engineered_features",
    "Best_15MLP_features",
    "engineered_best_15ML_features_with_unsupervised_embeddings",
    "engineered_best_15MLP_features_with_unsupervised_embeddings",
)



# =============================================================================
# ML ADAPTER REPRESENTATION DIRECTORY CONTRACT
# =============================================================================

ML_ADAPTER_REPRESENTATION_DIRECTORY_MAP = {

    "simple_features":
        "02_simple_features",

    "unsupervised_entity_embeddings":
        "02_unsupervised_entity_embeddings",

    "engineered_features":
        "02_engineered_features",

    "Best_15MLP_features":
        "02_Best_15MLP_features",

    "engineered_best_15ML_features_with_unsupervised_embeddings":
        "02_engineered_best_15ML_features_with_unsupervised_embeddings",

    "engineered_best_15MLP_features_with_unsupervised_embeddings":
        "02_engineered_best_15MLP_features_with_unsupervised_embeddings",
}

# =============================================================================
# ML ADAPTER ROOT RESOLVER
# =============================================================================

def get_ml_adapter_root(
    representation: str,
) -> Path:
    """
    Return the authoritative ML-adapter root for one model-facing
    representation.
    """

    if representation not in MODEL_REPRESENTATIONS:
        raise KeyError(
            f"Unsupported model representation: {representation!r}. "
            f"Available: {MODEL_REPRESENTATIONS}"
        )

    directory_name = (
        ML_ADAPTER_REPRESENTATION_DIRECTORY_MAP[
            representation
        ]
    )

    return (
        MODEL_ADAPTER_ROOTS["ml_adapter"]
        / directory_name
    )






TABULAR_PREPARED_DATASET_FILENAMES = {
    "training":
        "prepared_train.parquet",

    "validation":
        "prepared_validation.parquet",

    "test":
        "prepared_test.parquet",

    "debug_validation":
        "prepared_debug_validation.parquet",
}

# =============================================================================
# ML TRAINING INPUT RESOLVER
# =============================================================================

def get_ml_training_input(
    representation: str,
    ratio: str,
) -> Path:
    """
    Resolve a ratio-specific ML prepared training input.
    """

    if ratio not in ("3to1", "10to1", "30to1"):
        raise ValueError(
            f"Unsupported training ratio: {ratio!r}"
        )

    return (
        get_ml_adapter_root(representation)
        / "training"
        / ratio
        / "prepared_train.parquet"
    )
    
ML_ADAPTER_REPRESENTATION_DIRECTORY_MAP = {
    "simple_features":
        "02_simple_features",

    "unsupervised_entity_embeddings":
        "02_unsupervised_entity_embeddings",

    "engineered_features":
        "02_engineered_features",

    "Best_15MLP_features":
        "02_Best_15MLP_features",

    "engineered_best_15ML_features_with_unsupervised_embeddings":
        "02_engineered_best_15ML_features_with_unsupervised_embeddings",

    "engineered_best_15MLP_features_with_unsupervised_embeddings":
        "02_engineered_best_15MLP_features_with_unsupervised_embeddings",
}   
# =============================================================================
# ML EVALUATION INPUT RESOLVERS
# =============================================================================

def get_ml_validation_input(
    representation: str,
) -> Path:

    return (
        get_ml_adapter_root(representation)
        / "evaluation"
        / "validation"
        / "prepared_validation.parquet"
    )


def get_ml_test_input(
    representation: str,
) -> Path:

    return (
        get_ml_adapter_root(representation)
        / "evaluation"
        / "test"
        / "prepared_test.parquet"
    )
# =============================================================================
# ML ADAPTER GOVERNANCE ARTIFACTS
# =============================================================================

def get_ml_adapter_certification(
    representation: str,
) -> Path:

    return (
        get_ml_adapter_root(representation)
        / "certification"
        / "final_certification.json"
    )


def get_ml_adapter_manifest(
    representation: str,
) -> Path:

    return (
        get_ml_adapter_root(representation)
        / "manifests"
        / "manifest.json"
    )


def get_ml_feature_contract(
    representation: str,
) -> Path:

    return (
        get_ml_adapter_root(representation)
        / "manifests"
        / "feature_contract.json"
    )


def get_ml_population_contract(
    representation: str,
) -> Path:

    return (
        get_ml_adapter_root(representation)
        / "manifests"
        / "population_contract.json"
    )
    
def get_ml_adapter_directories(
    representation: str,
) -> dict[str, Path]:

    root = get_ml_adapter_root(
        representation
    )

    return {
        "root":
            root,

        "training":
            root / "training",

        "evaluation":
            root / "evaluation",

        "manifests":
            root / "manifests",

        "checksums":
            root / "checksums",

        "certification":
            root / "certification",

        "validation_reports":
            root / "validation_reports",

        "temporary":
            root / "temporary",
    }
# =============================================================================
# ML ADAPTER CONTRACT SELF-AUDIT
# =============================================================================

_EXPECTED_MODEL_REPRESENTATIONS = {
    "simple_features",
    "unsupervised_entity_embeddings",
    "engineered_features",
    "Best_15MLP_features",
    "engineered_best_15ML_features_with_unsupervised_embeddings",
    "engineered_best_15MLP_features_with_unsupervised_embeddings",
}

if set(MODEL_REPRESENTATIONS) != _EXPECTED_MODEL_REPRESENTATIONS:
    raise RuntimeError(
        "MODEL_REPRESENTATIONS contract mismatch."
    )


_EXPECTED_MODEL_ADAPTERS = {
    "ml_adapter",
    "mlp_adapter",
    "hgat_adapter",
    "ragformer_adapter",
}

if set(SUPPORTED_MODEL_ADAPTERS) != _EXPECTED_MODEL_ADAPTERS:
    raise RuntimeError(
        "SUPPORTED_MODEL_ADAPTERS contract mismatch."
    )


if set(MODEL_ADAPTER_ROOTS) != _EXPECTED_MODEL_ADAPTERS:
    raise RuntimeError(
        "MODEL_ADAPTER_ROOTS contract mismatch."
    )


if set(ML_ADAPTER_REPRESENTATION_DIRECTORY_MAP) != (
    _EXPECTED_MODEL_REPRESENTATIONS
):
    raise RuntimeError(
        "ML_ADAPTER_REPRESENTATION_DIRECTORY_MAP "
        "contract mismatch."
    )


if set(MODEL_REPRESENTATION_STAGE_MAP) != (
    _EXPECTED_MODEL_REPRESENTATIONS
):
    raise RuntimeError(
        "MODEL_REPRESENTATION_STAGE_MAP contract mismatch."
    )


if len(set(
    ML_ADAPTER_REPRESENTATION_DIRECTORY_MAP.values()
)) != len(MODEL_REPRESENTATIONS):
    raise RuntimeError(
        "ML adapter representation directory names "
        "must be unique."
    )


for representation in MODEL_REPRESENTATIONS:

    directory_name = (
        ML_ADAPTER_REPRESENTATION_DIRECTORY_MAP[
            representation
        ]
    )

    if not directory_name.startswith("02_"):
        raise RuntimeError(
            f"Invalid ML adapter directory name for "
            f"{representation!r}: {directory_name!r}"
        )
# =============================================================================
# Public prepared-input API
# =============================================================================

def get_prepared_model_input_directory(
    adapter: str,
    representation: str,
    directory: str,
) -> Path:
    """
    Return a registered prepared-model-input directory.

    Parameters
    ----------
    adapter:
        Prepared-input adapter contract. The supported value is
        ``"02B_ml"``.

    representation:
        Registered representation key.

    directory:
        Registered prepared-input directory name.
    """

    if adapter != "02B_ml":

        raise KeyError(
            f"Unsupported prepared-input adapter: {adapter!r}. "
            "Supported value: '02B_ml'."
        )


    directories = (
        _build_prepared_02b_ml_directories(
            representation
        )
    )


    if directory not in directories:

        raise KeyError(
            f"Unsupported prepared-input directory: "
            f"{directory!r}. "
            f"Available values: {tuple(directories)}"
        )


    return directories[
        directory
    ]


def get_prepared_model_input_artifact_path(
    adapter: str,
    representation: str,
    artifact: str,
) -> Path:
    """
    Return an authoritative 02B prepared-model-input artifact path.

    Parameters
    ----------
    adapter:
        Prepared-input adapter contract. The supported value is
        ``"02B_ml"``.

    representation:
        Registered representation key.

    artifact:
        Registered prepared-input artifact name.
    """

    if adapter != "02B_ml":

        raise KeyError(
            f"Unsupported prepared-input adapter: "
            f"{adapter!r}. "
            "Supported adapter: '02B_ml'."
        )


    artifacts = (
        _build_prepared_02b_ml_artifacts(
            representation
        )
    )


    if artifact not in artifacts:

        raise KeyError(
            f"Unsupported prepared-input artifact: "
            f"{artifact!r}. "
            f"Available values: {tuple(artifacts)}"
        )


    return artifacts[
        artifact
    ]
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


def get_source_entity_dtypes() -> dict[str, str]:
    return dict(SOURCE_ENTITY_DTYPES)
    
def create_representation_directories() -> None:
    for directory_map in REPRESENTATION_DIRECTORY_MAP.values():
        for path in directory_map.values():
            Path(path).mkdir(
                parents=True,
                exist_ok=True,
            )

    for representation in SUPPORTED_REPRESENTATIONS:
        for ratio in ("3to1", "10to1", "30to1"):
            get_representation_output_path(
                representation,
                split="training",
                ratio=ratio,
            ).parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        for split in (
            "validation_full",
            "test_full",
            "debug_validation",
        ):
            get_representation_output_path(
                representation,
                split=split,
            ).parent.mkdir(
                parents=True,
                exist_ok=True,
            )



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

def get_debug_validation_source_path() -> Path:
    """
    Return the authoritative debug-validation source population.

    The debug population must already be certified and must not be
    sampled inside downstream representation notebooks.
    """
    return Path(
        get_registered_source_paths()["validation"]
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


def get_registered_source_paths() -> dict[str, Path]:
    """Return the certified 00A Registered Source Dataset paths."""

    return {
        "train": REGISTERED_SOURCE_TRAIN_PATH,
        "validation": (
            REGISTERED_SOURCE_VALIDATION_PATH
        ),
        "test": REGISTERED_SOURCE_TEST_PATH,
    }
    
def validate_registered_source_files() -> dict:
    """Validate certified 00A Registered Source Dataset files."""

    paths = get_registered_source_paths()

    results = {
        split: {
            "path": str(path),
            "exists": path.exists(),
            "is_file": path.is_file(),
        }
        for split, path in paths.items()
    }

    missing_splits = [
        split
        for split, result in results.items()
        if not (
            result["exists"]
            and result["is_file"]
        )
    ]

    return {
        "registered_source_root": str(
            REGISTERED_SOURCE_ROOT
        ),
        "splits": results,
        "all_registered_source_files_present": (
            len(missing_splits) == 0
        ),
        "missing_splits": missing_splits,
    }
def get_entity_order():
    return (
        "ip",
        "app",
        "device",
        "os",
        "channel",
    )
    
def get_registered_source_schema_contract() -> dict:
    """
    Return the authoritative column contract for the Registered Source Dataset.
    """
    return {
        "source_id_column": "source_click_id",
        "target_column": "is_attributed",
        "timestamp_column": "click_time",
        "entity_order": get_entity_order(),
        "prohibited_model_features": (
            "day",
            "day_of_week",
        ),
        "approved_temporal_features": (
            "hour",
            "minute_5_bucket",
            "minute_15_bucket",
            "time_of_day_segment",
            "hour_sin",
            "hour_cos",
        ),
    }
    
    



# =============================================================================
# Public Representation API
# =============================================================================

def ensure_parent(path: Path) -> Path:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    return path
    
def get_representation_root(
    representation: str,
) -> Path:
    """
    Return the authoritative root directory for a representation track.
    """
    if representation not in REPRESENTATION_DIRECTORY_MAP:
        raise KeyError(
            f"Unsupported representation: {representation!r}. "
            f"Supported values: "
            f"{tuple(REPRESENTATION_DIRECTORY_MAP)}"
        )

    return Path(
        REPRESENTATION_DIRECTORY_MAP[representation]["root"]
    )


def get_representation_directory(
    representation: str,
    directory: str,
) -> Path:
    """
    Return one registered directory owned by a representation track.
    """
    if representation not in REPRESENTATION_DIRECTORY_MAP:
        raise KeyError(
            f"Unsupported representation: {representation!r}"
        )

    directory_map = REPRESENTATION_DIRECTORY_MAP[representation]

    if directory not in directory_map:
        raise KeyError(
            f"Unsupported directory {directory!r} for "
            f"{representation!r}. Available values: "
            f"{tuple(directory_map)}"
        )

    return Path(directory_map[directory])


def get_representation_artifact_path(
    representation: str,
    artifact: str,
) -> Path:
    """
    Return the authoritative path for a registered representation artifact.

    Dynamic epoch reports are supported through artifact names such as:
        relation_training_epoch_001
        relation_training_epoch_002
    """
    if representation not in REPRESENTATION_ARTIFACT_MAP:
        raise KeyError(
            f"No artifact contract registered for: "
            f"{representation!r}"
        )

    artifact_map = REPRESENTATION_ARTIFACT_MAP[representation]

    if artifact in artifact_map:
        return Path(artifact_map[artifact])

    epoch_prefix = "relation_training_epoch_"

    if (
        representation
        == "01B_unsupervised_entity_embeddings"
        and artifact.startswith(epoch_prefix)
    ):
        epoch_text = artifact.removeprefix(epoch_prefix)

        if not epoch_text.isdigit():
            raise KeyError(
                f"Invalid relation-training epoch artifact: "
                f"{artifact!r}"
            )

        epoch = int(epoch_text)

        return (
            get_representation_directory(
                representation,
                "validation_reports",
            )
            / f"relation_training_epoch_{epoch:03d}.csv"
        )

    raise KeyError(
        f"Unsupported artifact {artifact!r} for "
        f"{representation!r}. Available static values: "
        f"{tuple(artifact_map)}"
    )

def get_prepared_input_certification(
    adapter: str,
    representation: str,
) -> Path:

    return (
        get_prepared_model_input_root(
            adapter,
            representation,
        )
        / "certification"
        / "final_certification.json"
    )


def get_prepared_input_manifest(
    adapter: str,
    representation: str,
) -> Path:

    return (
        get_prepared_model_input_root(
            adapter,
            representation,
        )
        / "manifests"
        / "manifest.json"
    )


def get_prepared_input_feature_contract(
    adapter: str,
    representation: str,
) -> Path:

    return (
        get_prepared_model_input_root(
            adapter,
            representation,
        )
        / "manifests"
        / "feature_contract.json"
    )    
# =============================================================================
# Representation Dataset Output API
# =============================================================================

def get_representation_output_path(
    representation: str,
    split: str,
    ratio: str | None = None,
) -> Path:
    """
    Return the authoritative row-level representation output path.

    Training outputs are ratio-specific.
    Validation, test, and debug-validation outputs are shared.
    """

    training_filenames = {
        "01A_simple_features": (
            "train_simple_features.parquet"
        ),
        "01B_unsupervised_entity_embeddings": (
            "train_unsupervised_entity_embeddings.parquet"
        ),
        "01C_engineered_features": (
            "train_engineered_features.parquet"
        ),
    }

    evaluation_filenames = {
        "01A_simple_features": {
            "validation_full": (
                "validation_simple_features.parquet"
            ),
            "test_full": (
                "test_simple_features.parquet"
            ),
            "debug_validation": (
                "debug_validation_simple_features.parquet"
            ),
        },
        "01B_unsupervised_entity_embeddings": {
            "validation_full": (
                "validation_unsupervised_entity_embeddings.parquet"
            ),
            "test_full": (
                "test_unsupervised_entity_embeddings.parquet"
            ),
            "debug_validation": (
                "debug_validation_unsupervised_entity_embeddings.parquet"
            ),
        },
        "01C_engineered_features": {
            "validation_full": (
                "validation_engineered_features.parquet"
            ),
            "test_full": (
                "test_engineered_features.parquet"
            ),
            "debug_validation": (
                "debug_validation_engineered_features.parquet"
            ),
        },
    }

    if representation not in training_filenames:
        raise KeyError(
            f"Unsupported representation: {representation!r}. "
            f"Supported values: {tuple(training_filenames)}"
        )

    if split == "training":
        if ratio not in ("3to1", "10to1", "30to1"):
            raise ValueError(
                "Training representation outputs require ratio="
                "'3to1', '10to1', or '30to1'."
            )

        return (
            get_representation_directory(
                representation,
                "training",
            )
            / ratio
            / training_filenames[representation]
        )

    if split in (
        "validation_full",
        "test_full",
        "debug_validation",
    ):
        return (
            get_representation_directory(
                representation,
                "evaluation",
            )
            / split
            / evaluation_filenames[
                representation
            ][split]
        )

    raise ValueError(
        f"Unsupported representation split: {split!r}"
    )
# =============================================================================
# Membership helpers
# =============================================================================

def get_membership_root() -> Path:
    """Return the certified Foundation membership root."""

    return MEMBERSHIP_ROOT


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

    path = MEMBERSHIP_ROOT / ratio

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
    """Validate certified Foundation membership files."""

    results = {}

    for ratio in RATIOS:
        path = get_train_membership_path(ratio)
        results[ratio] = {
            "path": str(path),
            "exists": path.exists(),
            "is_file": path.is_file(),
        }

    missing_ratios = [
        ratio
        for ratio, result in results.items()
        if not (
            result["exists"]
            and result["is_file"]
        )
    ]

    return {
        "membership_root": str(MEMBERSHIP_ROOT),
        "train_membership_filename": (
            TRAIN_MEMBERSHIP_FILENAME
        ),
        "ratios": results,
        "all_membership_files_present": (
            len(missing_ratios) == 0
        ),
        "missing_ratios": missing_ratios,
    }

def get_prepared_validation_input(
    adapter: str,
    representation: str,
) -> Path:

    root = get_prepared_model_input_root(
        adapter,
        representation,
    )

    return (
        root
        / "evaluation"
        / "validation"
        / "prepared_validation.parquet"
    )


def get_prepared_test_input(
    adapter: str,
    representation: str,
) -> Path:

    root = get_prepared_model_input_root(
        adapter,
        representation,
    )

    return (
        root
        / "evaluation"
        / "test"
        / "prepared_test.parquet"
    )
    
def get_prepared_debug_validation_input(
    adapter: str,
    representation: str,
) -> Path:

    root = get_prepared_model_input_root(
        adapter,
        representation,
    )

    return (
        root
        / "evaluation"
        / "debug_validation"
        / "prepared_debug_validation.parquet"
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
# ============================================================
# Model Output Directory Contract
# ============================================================

MODEL_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "model_outputs"
)

SUPPORTED_OUTPUT_REPRESENTATIONS = MODEL_REPRESENTATIONS


SUPPORTED_OUTPUT_PROFILES = (
    "3to1",
    "10to1",
    "30to1",
)


SUPPORTED_OUTPUT_STAGES = (
    "03A_ML",
    "03B_NN",
    "04A_HGAT",
    "04B_RAGFormer",
    "05A_RAGFormer_Contrastive",
    "06_Explainability",
)

SUPPORTED_ML_MODELS = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
)

def get_model_output_directory(
    *,
    representation: str,
    profile: str,
    stage: str,
    model: str | None = None,
) -> Path:
    """
    Resolve the standard Praxis model-output directory.

    Directory contract
    ------------------
    PROJECT_ROOT/
        model_outputs/
            <representation>/
                <profile>/
                    <stage>/
                        <model>/

    Example
    -------
    model_outputs/
        Unsupervised_embeddings/
            3to1/
                03A_ML/
                    xgboost/
    """

    # --------------------------------------------------------
    # Representation contract
    # --------------------------------------------------------

    if representation not in SUPPORTED_OUTPUT_REPRESENTATIONS:

        raise ValueError(
            f"Unsupported output representation: "
            f"{representation!r}. "
            f"Supported values: "
            f"{SUPPORTED_OUTPUT_REPRESENTATIONS}"
        )
    
    HYBRID_REPRESENTATION_CONTRACTS = {

    "engineered_best_15ML_features_with_unsupervised_embeddings": {
        "stage": "01E_hybrid_representations",
        "predictor_count": 330,
        "contains_unsupervised_embeddings": True,
        "contains_engineered_features": True,
        "raw_entity_ids_allowed": False,
        "source_id_column": "source_click_id",
        "target_column": "is_attributed",
    },

    "engineered_best_15MLP_features_with_unsupervised_embeddings": {
        "stage": "01E_hybrid_representations",
        "predictor_count": 331,
        "contains_unsupervised_embeddings": True,
        "contains_engineered_features": True,
        "raw_entity_ids_allowed": False,
        "source_id_column": "source_click_id",
        "target_column": "is_attributed",
    },
}
    # --------------------------------------------------------
    # Profile contract
    # --------------------------------------------------------

    if profile not in SUPPORTED_OUTPUT_PROFILES:

        raise ValueError(
            f"Unsupported output profile: "
            f"{profile!r}. "
            f"Supported values: "
            f"{SUPPORTED_OUTPUT_PROFILES}"
        )


    # --------------------------------------------------------
    # Stage contract
    # --------------------------------------------------------

    if stage not in SUPPORTED_OUTPUT_STAGES:

        raise ValueError(
            f"Unsupported output stage: "
            f"{stage!r}. "
            f"Supported values: "
            f"{SUPPORTED_OUTPUT_STAGES}"
        )


    # --------------------------------------------------------
    # 03A ML model contract
    # --------------------------------------------------------

    if (
        model is not None
        and
        stage == "03A_ML"
        and
        model not in SUPPORTED_ML_MODELS
    ):

        raise ValueError(
            f"Unsupported 03A ML model: "
            f"{model!r}. "
            f"Supported values: "
            f"{SUPPORTED_ML_MODELS}"
        )


    # --------------------------------------------------------
    # Construct standard output path
    # --------------------------------------------------------

    path = (
        MODEL_OUTPUT_ROOT
        / representation
        / profile
        / stage
    )


    if model is not None:

        path = (
            path
            / model
        )


    path.mkdir(
        parents=True,
        exist_ok=True,
    )


    return path