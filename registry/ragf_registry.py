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
        "architecture_revision": REGISTRY_ARCHITECTURE_REVISION,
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

REGISTRY_ARCHITECTURE_REVISION = "separated_relation_aware_and_temporal_graph_authorities_v1"
# =============================================================================
# 00C — RELATION-AWARE SAMPLED GRAPH TOPOLOGY
# =============================================================================
#
# PURPOSE
# -------
# Registry authority for the conventional relation-aware heterogeneous graph
# used by:
#
#     HGAT
#     RAGFormer
#     RAGFormer_Contrastive
#
# This topology is DISTINCT from:
#
#     00C_shared_full_training_temporal_topology
#
# The relation-aware topology is materialized separately for each certified
# entity-aware training ratio. Therefore sampling determines BOTH:
#
#     1. the supervised training population, and
#     2. the physical graph topology.
#
# The temporal topology follows a different contract:
#
#     - full registered training population
#     - sampling-independent context
#     - ratio membership controls supervision only
#
# DO NOT alias these two topology authorities.
# =============================================================================


# -----------------------------------------------------------------------------
# Identity
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_NAME = (
    "00C_shared_graph_topology"
)

RELATION_AWARE_TOPOLOGY_DISPLAY_NAME = (
    "00C Shared Ratio-Specific Relation-Aware Graph Topology"
)

RELATION_AWARE_TOPOLOGY_SCHEMA_VERSION = (
    "1.0"
)


# -----------------------------------------------------------------------------
# Physical authority
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_ROOT = (
    PROJECT_ROOT
    / "data"
    / "datasets"
    / RELATION_AWARE_TOPOLOGY_NAME
)

RAGFORMER_TOPOLOGY_ROOT = (
    PROJECT_ROOT
    / "data"
    / "datasets"
    / "00D_ragformer_topology"
)
# -----------------------------------------------------------------------------
# Construction policy
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_CONSTRUCTION_POLICY = (
    "ratio_specific_entity_aware_sampled_training_population"
)

RELATION_AWARE_TOPOLOGY_CONTEXT_POLICY = (
    "ratio_specific_sampled_graph_context"
)

RELATION_AWARE_TOPOLOGY_IS_SAMPLING_INDEPENDENT = False

RELATION_AWARE_TOPOLOGY_SAMPLING_ROLE = (
    "topology_and_supervision"
)


# -----------------------------------------------------------------------------
# Supported training profiles
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_RATIOS = (
    "3to1",
    "10to1",
    "30to1",
)


# -----------------------------------------------------------------------------
# Membership authority
# -----------------------------------------------------------------------------
#
# 00B source_click_id membership is authoritative.
#
# For ratio r:
#
#     V_click(00C, r) == membership(00B, r)
#
# This equality has been independently audited for 3to1, 10to1 and 30to1.
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_MEMBERSHIP_ROOT = (
    PROJECT_ROOT
    / "data"
    / "datasets"
    / "00B_entity_aware_sampling"
    / "memberships"
)

RELATION_AWARE_TOPOLOGY_MEMBERSHIP_FILENAME = (
    "train_membership.parquet"
)

RELATION_AWARE_TOPOLOGY_MEMBERSHIP_ID_COLUMN = (
    "source_click_id"
)


# -----------------------------------------------------------------------------
# Training-profile layout
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_TRAINING_PROFILES_ROOT = (
    RELATION_AWARE_TOPOLOGY_ROOT
    / "training_profiles"
)


def get_relation_aware_topology_profile_root(
    ratio: str,
):
    """
    Return the authoritative relation-aware 00C root for one training ratio.
    """

    if ratio not in RELATION_AWARE_TOPOLOGY_RATIOS:
        raise ValueError(
            "Unsupported relation-aware topology ratio: "
            f"{ratio!r}. "
            "Expected one of "
            f"{RELATION_AWARE_TOPOLOGY_RATIOS}."
        )

    return (
        RELATION_AWARE_TOPOLOGY_TRAINING_PROFILES_ROOT
        / ratio
        / "shared"
    )


# -----------------------------------------------------------------------------
# Physical subdirectories
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_CLICK_NODE_INDEX_DIRECTORY = (
    "click_node_index"
)

RELATION_AWARE_TOPOLOGY_RELATION_EDGES_DIRECTORY = (
    "relation_edges"
)

RELATION_AWARE_TOPOLOGY_REVERSE_RELATION_EDGES_DIRECTORY = (
    "reverse_relation_edges"
)

RELATION_AWARE_TOPOLOGY_SPLIT_MASKS_DIRECTORY = (
    "split_masks"
)


# -----------------------------------------------------------------------------
# Physical filenames
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_CLICK_NODE_INDEX_FILENAME = (
    "click_node_index.parquet"
)


# -----------------------------------------------------------------------------
# Node identity contract
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_SOURCE_CLICK_ID_COLUMN = (
    "source_click_id"
)

RELATION_AWARE_TOPOLOGY_LOCAL_CLICK_NODE_ID_COLUMN = (
    "local_click_node_id"
)


# -----------------------------------------------------------------------------
# Edge endpoint contract
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_EDGE_SOURCE_COLUMN = (
    "src_local_node_id"
)

RELATION_AWARE_TOPOLOGY_EDGE_DESTINATION_COLUMN = (
    "dst_local_node_id"
)


# -----------------------------------------------------------------------------
# Direction contract
# -----------------------------------------------------------------------------
#
# Forward:
#
#     click -> entity
#
# Therefore source_click_id corresponds to src_local_node_id.
#
# Reverse:
#
#     entity -> click
#
# Therefore source_click_id corresponds to dst_local_node_id.
#
# This distinction is critical. Applying the forward interpretation to reverse
# relations produces an invalid source_click_id/local-node alignment test.
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_FORWARD_CLICK_ENDPOINT = (
    "src"
)

RELATION_AWARE_TOPOLOGY_REVERSE_CLICK_ENDPOINT = (
    "dst"
)

RELATION_AWARE_TOPOLOGY_REVERSE_EDGES_ALLOWED = True


# -----------------------------------------------------------------------------
# Entity types
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_ENTITY_TYPES = (
    "ip",
    "app",
    "device",
    "os",
    "channel",
)


# -----------------------------------------------------------------------------
# Model-family authority
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_MODEL_FAMILIES = (
    "HGAT",
    "RAGFormer",
    "RAGFormer_Contrastive",
)



# =============================================================================
# 00D — RAGFORMER TOPOLOGY CONTRACT
# =============================================================================





# -------------------------------------------------------------------------
# Profile-level assets
# -------------------------------------------------------------------------




# -------------------------------------------------------------------------
# Relation-level assets
# -------------------------------------------------------------------------



# =============================================================================
# 00D — RAGFORMER TOPOLOGY CONTRACT
# =============================================================================





# -------------------------------------------------------------------------
# Shared profile-level filenames
# -------------------------------------------------------------------------




# -------------------------------------------------------------------------
# Relation-level filenames
# -------------------------------------------------------------------------







# -----------------------------------------------------------------------------


# =============================================================================
# 00D — RAGFORMER STRUCTURAL-SEMANTIC TOPOLOGY CONTRACT
# =============================================================================
#
# CURRENT OFFICIAL TOPOLOGY
# -------------------------
# Entity relations only:
#
#     app
#     channel
#     device
#     ip
#     os
#
# TEMPORAL RELATIONS
# ------------------
# hour, minute_15_bucket and minute_5_bucket remain registered as available
# experimental/future relations, but are excluded from the current official
# 00D topology.
#
# TRAINING POPULATION
# -------------------
# Ratio-specific certified one-hour entity-aware sampled training population.
#
# EVALUATION POPULATION
# ---------------------
# Validation and test use their natural unsampled chronological populations.
# Debug validation uses the registered fixed 100,000-row development subset.
#
# =============================================================================


# -----------------------------------------------------------------------------
# Identity
# -----------------------------------------------------------------------------

RAGFORMER_TOPOLOGY_NAME = (
    "00D_ragformer_topology"
)

RAGFORMER_TOPOLOGY_DISPLAY_NAME = (
    "00D RAGFormer Structural-Semantic Topology"
)


# -----------------------------------------------------------------------------
# Directory authorities
# -----------------------------------------------------------------------------

RAGFORMER_TOPOLOGY_TRAINING_PROFILES_ROOT = (
    RAGFORMER_TOPOLOGY_ROOT
    / "training_profiles"
)

RAGFORMER_TOPOLOGY_EVALUATION_ROOT = (
    RAGFORMER_TOPOLOGY_ROOT
    / "evaluation"
)

RAGFORMER_TOPOLOGY_CHECKSUMS_ROOT = (
    RAGFORMER_TOPOLOGY_ROOT
    / "checksums"
)

RAGFORMER_TOPOLOGY_ENTITY_NODE_MAPS_ROOT = (
    RAGFORMER_TOPOLOGY_ROOT
    / "entity_node_maps"
)

RAGFORMER_TOPOLOGY_MANIFESTS_ROOT = (
    RAGFORMER_TOPOLOGY_ROOT
    / "manifests"
)

RAGFORMER_TOPOLOGY_REBUILD_AUDITS_ROOT = (
    RAGFORMER_TOPOLOGY_ROOT
    / "rebuild_audits"
)

RAGFORMER_TOPOLOGY_REPAIR_BUILDS_ROOT = (
    RAGFORMER_TOPOLOGY_ROOT
    / "repair_builds"
)

RAGFORMER_TOPOLOGY_VALIDATION_REPORTS_ROOT = (
    RAGFORMER_TOPOLOGY_ROOT
    / "validation_reports"
)


# -----------------------------------------------------------------------------
# Training profiles
# -----------------------------------------------------------------------------

RAGFORMER_TOPOLOGY_RATIOS = (
    "3to1",
    "10to1",
    "30to1",
)

RAGFORMER_TOPOLOGY_TRAINING_POPULATION_POLICY = (
    "ratio_specific_one_hour_entity_aware_sampled_population"
)


# -----------------------------------------------------------------------------
# Relation authority
# -----------------------------------------------------------------------------

RAGFORMER_TOPOLOGY_ENTITY_TYPES = (
    "app",
    "channel",
    "device",
    "ip",
    "os",
)


# CURRENT OFFICIAL 00D relations
RAGFORMER_TOPOLOGY_RELATIONS = (
    "app",
    "channel",
    "device",
    "ip",
    "os",
)


# Retained for future RAGFormer topology experiments / notebooks.
RAGFORMER_TOPOLOGY_TEMPORAL_RELATIONS = (
    "hour",
    "minute_15_bucket",
    "minute_5_bucket",
)


# Everything registered as a potentially available RAGFormer relation.
RAGFORMER_TOPOLOGY_AVAILABLE_RELATIONS = (
    RAGFORMER_TOPOLOGY_RELATIONS
    +
    RAGFORMER_TOPOLOGY_TEMPORAL_RELATIONS
)


# Explicitly excluded from the CURRENT official 00D topology.
RAGFORMER_TOPOLOGY_EXCLUDED_RELATIONS = (
    RAGFORMER_TOPOLOGY_TEMPORAL_RELATIONS
)


# -----------------------------------------------------------------------------
# Authorized model families
# -----------------------------------------------------------------------------

RAGFORMER_TOPOLOGY_MODEL_FAMILIES = (
    "RAGFormer",
    "RAGFormer_Contrastive",
)


# -----------------------------------------------------------------------------
# Evaluation authority
# -----------------------------------------------------------------------------

RAGFORMER_TOPOLOGY_EVALUATION_PROFILE_MAP = {
    "debug_validation": "shared",
    "validation": "full",
    "test": "full",
}


RAGFORMER_TOPOLOGY_EVALUATION_EXPECTED_ROWS = {
    "debug_validation": 100_000,
    "validation": 18_884_196,
    "test": 53_016_937,
}


RAGFORMER_TOPOLOGY_DEBUG_VALIDATION_ROWS = (
    RAGFORMER_TOPOLOGY_EVALUATION_EXPECTED_ROWS[
        "debug_validation"
    ]
)


RAGFORMER_TOPOLOGY_EVALUATION_POPULATION_POLICY = (
    "natural_unsampled_chronological_population"
)


# -----------------------------------------------------------------------------
# Structural-semantic construction contract
# -----------------------------------------------------------------------------

RAGFORMER_TOPOLOGY_HOPS = (
    2
)

RAGFORMER_TOPOLOGY_MAX_HOP1_NEIGHBORS = (
    1
)

RAGFORMER_TOPOLOGY_MAX_HOP2_NEIGHBORS = (
    20
)

RAGFORMER_TOPOLOGY_BOUNDED_ENTITY_POOL_SIZE = (
    21
)

RAGFORMER_TOPOLOGY_NEIGHBOR_SELECTION_POLICY = (
    "deterministic_entity_local_prefix_ordered_by_src_local_node_id"
)


# -----------------------------------------------------------------------------
# Profile-level artifact filenames
# -----------------------------------------------------------------------------

RAGFORMER_TOPOLOGY_TARGET_INDEX_FILENAME = (
    "target_click_index.parquet"
)

RAGFORMER_TOPOLOGY_TARGET_CONTRACT_FILENAME = (
    "00D_target_population_contract.json"
)

RAGFORMER_TOPOLOGY_MASTER_CERTIFICATION_FILENAME = (
    "00D_MASTER_CERTIFICATION.json"
)

RAGFORMER_TOPOLOGY_MANIFEST_FILENAME = (
    "00D_ragformer_topology_manifest.json"
)


# -----------------------------------------------------------------------------
# Relation-level artifact filenames
# -----------------------------------------------------------------------------

RAGFORMER_TOPOLOGY_NODE_MAP_FILENAME = (
    "node_map.parquet"
)

RAGFORMER_TOPOLOGY_EDGES_FILENAME = (
    "topology_edges.parquet"
)

RAGFORMER_TOPOLOGY_TWO_HOP_SEQUENCE_FILENAME = (
    "two_hop_sequence.parquet"
)

RAGFORMER_TOPOLOGY_RELATION_CONTRACT_FILENAME = (
    "relation_contract.json"
)


# -----------------------------------------------------------------------------
# Standard profile internal directory names
# -----------------------------------------------------------------------------

RAGFORMER_TOPOLOGY_SHARED_DIRECTORY = (
    "shared"
)

RAGFORMER_TOPOLOGY_RELATIONS_DIRECTORY = (
    "relations"
)

RAGFORMER_TOPOLOGY_MANIFESTS_DIRECTORY = (
    "manifests"
)

RAGFORMER_TOPOLOGY_SUMMARIES_DIRECTORY = (
    "summaries"
)

RAGFORMER_TOPOLOGY_CERTIFICATION_DIRECTORY = (
    "certification"
)

RAGFORMER_TOPOLOGY_CHECKPOINTS_DIRECTORY = (
    "checkpoints"
)

RAGFORMER_TOPOLOGY_LOGS_DIRECTORY = (
    "logs"
)

RAGFORMER_TOPOLOGY_TEMPORARY_DIRECTORY = (
    "temporary"
)


# -----------------------------------------------------------------------------
# Physical schema authority
# -----------------------------------------------------------------------------

RAGFORMER_TOPOLOGY_EDGE_DTYPES = {
    "target_local_click_node_id": "int64",
    "target_source_click_id": "int64",
    "entity_node_id": "int64",
    "neighbor_local_click_node_id": "int64",
    "neighbor_source_click_id": "int64",
    "neighbor_rank": "int32",
}


RAGFORMER_TOPOLOGY_SEQUENCE_DTYPES = {
    "target_local_click_node_id": "int64",
    "target_source_click_id": "int64",
    "relation_id": "int32",
    "hop_id": "int32",
    "group_id": "int32",
    "sequence_position": "int32",
    "token_type": "string",
    "token_local_node_id": "int64",
    "token_source_click_id": "int64",
    "entity_node_id": "int64",
}

# =============================================================================
# END 00D — RAGFORMER STRUCTURAL-SEMANTIC TOPOLOGY CONTRACT
# =============================================================================


# Adapter authority
# -----------------------------------------------------------------------------
#
# IMPORTANT:
#
# Conventional relation-aware models use graph_adapter.
# Temporal_HGAT uses temporal_graph_adapter.
#
# These must remain separate.
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_ADAPTER_NAME = (
    "graph_adapter"
)

# -----------------------------------------------------------------------------
# Explicit separation from temporal topology
# -----------------------------------------------------------------------------

RELATION_AWARE_TOPOLOGY_VARIANT = (
    "ratio_specific_sampled_relation_aware"
)

RELATION_AWARE_TOPOLOGY_ROLE = (
    "ratio_specific_relation_aware_heterogeneous_context"
)


# =============================================================================
# RELATION-AWARE TOPOLOGY ACCESSORS
# =============================================================================

def get_relation_aware_topology_root():
    """
    Return the authoritative conventional relation-aware 00C topology root.
    """
    return RELATION_AWARE_TOPOLOGY_ROOT


def get_relation_aware_topology_training_profiles_root():
    """
    Return the root containing ratio-specific relation-aware topologies.
    """
    return RELATION_AWARE_TOPOLOGY_TRAINING_PROFILES_ROOT


def get_relation_aware_topology_click_node_index_path(
    ratio: str,
):
    """
    Return the authoritative click-node index for one ratio.
    """

    return (
        get_relation_aware_topology_profile_root(ratio)
        / RELATION_AWARE_TOPOLOGY_CLICK_NODE_INDEX_DIRECTORY
        / RELATION_AWARE_TOPOLOGY_CLICK_NODE_INDEX_FILENAME
    )


def get_relation_aware_topology_relation_edges_root(
    ratio: str,
):
    """
    Return forward relation-edge root for one ratio.
    """

    return (
        get_relation_aware_topology_profile_root(ratio)
        / RELATION_AWARE_TOPOLOGY_RELATION_EDGES_DIRECTORY
    )


def get_relation_aware_topology_reverse_relation_edges_root(
    ratio: str,
):
    """
    Return reverse relation-edge root for one ratio.
    """

    return (
        get_relation_aware_topology_profile_root(ratio)
        / RELATION_AWARE_TOPOLOGY_REVERSE_RELATION_EDGES_DIRECTORY
    )


def get_relation_aware_topology_split_masks_root(
    ratio: str,
):
    """
    Return split-mask root for one ratio.
    """

    return (
        get_relation_aware_topology_profile_root(ratio)
        / RELATION_AWARE_TOPOLOGY_SPLIT_MASKS_DIRECTORY
    )


def get_relation_aware_topology_membership_path(
    ratio: str,
):
    """
    Return authoritative 00B membership used to construct one ratio topology.
    """

    if ratio not in RELATION_AWARE_TOPOLOGY_RATIOS:
        raise ValueError(
            f"Unsupported ratio: {ratio!r}"
        )

    return (
        RELATION_AWARE_TOPOLOGY_MEMBERSHIP_ROOT
        / ratio
        / RELATION_AWARE_TOPOLOGY_MEMBERSHIP_FILENAME
    )

# =============================================================================
# 00C — SHARED FULL-TRAINING CAUSAL TEMPORAL TOPOLOGY CONTRACT
# =============================================================================
#
# The TEMPORAL 00C branch owns ONE graph foundation built from the COMPLETE
# registered TRAIN split. This contract does not apply to the ratio-specific
# relation-aware 00C branch defined above.
#
# The final 00C asset contains:
#
#   A. the already-built heterogeneous structural/context topology:
#        click -> ip
#        click -> app
#        click -> device
#        click -> os
#        click -> channel
#        click -> hour
#        click -> minute_5_bucket
#        click -> minute_15_bucket
#        click -> time_of_day_segment
#
#   B. the certified causal click-to-click temporal-event topology:
#        previous click -> current click
#
# Sampling profiles DO NOT rebuild topology.
# 3to1 / 10to1 / 30to1 memberships control supervised target populations only.
#
# Physical compatibility policy:
# - Keep the existing 00C root unchanged.
# - Keep the existing core artifacts unchanged for provenance.
# - Store causal temporal-event edges under edges/temporal_event/.
# - The final causal-temporal certification becomes authoritative for 04A.
# =============================================================================

SHARED_TEMPORAL_TOPOLOGY_NAME = (
    "00C_shared_full_training_temporal_topology"
)

SHARED_TEMPORAL_TOPOLOGY_DISPLAY_NAME = (
    "00C Shared Full-Training Causal Temporal Topology"
)

SHARED_TEMPORAL_TOPOLOGY_ROOT = (
    DATA_DIR
    / "datasets"
    / SHARED_TEMPORAL_TOPOLOGY_NAME
)

SHARED_TEMPORAL_TOPOLOGY_VARIANT = (
    "full_registered_train_sampling_independent_causal_temporal_v2"
)

SHARED_TEMPORAL_TOPOLOGY_SCHEMA_VERSION = "2.0"
SHARED_TEMPORAL_TOPOLOGY_SOURCE_SPLIT = "train"
SHARED_TEMPORAL_TOPOLOGY_NODE_ID_COLUMN = "source_click_id"
SHARED_TEMPORAL_TOPOLOGY_TIMESTAMP_COLUMN = "click_time"
SHARED_TEMPORAL_TOPOLOGY_IS_SAMPLING_INDEPENDENT = True

SHARED_TEMPORAL_TOPOLOGY_CONSTRUCTION_POLICY = (
    "complete_registered_training_split"
)

SHARED_TEMPORAL_TOPOLOGY_SUPERVISION_POLICY = (
    "ratio_specific_source_click_id_memberships_control_supervision_only"
)

SHARED_TEMPORAL_TOPOLOGY_CONTEXT_POLICY = (
    "full_registered_training_context_preserved_across_sampling_ratios"
)

# --------------------------------------------------------------------------
# Existing structural/context topology contract
# --------------------------------------------------------------------------

SHARED_TEMPORAL_TOPOLOGY_ENTITY_TYPES = (
    "ip",
    "app",
    "device",
    "os",
    "channel",
)

SHARED_TEMPORAL_TOPOLOGY_TEMPORAL_NODE_TYPES = (
    "hour",
    "minute_5_bucket",
    "minute_15_bucket",
    "time_of_day_segment",
)

SHARED_TEMPORAL_TOPOLOGY_EXCLUDED_TEMPORAL_FEATURES = (
    "day",
    "day_of_week",
)

# --------------------------------------------------------------------------
# Final causal temporal-event topology contract
# --------------------------------------------------------------------------

SHARED_CAUSAL_TEMPORAL_EVENT_RELATIONS = (
    "ip_prev",
    "ip_app_prev",
    "ip_device_prev",
    "ip_os_prev",
    "ip_channel_prev",
)

SHARED_CAUSAL_TEMPORAL_EVENT_SEQUENCE_KEYS = {
    "ip_prev": (
        "ip",
    ),
    "ip_app_prev": (
        "ip",
        "app",
    ),
    "ip_device_prev": (
        "ip",
        "device",
    ),
    "ip_os_prev": (
        "ip",
        "os",
    ),
    "ip_channel_prev": (
        "ip",
        "channel",
    ),
}

SHARED_CAUSAL_TEMPORAL_EVENT_EDGE_COLUMNS = (
    "src_click_id",
    "dst_click_id",
    "delta_seconds",
)

SHARED_CAUSAL_TEMPORAL_EVENT_EDGE_DIRECTION = (
    "past_to_present_only"
)

SHARED_CAUSAL_TEMPORAL_EVENT_REVERSE_EDGES_ALLOWED = False

SHARED_CAUSAL_TEMPORAL_EVENT_TIE_BREAKER = (
    "source_click_id"
)

SHARED_CAUSAL_TEMPORAL_EVENT_EDGE_ROOT = (
    SHARED_TEMPORAL_TOPOLOGY_ROOT
    / "edges"
    / "temporal_event"
)

# --------------------------------------------------------------------------
# Registered 00C directory structure
# --------------------------------------------------------------------------

SHARED_TEMPORAL_TOPOLOGY_DIRECTORY_NAMES = (
    "nodes",
    "edges",
    "manifests",
    "checksums",
    "certification",
    "validation_reports",
    "checkpoints",
    "logs",
    "temporary",
)

# --------------------------------------------------------------------------
# Existing/core 00C artifacts — preserved for provenance/backward compatibility
# --------------------------------------------------------------------------

SHARED_TEMPORAL_TOPOLOGY_CORE_CONTRACT_FILENAME = (
    "topology_contract.json"
)

SHARED_TEMPORAL_TOPOLOGY_CORE_CERTIFICATION_FILENAME = (
    "final_certification.json"
)

# --------------------------------------------------------------------------
# FINAL physically-certified causal-temporal artifacts
#
# IMPORTANT:
# These names match the files actually produced and certified by the successful
# final 00C execution. "Causal" remains in the semantic/display contract, but
# the physical artifact filenames are not renamed after certification.
# --------------------------------------------------------------------------

SHARED_TEMPORAL_TOPOLOGY_FINAL_CONTRACT_FILENAME = (
    "00C_FINAL_TEMPORAL_TOPOLOGY_CONTRACT.json"
)

SHARED_TEMPORAL_TOPOLOGY_FINAL_CERTIFICATION_FILENAME = (
    "00C_FINAL_TEMPORAL_TOPOLOGY_CERTIFICATION.json"
)

SHARED_TEMPORAL_TOPOLOGY_FINAL_VALIDATION_FILENAME = (
    "00C_FINAL_TEMPORAL_TOPOLOGY_VALIDATION.json"
)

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

# Temporal 00C source authority: this branch is built from the complete
# registered training population. No 3to1 / 10to1 / 30to1 membership
# participates in temporal-topology construction.
SHARED_TEMPORAL_TOPOLOGY_SOURCE_PATH = REGISTERED_SOURCE_TRAIN_PATH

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
#
# Adapter names identify genuinely different prepared model-input structures.
#
# Sampling authority remains centralized in 00B. No adapter is permitted to
# generate an independent sample or redefine source_click_id membership.
#
# Two distinct graph-topology policies are registered.
#
# tabular_adapter
#     Shared prepared tabular inputs consumed by:
#         - ML
#         - MLP
#
# graph_adapter
#     Conventional relation-aware graph inputs consumed by:
#         - HGAT
#         - RAGFormer
#         - RAGFormer_Contrastive
#
#     Topology policy:
#         ratio-specific entity-aware sampled topology
#
#     Sampling controls BOTH:
#         - training supervision
#         - physical relation-aware topology
#
# temporal_graph_adapter
#     Dedicated temporal graph inputs consumed by:
#         - Temporal_HGAT
#
#     Topology policy:
#         one fixed full-registered-training temporal topology
#
#     Sampling controls supervision only.
#
# No adapter may redefine 00B membership.
# =============================================================================

SUPPORTED_MODEL_ADAPTERS = (
    "tabular_adapter",
    "graph_adapter",
    "temporal_graph_adapter",
)


PREPARED_MODEL_INPUT_ROOT = (
    DATA_DIR
    / "prepared_model_inputs"
)


MODEL_ADAPTER_ROOTS = {
    "tabular_adapter": (
        PREPARED_MODEL_INPUT_ROOT
        / "tabular_adapter"
    ),

    "graph_adapter": (
        PREPARED_MODEL_INPUT_ROOT
        / "graph_adapter"
    ),

    "temporal_graph_adapter": (
        PREPARED_MODEL_INPUT_ROOT
        / "02_temporal_relation_aware_graph_adapter"
    ),
}


# Conventional relation-aware topology consumes the registered graph_adapter.
# MODEL_ADAPTER_ROOTS remains the single physical adapter-root authority.
RELATION_AWARE_TOPOLOGY_ADAPTER_ROOT = (
    MODEL_ADAPTER_ROOTS[
        RELATION_AWARE_TOPOLOGY_ADAPTER_NAME
    ]
)


MODEL_ADAPTER_MODEL_FAMILIES = {
    "tabular_adapter": (
        "ML",
        "MLP",
    ),

    "graph_adapter": (
        "HGAT",
        "RAGFormer",
        "RAGFormer_Contrastive",
    ),

    "temporal_graph_adapter": (
        "Temporal_HGAT",
    ),
}


# =============================================================================
# MODEL REPRESENTATION -> REPRESENTATION STAGE
# =============================================================================
#
# MODEL_REPRESENTATIONS is defined once in the Representation Layer Contracts
# section near the top of the registry. Do not redeclare it here.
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
# TABULAR ADAPTER REPRESENTATION DIRECTORY CONTRACT
# =============================================================================
#
# ML and MLP consume the SAME certified Stage-02 tabular population.
# Model-specific transformations such as scaling, categorical declaration,
# tensor conversion, batching, and optimisation belong downstream.
#
# All six model-facing representations become peer Stage-02 outputs under
# the shared tabular_adapter.
# =============================================================================

TABULAR_ADAPTER_REPRESENTATION_DIRECTORY_MAP = {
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


TABULAR_ADAPTER_DIRECTORY_NAMES = (
    "training",
    "evaluation",
    "manifests",
    "checksums",
    "certification",
    "validation_reports",
    "temporary",
)


TABULAR_ADAPTER_DATASET_FILENAMES = {
    "training":
        "prepared_train.parquet",

    "membership":
        "membership.parquet",

    "validation":
        "prepared_validation.parquet",

    "test":
        "prepared_test.parquet",

    "debug_validation":
        "prepared_debug_validation.parquet",
}


# =============================================================================
# TABULAR ADAPTER PATH API
# =============================================================================

def get_tabular_adapter_root(
    representation: str,
) -> Path:
    """
    Return the authoritative shared tabular-adapter root for one
    model-facing representation.

    The returned population is shared by ML and MLP.

    Example
    -------
    simple_features ->
        data/prepared_model_inputs/
        tabular_adapter/
        02_simple_features
    """

    if representation not in MODEL_REPRESENTATIONS:
        raise KeyError(
            f"Unsupported model representation: {representation!r}. "
            f"Available: {MODEL_REPRESENTATIONS}"
        )

    return (
        MODEL_ADAPTER_ROOTS["tabular_adapter"]
        / TABULAR_ADAPTER_REPRESENTATION_DIRECTORY_MAP[
            representation
        ]
    )


def get_tabular_adapter_directories(
    representation: str,
) -> dict[str, Path]:
    """
    Return all registered directories for one tabular representation.
    """

    root = get_tabular_adapter_root(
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


def get_tabular_training_input(
    representation: str,
    ratio: str,
) -> Path:
    """
    Resolve one ratio-specific prepared tabular training dataset.

    Physical contract
    -----------------
    tabular_adapter/
        02_<representation>/
            training/
                <ratio>/
                    prepared_train.parquet
                    membership.parquet
    """

    validate_choice(
        ratio,
        RATIOS,
        "ratio",
    )

    return (
        get_tabular_adapter_root(representation)
        / "training"
        / ratio
        / TABULAR_ADAPTER_DATASET_FILENAMES[
            "training"
        ]
    )


def get_tabular_training_membership(
    representation: str,
    ratio: str,
) -> Path:
    """
    Return the Stage-02 membership evidence stored beside a prepared
    tabular training dataset.

    This is a materialised copy/reference population, not a new sample.
    """

    validate_choice(
        ratio,
        RATIOS,
        "ratio",
    )

    return (
        get_tabular_adapter_root(representation)
        / "training"
        / ratio
        / TABULAR_ADAPTER_DATASET_FILENAMES[
            "membership"
        ]
    )


def get_tabular_validation_input(
    representation: str,
) -> Path:
    """Return the full natural validation tabular dataset."""

    return (
        get_tabular_adapter_root(representation)
        / "evaluation"
        / "validation"
        / TABULAR_ADAPTER_DATASET_FILENAMES[
            "validation"
        ]
    )


def get_tabular_validation_membership(
    representation: str,
) -> Path:
    """Return validation source_click_id membership evidence."""

    return (
        get_tabular_adapter_root(representation)
        / "evaluation"
        / "validation"
        / TABULAR_ADAPTER_DATASET_FILENAMES[
            "membership"
        ]
    )


def get_tabular_test_input(
    representation: str,
) -> Path:
    """Return the full natural test tabular dataset."""

    return (
        get_tabular_adapter_root(representation)
        / "evaluation"
        / "test"
        / TABULAR_ADAPTER_DATASET_FILENAMES[
            "test"
        ]
    )


def get_tabular_test_membership(
    representation: str,
) -> Path:
    """Return test source_click_id membership evidence."""

    return (
        get_tabular_adapter_root(representation)
        / "evaluation"
        / "test"
        / TABULAR_ADAPTER_DATASET_FILENAMES[
            "membership"
        ]
    )


def get_tabular_debug_validation_input(
    representation: str,
) -> Path:
    """Return the optional certified debug-validation tabular dataset."""

    return (
        get_tabular_adapter_root(representation)
        / "evaluation"
        / "debug_validation"
        / TABULAR_ADAPTER_DATASET_FILENAMES[
            "debug_validation"
        ]
    )


def get_tabular_adapter_certification(
    representation: str,
) -> Path:
    """Return the final shared tabular-adapter certification path."""

    return (
        get_tabular_adapter_root(representation)
        / "certification"
        / "final_certification.json"
    )


def get_tabular_adapter_manifest(
    representation: str,
) -> Path:
    """Return the shared tabular-adapter manifest path."""

    return (
        get_tabular_adapter_root(representation)
        / "manifests"
        / "manifest.json"
    )


def get_tabular_feature_contract(
    representation: str,
) -> Path:
    """Return the shared tabular feature contract."""

    return (
        get_tabular_adapter_root(representation)
        / "manifests"
        / "feature_contract.json"
    )


def get_tabular_population_contract(
    representation: str,
) -> Path:
    """Return the shared tabular population contract."""

    return (
        get_tabular_adapter_root(representation)
        / "manifests"
        / "population_contract.json"
    )


def create_tabular_adapter_directories() -> None:
    """
    Create the shared tabular-adapter directory tree for all six
    representations.

    This creates directories only. It does not sample, copy, transform,
    or train.
    """

    for representation in MODEL_REPRESENTATIONS:
        directories = (
            get_tabular_adapter_directories(
                representation
            )
        )

        for path in directories.values():
            Path(path).mkdir(
                parents=True,
                exist_ok=True,
            )

        for ratio in RATIOS:
            get_tabular_training_input(
                representation,
                ratio,
            ).parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        for path in (
            get_tabular_validation_input(
                representation
            ),
            get_tabular_test_input(
                representation
            ),
            get_tabular_debug_validation_input(
                representation
            ),
        ):
            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )


# =============================================================================
# RELATION-AWARE GRAPH ADAPTER CONTRACT
# =============================================================================
#
# Consumed by:
#     - HGAT
#     - RAGFormer
#     - RAGFormer_Contrastive
#
# Topology authority:
#     00C_shared_graph_topology/training_profiles/<ratio>/shared
#
# Membership authority:
#     00B_entity_aware_sampling/memberships/<ratio>/train_membership.parquet
#
# The adapter is an alignment/materialization layer. It must not:
#     - resample
#     - redefine source_click_id membership
#     - substitute the temporal topology
#     - construct a full-training topology for conventional HGAT/RAGFormer
# =============================================================================

GRAPH_ADAPTER_NAME = (
    "graph_adapter"
)

GRAPH_ADAPTER_ROOT = (
    MODEL_ADAPTER_ROOTS[
        GRAPH_ADAPTER_NAME
    ]
)

GRAPH_ADAPTER_RATIOS = tuple(
    RELATION_AWARE_TOPOLOGY_RATIOS
)

GRAPH_ADAPTER_REPRESENTATIONS = tuple(
    MODEL_REPRESENTATIONS
)

GRAPH_ADAPTER_REPRESENTATION_DIRECTORY_MAP = {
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

GRAPH_ADAPTER_EVALUATION_SPLITS = (
    "validation",
    "test",
)

GRAPH_ADAPTER_CONTRACT_FILENAME = (
    "graph_adapter_contract.json"
)


# =============================================================================
# RELATION-AWARE GRAPH ADAPTER PATH API
# =============================================================================

def get_graph_adapter_root() -> Path:
    """Return the authoritative conventional graph-adapter root."""
    return Path(
        GRAPH_ADAPTER_ROOT
    )


def get_graph_adapter_representation_root(
    representation: str,
) -> Path:
    """Return the graph-adapter root for one model representation."""

    validate_choice(
        representation,
        GRAPH_ADAPTER_REPRESENTATIONS,
        "graph adapter representation",
    )

    return (
        get_graph_adapter_root()
        / GRAPH_ADAPTER_REPRESENTATION_DIRECTORY_MAP[
            representation
        ]
    )


def get_graph_adapter_training_root(
    representation: str,
    ratio: str,
) -> Path:
    """Return one ratio-specific relation-aware graph-adapter training root."""

    validate_choice(
        ratio,
        GRAPH_ADAPTER_RATIOS,
        "graph adapter ratio",
    )

    return (
        get_graph_adapter_representation_root(
            representation
        )
        / "training"
        / ratio
    )


def get_graph_adapter_training_contract_path(
    representation: str,
    ratio: str,
) -> Path:
    """Return one ratio-specific relation-aware graph-adapter contract."""

    return (
        get_graph_adapter_training_root(
            representation=representation,
            ratio=ratio,
        )
        / GRAPH_ADAPTER_CONTRACT_FILENAME
    )


def get_graph_adapter_evaluation_root(
    representation: str,
    split: str,
) -> Path:
    """Return a natural validation/test relation-aware graph-adapter root."""

    validate_choice(
        split,
        GRAPH_ADAPTER_EVALUATION_SPLITS,
        "graph adapter evaluation split",
    )

    return (
        get_graph_adapter_representation_root(
            representation
        )
        / "evaluation"
        / split
    )


def get_graph_adapter_evaluation_contract_path(
    representation: str,
    split: str,
) -> Path:
    """Return a natural validation/test graph-adapter contract path."""

    return (
        get_graph_adapter_evaluation_root(
            representation=representation,
            split=split,
        )
        / GRAPH_ADAPTER_CONTRACT_FILENAME
    )


# =============================================================================
# TEMPORAL RELATION-AWARE GRAPH ADAPTER CONTRACT
# =============================================================================
#
# Physical namespace
# ------------------
#
# data/
#     prepared_model_inputs/
#         02_temporal_relation_aware_graph_adapter/
#
#             02_simple_features/
#                 training/
#                     3to1/
#                     10to1/
#                     30to1/
#                 evaluation/
#                     validation/
#                     test/
#                 audits/
#                 manifests/
#                 certification/
#
#             02_unsupervised_entity_embeddings/
#                 training/
#                     3to1/
#                     10to1/
#                     30to1/
#                 evaluation/
#                     validation/
#                     test/
#                 audits/
#                 manifests/
#                 certification/
#
#             02_engineered_features/
#                 training/
#                     3to1/
#                     10to1/
#                     30to1/
#                 evaluation/
#                     validation/
#                     test/
#                 audits/
#                 manifests/
#                 certification/
#
#             _master/
#                 audits/
#                 manifests/
#                 certification/
#                 summaries/
#
# This Stage-02T adapter is a contract/alignment layer only.
#
# It consumes:
#     - authoritative tabular_adapter prepared representations
#     - certified 00C_shared_full_training_temporal_topology
#     - frozen static entity/time node maps where required
#
# It does NOT:
#     - rebuild temporal topology
#     - copy temporal topology
#     - perform graph-specific resampling
#     - redefine train/validation/test membership
#     - materialize duplicate tabular datasets
#
# Training contracts are ratio-specific.
# Validation and test contracts are ratio-independent because the natural
# evaluation populations are shared across all training ratios.
# =============================================================================

TEMPORAL_RELATION_AWARE_GRAPH_ADAPTER_NAME = (
    "02_temporal_relation_aware_graph_adapter"
)


TEMPORAL_RELATION_AWARE_GRAPH_ADAPTER_ROOT = (
    MODEL_ADAPTER_ROOTS[
        "temporal_graph_adapter"
    ]
)


TEMPORAL_GRAPH_ADAPTER_PROFILE = (
    "full"
)


TEMPORAL_GRAPH_ADAPTER_RATIOS = (
    "3to1",
    "10to1",
    "30to1",
)


TEMPORAL_GRAPH_ADAPTER_REPRESENTATIONS = (
    "simple_features",
    "unsupervised_entity_embeddings",
    "engineered_features",
)


TEMPORAL_GRAPH_ADAPTER_REPRESENTATION_DIRECTORY_MAP = {
    "simple_features":
        "02_simple_features",

    "unsupervised_entity_embeddings":
        "02_unsupervised_entity_embeddings",

    "engineered_features":
        "02_engineered_features",
}


TEMPORAL_GRAPH_ADAPTER_REPRESENTATION_DIRECTORY_NAMES = (
    "training",
    "evaluation",
    "audits",
    "manifests",
    "certification",
)


TEMPORAL_GRAPH_ADAPTER_EVALUATION_SPLITS = (
    "validation",
    "test",
)


TEMPORAL_GRAPH_TRAINING_CONTRACT_FILENAME_TEMPLATE = (
    "02T_{representation}_{ratio}_training_"
    "temporal_graph_contract.json"
)


TEMPORAL_GRAPH_EVALUATION_CONTRACT_FILENAME_TEMPLATE = (
    "02T_{representation}_{split}_"
    "temporal_graph_contract.json"
)


TEMPORAL_GRAPH_ADAPTER_REPRESENTATION_MANIFEST_FILENAME_TEMPLATE = (
    "02T_{representation}_temporal_graph_adapter_MANIFEST.json"
)


TEMPORAL_GRAPH_ADAPTER_REPRESENTATION_CERTIFICATION_FILENAME_TEMPLATE = (
    "02T_{representation}_temporal_graph_adapter_CERTIFICATION.json"
)


TEMPORAL_GRAPH_ADAPTER_MASTER_CERTIFICATION_FILENAME = (
    "02T_temporal_graph_adapter_MASTER_CERTIFICATION.json"
)


TEMPORAL_GRAPH_ADAPTER_MASTER_SUMMARY_FILENAME = (
    "02T_temporal_graph_adapter_summary.csv"
)

# =============================================================================
# SHARED FULL-TRAINING CAUSAL TEMPORAL TOPOLOGY PATH API
# =============================================================================

def get_shared_temporal_topology_root() -> Path:
    """
    Return the authoritative physical 00C root.

    This legacy helper name is intentionally preserved so existing notebooks
    continue to resolve the same shared topology directory.
    """
    return Path(
        SHARED_TEMPORAL_TOPOLOGY_ROOT
    )


def get_shared_temporal_topology_display_name() -> str:
    """Return the final human-readable 00C topology name."""
    return str(
        SHARED_TEMPORAL_TOPOLOGY_DISPLAY_NAME
    )


def get_shared_temporal_topology_source_path() -> Path:
    """Return the complete registered TRAIN source consumed by 00C."""
    return Path(
        SHARED_TEMPORAL_TOPOLOGY_SOURCE_PATH
    )


def get_shared_temporal_topology_variant() -> str:
    """Return the final registered 00C topology variant."""
    return str(
        SHARED_TEMPORAL_TOPOLOGY_VARIANT
    )


def get_shared_temporal_topology_directory(
    directory: str,
) -> Path:
    """Resolve a registered 00C subdirectory."""
    validate_choice(
        directory,
        SHARED_TEMPORAL_TOPOLOGY_DIRECTORY_NAMES,
        "shared causal temporal topology directory",
    )

    return (
        get_shared_temporal_topology_root()
        / directory
    )


# --------------------------------------------------------------------------
# Existing/core artifact helpers — retained for provenance and compatibility.
# --------------------------------------------------------------------------
def get_shared_temporal_topology_manifest_path() -> Path:
    return (
        get_shared_temporal_topology_directory(
            "manifests"
        )
        / "manifest.json"
    )


def get_shared_temporal_topology_contract_path() -> Path:
    """
    Return the original/core 00C contract.

    Existing Stage-02 notebooks may still use this helper for provenance.
    Final Temporal HGAT code should use
    get_shared_temporal_topology_final_contract_path().
    """
    return (
        get_shared_temporal_topology_directory(
            "manifests"
        )
        / SHARED_TEMPORAL_TOPOLOGY_CORE_CONTRACT_FILENAME
    )


def get_shared_temporal_topology_checkpoint_path() -> Path:
    return (
        get_shared_temporal_topology_directory(
            "checkpoints"
        )
        / "build_state.json"
    )


def get_shared_temporal_topology_certification_path() -> Path:
    """
    Return the original/core 00C certification.

    Preserved so previously certified Stage-02 assets remain traceable.
    """
    return (
        get_shared_temporal_topology_directory(
            "certification"
        )
        / SHARED_TEMPORAL_TOPOLOGY_CORE_CERTIFICATION_FILENAME
    )


def get_shared_temporal_topology_validation_report_path() -> Path:
    return (
        get_shared_temporal_topology_directory(
            "validation_reports"
        )
        / "topology_validation.json"
    )


# --------------------------------------------------------------------------
# Final causal temporal-event edge helpers.
# --------------------------------------------------------------------------

def get_shared_causal_temporal_event_edge_root() -> Path:
    """Return the final causal temporal-event edge root."""
    return Path(
        SHARED_CAUSAL_TEMPORAL_EVENT_EDGE_ROOT
    )


def get_shared_causal_temporal_event_relation_root(
    relation: str,
) -> Path:
    """Return one causal temporal-event relation directory."""
    validate_choice(
        relation,
        SHARED_CAUSAL_TEMPORAL_EVENT_RELATIONS,
        "causal temporal event relation",
    )

    return (
        get_shared_causal_temporal_event_edge_root()
        / relation
    )


def get_shared_causal_temporal_event_relations() -> tuple[str, ...]:
    """Return the ordered causal temporal-event relation contract."""
    return tuple(
        SHARED_CAUSAL_TEMPORAL_EVENT_RELATIONS
    )


def get_shared_causal_temporal_event_sequence_keys() -> dict[str, tuple[str, ...]]:
    """Return a defensive copy of causal sequence-key definitions."""
    return {
        relation: tuple(
            columns
        )
        for (
            relation,
            columns,
        )
        in SHARED_CAUSAL_TEMPORAL_EVENT_SEQUENCE_KEYS.items()
    }


# --------------------------------------------------------------------------
# FINAL authoritative causal-temporal artifact helpers.
# --------------------------------------------------------------------------

def get_shared_temporal_topology_final_contract_path() -> Path:
    """Return the final physically-certified 00C causal-temporal contract."""
    return (
        get_shared_temporal_topology_directory(
            "manifests"
        )
        / SHARED_TEMPORAL_TOPOLOGY_FINAL_CONTRACT_FILENAME
    )


def get_shared_temporal_topology_final_certification_path() -> Path:
    """Return the final physically-certified 00C causal-temporal certification."""
    return (
        get_shared_temporal_topology_directory(
            "certification"
        )
        / SHARED_TEMPORAL_TOPOLOGY_FINAL_CERTIFICATION_FILENAME
    )


def get_shared_temporal_topology_final_validation_report_path() -> Path:
    """Return the final 00C causal-temporal validation report."""
    return (
        get_shared_temporal_topology_directory(
            "validation_reports"
        )
        / SHARED_TEMPORAL_TOPOLOGY_FINAL_VALIDATION_FILENAME
    )


def create_shared_temporal_topology_directories() -> None:
    """
    Create registered 00C directories only.

    This helper never constructs graph data.
    """
    for directory in (
        SHARED_TEMPORAL_TOPOLOGY_DIRECTORY_NAMES
    ):
        get_shared_temporal_topology_directory(
            directory
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

    get_shared_causal_temporal_event_edge_root().mkdir(
        parents=True,
        exist_ok=True,
    )


# Compatibility aliases: both resolve to the SAME final shared 00C asset.
def get_temporal_relation_aware_topology_root() -> Path:
    return get_shared_temporal_topology_root()


def get_temporal_relation_aware_topology_variant() -> str:
    return get_shared_temporal_topology_variant()


# =============================================================================
# TEMPORAL GRAPH ADAPTER PATH API
# =============================================================================

def get_temporal_graph_adapter_root() -> Path:
    """
    Return the authoritative Stage-02T temporal graph-adapter root.
    """

    return Path(
        TEMPORAL_RELATION_AWARE_GRAPH_ADAPTER_ROOT
    )


def get_temporal_graph_adapter_representation_root(
    representation: str,
) -> Path:
    """
    Return the Stage-02T root for one model-facing representation.
    """

    validate_choice(
        representation,
        TEMPORAL_GRAPH_ADAPTER_REPRESENTATIONS,
        "temporal graph representation",
    )

    directory_name = (
        TEMPORAL_GRAPH_ADAPTER_REPRESENTATION_DIRECTORY_MAP[
            representation
        ]
    )

    return (
        get_temporal_graph_adapter_root()
        / directory_name
    )


def get_temporal_graph_adapter_representation_directories(
    representation: str,
) -> dict[str, Path]:
    """
    Return all registered representation-level Stage-02T directories.
    """

    root = (
        get_temporal_graph_adapter_representation_root(
            representation
        )
    )

    return {
        "root":
            root,

        "training":
            root / "training",

        "evaluation":
            root / "evaluation",

        "audits":
            root / "audits",

        "manifests":
            root / "manifests",

        "certification":
            root / "certification",
    }


def get_temporal_graph_adapter_training_root(
    representation: str,
    ratio: str,
) -> Path:
    """
    Return the ratio-specific Stage-02T training root.
    """

    validate_choice(
        ratio,
        TEMPORAL_GRAPH_ADAPTER_RATIOS,
        "temporal graph ratio",
    )

    return (
        get_temporal_graph_adapter_representation_root(
            representation
        )
        / "training"
        / ratio
    )


def get_temporal_graph_adapter_evaluation_root(
    representation: str,
    split: str,
) -> Path:
    """
    Return the ratio-independent Stage-02T evaluation root.
    """

    validate_choice(
        split,
        TEMPORAL_GRAPH_ADAPTER_EVALUATION_SPLITS,
        "temporal graph evaluation split",
    )

    return (
        get_temporal_graph_adapter_representation_root(
            representation
        )
        / "evaluation"
        / split
    )


def get_temporal_graph_training_contract_path(
    representation: str,
    ratio: str,
) -> Path:
    """
    Return one ratio-specific training temporal graph contract.
    """

    validate_choice(
        representation,
        TEMPORAL_GRAPH_ADAPTER_REPRESENTATIONS,
        "temporal graph representation",
    )

    validate_choice(
        ratio,
        TEMPORAL_GRAPH_ADAPTER_RATIOS,
        "temporal graph ratio",
    )

    filename = (
        TEMPORAL_GRAPH_TRAINING_CONTRACT_FILENAME_TEMPLATE.format(
            representation=representation,
            ratio=ratio,
        )
    )

    return (
        get_temporal_graph_adapter_training_root(
            representation=representation,
            ratio=ratio,
        )
        / filename
    )


def get_temporal_graph_evaluation_contract_path(
    representation: str,
    split: str,
) -> Path:
    """
    Return one ratio-independent validation or test temporal graph contract.
    """

    validate_choice(
        representation,
        TEMPORAL_GRAPH_ADAPTER_REPRESENTATIONS,
        "temporal graph representation",
    )

    validate_choice(
        split,
        TEMPORAL_GRAPH_ADAPTER_EVALUATION_SPLITS,
        "temporal graph evaluation split",
    )

    filename = (
        TEMPORAL_GRAPH_EVALUATION_CONTRACT_FILENAME_TEMPLATE.format(
            representation=representation,
            split=split,
        )
    )

    return (
        get_temporal_graph_adapter_evaluation_root(
            representation=representation,
            split=split,
        )
        / filename
    )


def get_temporal_graph_adapter_representation_audit_root(
    representation: str,
) -> Path:
    """
    Return the representation-level Stage-02T audit directory.
    """

    return (
        get_temporal_graph_adapter_representation_root(
            representation
        )
        / "audits"
    )


def get_temporal_graph_adapter_audit_path(
    representation: str,
    audit_name: str,
) -> Path:
    """
    Return a named representation-level Stage-02T audit artifact.
    """

    validate_choice(
        representation,
        TEMPORAL_GRAPH_ADAPTER_REPRESENTATIONS,
        "temporal graph representation",
    )

    if not isinstance(
        audit_name,
        str,
    ) or not audit_name.strip():
        raise ValueError(
            "audit_name must be a non-empty string."
        )

    return (
        get_temporal_graph_adapter_representation_audit_root(
            representation
        )
        / audit_name
    )


def get_temporal_graph_adapter_representation_manifest_root(
    representation: str,
) -> Path:
    """
    Return the representation-level Stage-02T manifest directory.
    """

    return (
        get_temporal_graph_adapter_representation_root(
            representation
        )
        / "manifests"
    )


def get_temporal_graph_adapter_manifest_path(
    representation: str,
) -> Path:
    """
    Return the representation-level Stage-02T manifest path.
    """

    validate_choice(
        representation,
        TEMPORAL_GRAPH_ADAPTER_REPRESENTATIONS,
        "temporal graph representation",
    )

    filename = (
        TEMPORAL_GRAPH_ADAPTER_REPRESENTATION_MANIFEST_FILENAME_TEMPLATE.format(
            representation=representation,
        )
    )

    return (
        get_temporal_graph_adapter_representation_manifest_root(
            representation
        )
        / filename
    )


def get_temporal_graph_adapter_representation_certification_root(
    representation: str,
) -> Path:
    """
    Return the representation-level Stage-02T certification directory.
    """

    return (
        get_temporal_graph_adapter_representation_root(
            representation
        )
        / "certification"
    )


def get_temporal_graph_adapter_certification_path(
    representation: str,
) -> Path:
    """
    Return the representation-level Stage-02T certification path.
    """

    validate_choice(
        representation,
        TEMPORAL_GRAPH_ADAPTER_REPRESENTATIONS,
        "temporal graph representation",
    )

    filename = (
        TEMPORAL_GRAPH_ADAPTER_REPRESENTATION_CERTIFICATION_FILENAME_TEMPLATE.format(
            representation=representation,
        )
    )

    return (
        get_temporal_graph_adapter_representation_certification_root(
            representation
        )
        / filename
    )


def get_temporal_graph_adapter_master_root() -> Path:
    """
    Return the Stage-02T cross-representation master root.
    """

    return (
        get_temporal_graph_adapter_root()
        / "_master"
    )


def get_temporal_graph_adapter_master_audit_root() -> Path:
    """
    Return the Stage-02T master audit directory.
    """

    return (
        get_temporal_graph_adapter_master_root()
        / "audits"
    )


def get_temporal_graph_adapter_master_manifest_root() -> Path:
    """
    Return the Stage-02T master manifest directory.
    """

    return (
        get_temporal_graph_adapter_master_root()
        / "manifests"
    )


def get_temporal_graph_adapter_master_certification_root() -> Path:
    """
    Return the Stage-02T master certification directory.
    """

    return (
        get_temporal_graph_adapter_master_root()
        / "certification"
    )


def get_temporal_graph_adapter_master_summary_root() -> Path:
    """
    Return the Stage-02T master summary directory.
    """

    return (
        get_temporal_graph_adapter_master_root()
        / "summaries"
    )


def get_temporal_graph_adapter_master_certification_path() -> Path:
    """
    Return the Stage-02T master certification path.
    """

    return (
        get_temporal_graph_adapter_master_certification_root()
        / TEMPORAL_GRAPH_ADAPTER_MASTER_CERTIFICATION_FILENAME
    )


def get_temporal_graph_adapter_master_summary_path() -> Path:
    """
    Return the Stage-02T master summary path.
    """

    return (
        get_temporal_graph_adapter_master_summary_root()
        / TEMPORAL_GRAPH_ADAPTER_MASTER_SUMMARY_FILENAME
    )


# =============================================================================
# TEMPORAL GRAPH ADAPTER DIRECTORY CREATION
# =============================================================================

def create_temporal_graph_adapter_directories() -> None:
    """
    Create the registered representation-first Stage-02T directory tree.

    Directory creation only.

    This function does NOT:
        - rebuild topology
        - copy topology
        - resample data
        - materialize duplicate prepared datasets
        - train a model
    """

    for representation in TEMPORAL_GRAPH_ADAPTER_REPRESENTATIONS:

        directories = (
            get_temporal_graph_adapter_representation_directories(
                representation
            )
        )

        for path in directories.values():
            Path(path).mkdir(
                parents=True,
                exist_ok=True,
            )

        for ratio in TEMPORAL_GRAPH_ADAPTER_RATIOS:
            get_temporal_graph_adapter_training_root(
                representation=representation,
                ratio=ratio,
            ).mkdir(
                parents=True,
                exist_ok=True,
            )

        for split in TEMPORAL_GRAPH_ADAPTER_EVALUATION_SPLITS:
            get_temporal_graph_adapter_evaluation_root(
                representation=representation,
                split=split,
            ).mkdir(
                parents=True,
                exist_ok=True,
            )

    for path in (
        get_temporal_graph_adapter_master_root(),
        get_temporal_graph_adapter_master_audit_root(),
        get_temporal_graph_adapter_master_manifest_root(),
        get_temporal_graph_adapter_master_certification_root(),
        get_temporal_graph_adapter_master_summary_root(),
    ):
        Path(path).mkdir(
            parents=True,
            exist_ok=True,
        )


# =============================================================================
# GRAPH TOPOLOGY / ADAPTER AUTHORITY SAFETY CONTRACT
# =============================================================================
#
# These hard gates prevent conventional relation-aware graph infrastructure
# from aliasing the full-training temporal branch.
# =============================================================================

if (
    RELATION_AWARE_TOPOLOGY_ROOT.resolve()
    == SHARED_TEMPORAL_TOPOLOGY_ROOT.resolve()
):
    raise RuntimeError(
        "Registry topology collision: relation-aware and temporal "
        "topology roots must be physically distinct."
    )


if (
    GRAPH_ADAPTER_ROOT.resolve()
    == TEMPORAL_RELATION_AWARE_GRAPH_ADAPTER_ROOT.resolve()
):
    raise RuntimeError(
        "Registry adapter collision: graph_adapter and "
        "temporal_graph_adapter must be physically distinct."
    )


if RELATION_AWARE_TOPOLOGY_IS_SAMPLING_INDEPENDENT is not False:
    raise RuntimeError(
        "Relation-aware topology must remain ratio-specific and "
        "sampling-dependent."
    )


if SHARED_TEMPORAL_TOPOLOGY_IS_SAMPLING_INDEPENDENT is not True:
    raise RuntimeError(
        "Temporal topology must remain full-training and "
        "sampling-independent."
    )


if (
    RELATION_AWARE_TOPOLOGY_SAMPLING_ROLE
    != "topology_and_supervision"
):
    raise RuntimeError(
        "Relation-aware sampling-role contract mismatch."
    )


# TEMPORAL_HGAT_SAMPLING_ROLE is defined later with the Temporal HGAT input
# policy. A matching hard gate is applied in the downstream self-audit section.


# =============================================================================
# MODEL ADAPTER CONTRACT SELF-AUDIT
# =============================================================================

_EXPECTED_MODEL_REPRESENTATIONS = {
    "simple_features",
    "unsupervised_entity_embeddings",
    "engineered_features",
    "Best_15MLP_features",
    "engineered_best_15ML_features_with_unsupervised_embeddings",
    "engineered_best_15MLP_features_with_unsupervised_embeddings",
}


_EXPECTED_MODEL_ADAPTERS = {
    "tabular_adapter",
    "graph_adapter",
    "temporal_graph_adapter",
}


_EXPECTED_TABULAR_MODEL_FAMILIES = {
    "ML",
    "MLP",
}


_EXPECTED_GRAPH_MODEL_FAMILIES = {
    "HGAT",
    "RAGFormer",
    "RAGFormer_Contrastive",
}


_EXPECTED_TEMPORAL_GRAPH_MODEL_FAMILIES = {
    "Temporal_HGAT",
}


_EXPECTED_RELATION_AWARE_TOPOLOGY_MODEL_FAMILIES = {
    "HGAT",
    "RAGFormer",
    "RAGFormer_Contrastive",
}


if set(
    GRAPH_ADAPTER_REPRESENTATIONS
) != set(
    MODEL_REPRESENTATIONS
):
    raise RuntimeError(
        "graph_adapter must support all registered model representations."
    )


if set(
    GRAPH_ADAPTER_RATIOS
) != set(
    RATIOS
):
    raise RuntimeError(
        "graph_adapter ratios must match registered training ratios."
    )


if (
    GRAPH_ADAPTER_ROOT
    != MODEL_ADAPTER_ROOTS[
        "graph_adapter"
    ]
):
    raise RuntimeError(
        "Relation-aware graph adapter root contract mismatch."
    )


if set(
    RELATION_AWARE_TOPOLOGY_RATIOS
) != set(
    RATIOS
):
    raise RuntimeError(
        "Relation-aware topology ratios must match registered ratios."
    )


if (
    RELATION_AWARE_TOPOLOGY_ADAPTER_NAME
    != "graph_adapter"
):
    raise RuntimeError(
        "Relation-aware topology must use graph_adapter."
    )


if set(
    RELATION_AWARE_TOPOLOGY_MODEL_FAMILIES
) != _EXPECTED_RELATION_AWARE_TOPOLOGY_MODEL_FAMILIES:
    raise RuntimeError(
        "Relation-aware topology/model-family contract mismatch."
    )


if set(
    RELATION_AWARE_TOPOLOGY_MODEL_FAMILIES
) != set(
    MODEL_ADAPTER_MODEL_FAMILIES[
        "graph_adapter"
    ]
):
    raise RuntimeError(
        "Relation-aware topology and graph_adapter model families diverge."
    )


if set(
    MODEL_REPRESENTATIONS
) != _EXPECTED_MODEL_REPRESENTATIONS:
    raise RuntimeError(
        "MODEL_REPRESENTATIONS contract mismatch."
    )


if set(
    MODEL_REPRESENTATION_STAGE_MAP
) != _EXPECTED_MODEL_REPRESENTATIONS:
    raise RuntimeError(
        "MODEL_REPRESENTATION_STAGE_MAP contract mismatch."
    )


if set(
    SUPPORTED_MODEL_ADAPTERS
) != _EXPECTED_MODEL_ADAPTERS:
    raise RuntimeError(
        "SUPPORTED_MODEL_ADAPTERS contract mismatch."
    )


if set(
    MODEL_ADAPTER_ROOTS
) != _EXPECTED_MODEL_ADAPTERS:
    raise RuntimeError(
        "MODEL_ADAPTER_ROOTS contract mismatch."
    )


if set(
    MODEL_ADAPTER_MODEL_FAMILIES
) != _EXPECTED_MODEL_ADAPTERS:
    raise RuntimeError(
        "MODEL_ADAPTER_MODEL_FAMILIES contract mismatch."
    )


if set(
    MODEL_ADAPTER_MODEL_FAMILIES[
        "tabular_adapter"
    ]
) != _EXPECTED_TABULAR_MODEL_FAMILIES:
    raise RuntimeError(
        "tabular_adapter must serve exactly ML and MLP."
    )


if set(
    MODEL_ADAPTER_MODEL_FAMILIES[
        "graph_adapter"
    ]
) != _EXPECTED_GRAPH_MODEL_FAMILIES:
    raise RuntimeError(
        "graph_adapter model-family contract mismatch."
    )


if set(
    MODEL_ADAPTER_MODEL_FAMILIES[
        "temporal_graph_adapter"
    ]
) != _EXPECTED_TEMPORAL_GRAPH_MODEL_FAMILIES:
    raise RuntimeError(
        "temporal_graph_adapter must serve exactly Temporal_HGAT."
    )


if set(
    TABULAR_ADAPTER_REPRESENTATION_DIRECTORY_MAP
) != _EXPECTED_MODEL_REPRESENTATIONS:
    raise RuntimeError(
        "TABULAR_ADAPTER_REPRESENTATION_DIRECTORY_MAP "
        "contract mismatch."
    )


if len(
    set(
        TABULAR_ADAPTER_REPRESENTATION_DIRECTORY_MAP.values()
    )
) != len(
    MODEL_REPRESENTATIONS
):
    raise RuntimeError(
        "Tabular adapter representation directory names "
        "must be unique."
    )


for representation in MODEL_REPRESENTATIONS:

    directory_name = (
        TABULAR_ADAPTER_REPRESENTATION_DIRECTORY_MAP[
            representation
        ]
    )

    if not directory_name.startswith(
        "02_"
    ):
        raise RuntimeError(
            f"Invalid tabular adapter directory name for "
            f"{representation!r}: {directory_name!r}"
        )


if (
    MODEL_ADAPTER_ROOTS[
        "graph_adapter"
    ]
    == MODEL_ADAPTER_ROOTS[
        "temporal_graph_adapter"
    ]
):
    raise RuntimeError(
        "graph_adapter and temporal_graph_adapter "
        "must have different physical roots."
    )


if (
    TEMPORAL_RELATION_AWARE_GRAPH_ADAPTER_ROOT
    != MODEL_ADAPTER_ROOTS[
        "temporal_graph_adapter"
    ]
):
    raise RuntimeError(
        "Temporal graph adapter root contract mismatch."
    )


if not set(
    TEMPORAL_GRAPH_ADAPTER_REPRESENTATIONS
).issubset(
    set(
        MODEL_REPRESENTATIONS
    )
):
    raise RuntimeError(
        "Temporal graph adapter contains an unsupported "
        "model representation."
    )


if set(
    TEMPORAL_GRAPH_ADAPTER_RATIOS
) != set(
    RATIOS
):
    raise RuntimeError(
        "Temporal graph adapter ratios do not match "
        "the registered experimental ratios."
    )


if set(
    TEMPORAL_GRAPH_ADAPTER_REPRESENTATION_DIRECTORY_MAP
) != set(
    TEMPORAL_GRAPH_ADAPTER_REPRESENTATIONS
):
    raise RuntimeError(
        "Temporal graph adapter representation-directory "
        "map does not match the registered representations."
    )


if len(
    set(
        TEMPORAL_GRAPH_ADAPTER_REPRESENTATION_DIRECTORY_MAP.values()
    )
) != len(
    TEMPORAL_GRAPH_ADAPTER_REPRESENTATIONS
):
    raise RuntimeError(
        "Temporal graph adapter representation directory "
        "names must be unique."
    )


for representation in TEMPORAL_GRAPH_ADAPTER_REPRESENTATIONS:

    directory_name = (
        TEMPORAL_GRAPH_ADAPTER_REPRESENTATION_DIRECTORY_MAP[
            representation
        ]
    )

    if not directory_name.startswith(
        "02_"
    ):
        raise RuntimeError(
            "Invalid temporal graph adapter representation "
            f"directory for {representation!r}: "
            f"{directory_name!r}"
        )


if set(
    TEMPORAL_GRAPH_ADAPTER_EVALUATION_SPLITS
) != {
    "validation",
    "test",
}:
    raise RuntimeError(
        "Temporal graph adapter evaluation splits must be "
        "exactly validation and test."
    )


if not SHARED_TEMPORAL_TOPOLOGY_IS_SAMPLING_INDEPENDENT:
    raise RuntimeError(
        "00C shared temporal topology must be sampling-independent."
    )


if SHARED_TEMPORAL_TOPOLOGY_SOURCE_SPLIT != "train":
    raise RuntimeError(
        "00C shared temporal topology must be built from TRAIN only."
    )


if Path(SHARED_TEMPORAL_TOPOLOGY_SOURCE_PATH) != Path(
    REGISTERED_SOURCE_TRAIN_PATH
):
    raise RuntimeError(
        "00C source must be the authoritative registered training dataset."
    )


if SHARED_TEMPORAL_TOPOLOGY_NODE_ID_COLUMN != SOURCE_ID_COLUMN:
    raise RuntimeError(
        "00C click-node identity must remain source_click_id."
    )


if set(SHARED_TEMPORAL_TOPOLOGY_ENTITY_TYPES) != set(SOURCE_ENTITY_COLUMNS):
    raise RuntimeError(
        "00C entity types must match the registered source entity columns."
    )


if {"day", "day_of_week"}.intersection(
    SHARED_TEMPORAL_TOPOLOGY_TEMPORAL_NODE_TYPES
):
    raise RuntimeError(
        "day and day_of_week are prohibited from the 00C topology contract."
    )


# Final causal-temporal 00C contract checks.
if (
    SHARED_CAUSAL_TEMPORAL_EVENT_EDGE_DIRECTION
    != "past_to_present_only"
):
    raise RuntimeError(
        "00C causal temporal edges must be directed past-to-present only."
    )


if SHARED_CAUSAL_TEMPORAL_EVENT_REVERSE_EDGES_ALLOWED:
    raise RuntimeError(
        "00C final causal temporal contract prohibits reverse temporal edges."
    )


_EXPECTED_CAUSAL_TEMPORAL_EVENT_RELATIONS = {
    "ip_prev",
    "ip_app_prev",
    "ip_device_prev",
    "ip_os_prev",
    "ip_channel_prev",
}

if set(
    SHARED_CAUSAL_TEMPORAL_EVENT_RELATIONS
) != _EXPECTED_CAUSAL_TEMPORAL_EVENT_RELATIONS:
    raise RuntimeError(
        "00C causal temporal relation contract mismatch."
    )


if set(
    SHARED_CAUSAL_TEMPORAL_EVENT_SEQUENCE_KEYS
) != _EXPECTED_CAUSAL_TEMPORAL_EVENT_RELATIONS:
    raise RuntimeError(
        "00C causal temporal sequence-key contract mismatch."
    )


for (
    relation,
    sequence_columns,
) in SHARED_CAUSAL_TEMPORAL_EVENT_SEQUENCE_KEYS.items():

    if not sequence_columns:
        raise RuntimeError(
            f"00C causal relation {relation!r} has no sequence columns."
        )

    if sequence_columns[0] != "ip":
        raise RuntimeError(
            f"00C causal relation {relation!r} must remain IP-centered."
        )

    unknown = (
        set(
            sequence_columns
        )
        - set(
            SOURCE_ENTITY_COLUMNS
        )
    )

    if unknown:
        raise RuntimeError(
            f"00C causal relation {relation!r} contains unknown "
            f"source columns: {sorted(unknown)}"
        )


if (
    SHARED_CAUSAL_TEMPORAL_EVENT_TIE_BREAKER
    != SOURCE_ID_COLUMN
):
    raise RuntimeError(
        "00C causal temporal tie-breaker must remain source_click_id."
    )


if tuple(
    SHARED_CAUSAL_TEMPORAL_EVENT_EDGE_COLUMNS
) != (
    "src_click_id",
    "dst_click_id",
    "delta_seconds",
):
    raise RuntimeError(
        "00C causal temporal edge-schema contract mismatch."
    )


if (
    SHARED_TEMPORAL_TOPOLOGY_FINAL_CONTRACT_FILENAME
    != "00C_FINAL_TEMPORAL_TOPOLOGY_CONTRACT.json"
):
    raise RuntimeError(
        "00C final contract filename does not match the physically certified artifact."
    )


if (
    SHARED_TEMPORAL_TOPOLOGY_FINAL_CERTIFICATION_FILENAME
    != "00C_FINAL_TEMPORAL_TOPOLOGY_CERTIFICATION.json"
):
    raise RuntimeError(
        "00C final certification filename does not match the physically certified artifact."
    )


# =============================================================================
# TEMPORAL HGAT FINAL INPUT POLICY
# =============================================================================
#
# The already-prepared 3to1 / 10to1 / 30to1 populations define supervised
# target clicks only.
#
# The final 00C topology remains fixed across ratios.
#
# Any predecessor/context click participating in Temporal HGAT message passing
# must receive its REAL representation features from an authoritative
# full-population representation asset.
#
# The registry MUST NOT fabricate missing context features and MUST NOT invent
# a physical full-population path where one has not been registered.
# =============================================================================

TEMPORAL_HGAT_SAMPLING_ROLE = (
    "supervision_only"
)


if (
    TEMPORAL_HGAT_SAMPLING_ROLE
    != "supervision_only"
):
    raise RuntimeError(
        "Temporal HGAT sampling role must remain supervision_only."
    )

TEMPORAL_HGAT_TOPOLOGY_ROLE = (
    "fixed_full_registered_training_causal_temporal_context"
)

TEMPORAL_HGAT_CONTEXT_FEATURE_POLICY = (
    "real_full_population_representation_features_required"
)

TEMPORAL_HGAT_FABRICATED_CONTEXT_FEATURES_ALLOWED = False

TEMPORAL_HGAT_REVERSE_TEMPORAL_EDGES_ALLOWED = False


def get_temporal_hgat_sampling_role() -> str:
    return str(
        TEMPORAL_HGAT_SAMPLING_ROLE
    )


def get_temporal_hgat_topology_role() -> str:
    return str(
        TEMPORAL_HGAT_TOPOLOGY_ROLE
    )


def get_temporal_hgat_context_feature_policy() -> str:
    return str(
        TEMPORAL_HGAT_CONTEXT_FEATURE_POLICY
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


def get_source_entity_dtypes() -> dict[str, str]:
    return dict(SOURCE_ENTITY_DTYPES)
    
def create_representation_directories() -> None:
    """
    Create the registered representation-layer directories.

    Representation-layer datasets are full populations.
    Ratio-specific directories are NOT created here.
    """

    for directory_map in (
        REPRESENTATION_DIRECTORY_MAP.values()
    ):

        for path in directory_map.values():

            if isinstance(
                path,
                Path,
            ):
                path.mkdir(
                    parents=True,
                    exist_ok=True,
                )


    for representation in (
        "01A_simple_features",
        "01B_unsupervised_entity_embeddings",
        "01C_engineered_features",
    ):

        # Full training representation.
        get_representation_output_path(
            representation,
            split="training",
        ).parent.mkdir(
            parents=True,
            exist_ok=True,
        )


        # Full evaluation representations.
        for split in (
            "validation",
            "test",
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


# -----------------------------------------------------------------------------
# LEGACY FOUNDATION/SAMPLED-DATASET HELPERS
# -----------------------------------------------------------------------------
# These helpers belong to the older project_spec directory contract and may be
# required by existing 00B/01* notebooks. They are not part of the new
# tabular_adapter API. New ML/MLP code must use get_tabular_* helpers above.
# -----------------------------------------------------------------------------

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

# =============================================================================
# Representation Dataset Output API
# =============================================================================
#
# Representation-layer datasets are FULL datasets.
#
# The 01 representation layer does NOT own 3to1 / 10to1 / 30to1
# sampled populations.
#
# Sampling membership is applied later by the Stage-02 adapters.
#
# Physical contract:
#
#   01A_simple_features/
#       training/
#           train_simple_features.parquet
#       evaluation/
#           validation/
#               validation_simple_features.parquet
#           test/
#               test_simple_features.parquet
#
# The same principle applies to the other full row-level
# representations.
# =============================================================================

def get_representation_output_path(
    representation: str,
    split: str,
) -> Path:
    """
    Return the authoritative FULL row-level representation path.

    Supported splits
    ----------------
    training
    validation
    test
    debug_validation

    Important
    ---------
    Representation outputs are ratio-independent.

    The 3to1 / 10to1 / 30to1 populations belong to
    prepared_model_inputs, not data/representations.
    """

    training_filenames = {

        "01A_simple_features":
            "train_simple_features.parquet",

        "01B_unsupervised_entity_embeddings":
            "train_unsupervised_entity_embeddings.parquet",

        "01C_engineered_features":
            "train_engineered_features.parquet",
    }


    evaluation_filenames = {

        "01A_simple_features": {

            "validation":
                "validation_simple_features.parquet",

            "test":
                "test_simple_features.parquet",

            "debug_validation":
                "debug_validation_simple_features.parquet",
        },


        "01B_unsupervised_entity_embeddings": {

            "validation":
                "validation_unsupervised_entity_embeddings.parquet",

            "test":
                "test_unsupervised_entity_embeddings.parquet",

            "debug_validation":
                "debug_validation_unsupervised_entity_embeddings.parquet",
        },


        "01C_engineered_features": {

            "validation":
                "validation_engineered_features.parquet",

            "test":
                "test_engineered_features.parquet",

            "debug_validation":
                "debug_validation_engineered_features.parquet",
        },
    }


    if representation not in training_filenames:
        raise KeyError(
            f"Unsupported row-level representation: "
            f"{representation!r}. "
            f"Supported values: {tuple(training_filenames)}"
        )


    # -------------------------------------------------------------------------
    # FULL TRAINING REPRESENTATION
    # -------------------------------------------------------------------------

    if split == "training":

        return (
            get_representation_directory(
                representation,
                "training",
            )
            / training_filenames[
                representation
            ]
        )


    # -------------------------------------------------------------------------
    # FULL EVALUATION REPRESENTATIONS
    # -------------------------------------------------------------------------

    if split in (
        "validation",
        "test",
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
        f"Unsupported representation split: {split!r}. "
        "Supported values: "
        "'training', 'validation', 'test', "
        "'debug_validation'."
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