#!/usr/bin/env python3
"""
RAGFormer Praxis — Full-Training Shared Temporal Topology Builder
=================================================================

Purpose
-------
Build ONE shared temporal/relational topology from the complete registered
TRAIN split, independently of any 3:1 / 10:1 / 30:1 supervised sampling
profile.

This topology is intended to be reused by downstream graph models while the
sampling stage supplies only supervised membership masks (source_click_id).

Design goals
------------
1. Registry-driven
   - Imports the project registry instead of hard-coding dataset locations.
   - Resolves the registered full TRAIN dataset using a short, readable
     compatibility layer.

2. RAM-safe
   - Uses PyArrow ParquetFile.iter_batches().
   - Never loads the full 100M+ row training dataset into memory.
   - Writes edge tables in bounded-size partitions.

3. Crash-safe / resumable
   - Every completed input row-group/batch checkpoint is persisted.
   - Output files are written atomically via temporary files + os.replace().
   - A manifest records configuration, progress, counts, and completion state.
   - Restarting the script skips committed batches.

4. Sampling-independent
   - No 3:1 / 10:1 / 30:1 sampling profile is read or applied.
   - All registered training clicks contribute structural context.
   - Downstream training masks determine which clicks contribute to supervised
     loss.

5. Source traceability
   - source_click_id remains the click-node identity.
   - No surrogate click id is introduced.

6. Leakage-aware
   - Only the registered TRAIN split is used.
   - Validation and test data are never touched.

Topology produced
-----------------
For each click, the script creates typed bipartite edges:

    click -> ip
    click -> app
    click -> device
    click -> os
    click -> channel
    click -> hour
    click -> minute_5_bucket
    click -> minute_15_bucket
    click -> time_of_day_segment

The topology is stored as partitioned Parquet edge tables. Each edge record contains only:

    source_click_id
    dst_id

The click timestamp is stored once in a partitioned click-node table rather
than duplicated across every relation, which substantially reduces disk use.

The destination id is the original registered entity value for entity edges,
or the derived temporal bucket value for temporal edges.

Temporal feature policy
-----------------------
Allowed:
    hour
    minute_5_bucket
    minute_15_bucket
    time_of_day_segment

Explicitly excluded:
    day
    day_of_week

Recommended usage downstream
-----------------------------
Let G_train be the topology built here. Let M_3to1, M_10to1, M_30to1 be
sampling membership masks from the sampling stage.

    G_train remains fixed.
    Only M changes across sampling experiments.

This avoids confounding sampling ratio with graph construction.

Example
-------
python build_full_training_temporal_topology.py \
    --registry /content/drive/MyDrive/RAGFormer_Praxis/registry/ragf_registry.py \
    --batch-size 500000 \
    --compression zstd

The default output root is resolved from PROJECT_ROOT and written under:

    <PROJECT_ROOT>/data/Final_00C_Shared_Temporal_Topology/full_train/

Authoring note
--------------
This script favors transparent, auditable code over compact abstractions.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


# =============================================================================
# 1. Fixed methodology contract
# =============================================================================

SOURCE_ID_COL = "source_click_id"
TIMESTAMP_COL = "click_time"
TARGET_COL = "is_attributed"
ENTITY_COLS: Tuple[str, ...] = ("ip", "app", "device", "os", "channel")
TEMPORAL_NODE_TYPES: Tuple[str, ...] = (
    "hour",
    "minute_5_bucket",
    "minute_15_bucket",
    "time_of_day_segment",
)

REQUIRED_INPUT_COLS: Tuple[str, ...] = (
    SOURCE_ID_COL,
    TIMESTAMP_COL,
    *ENTITY_COLS,
)

TOPOLOGY_SCHEMA_VERSION = "1.0"
STAGE_NAME = "Final_00C_Shared_Temporal_Topology"


# =============================================================================
# 2. Logging
# =============================================================================


def configure_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("shared_temporal_topology")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


# =============================================================================
# 3. Small filesystem helpers
# =============================================================================


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Crash-safe JSON write using temp file + fsync + atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")

    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)


def atomic_write_parquet(
    table: pa.Table,
    final_path: Path,
    *,
    compression: str,
) -> None:
    """Crash-safe Parquet write using a temporary sibling file."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_path.with_suffix(final_path.suffix + ".tmp")

    if tmp_path.exists():
        tmp_path.unlink()

    pq.write_table(
        table,
        tmp_path,
        compression=compression,
        use_dictionary=True,
        write_statistics=True,
    )

    # Ensure file content reached the filesystem before commit.
    with tmp_path.open("rb") as f:
        os.fsync(f.fileno())

    os.replace(tmp_path, final_path)


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_bytes)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def human_bytes(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(n)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{n} B"


def available_memory_bytes() -> Optional[int]:
    """Best-effort available RAM reading without requiring psutil."""
    try:
        import psutil  # type: ignore

        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def disk_free_bytes(path: Path) -> int:
    probe = path if path.exists() else path.parent
    probe.mkdir(parents=True, exist_ok=True)
    return int(shutil.disk_usage(probe).free)


# =============================================================================
# 4. Registry loading and readable path resolution
# =============================================================================


def import_registry(registry_path: Path):
    if not registry_path.exists():
        raise FileNotFoundError(f"Registry does not exist: {registry_path}")

    spec = importlib.util.spec_from_file_location("ragf_registry", registry_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to import registry: {registry_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _get_attr(module: Any, names: Sequence[str]) -> Optional[Any]:
    for name in names:
        if hasattr(module, name):
            value = getattr(module, name)
            if value is not None:
                return value
    return None


def resolve_project_root(registry: Any) -> Path:
    value = _get_attr(registry, ["PROJECT_ROOT", "ROOT_DIR", "PRAXIS_ROOT"])
    if value is None:
        raise AttributeError(
            "Registry must expose PROJECT_ROOT (or ROOT_DIR / PRAXIS_ROOT)."
        )
    return Path(value)


def resolve_full_train_path(registry: Any) -> Path:
    """
    Resolve the full registered training dataset.

    This intentionally checks only explicit full/source/final-evaluation names.
    Sampling-profile paths are not considered because topology construction must
    be independent of 3:1 / 10:1 / 30:1 sampling.
    """

    direct_names = [
        "SOURCE_TRAIN_PATH",
        "source_train_path",
        "FULL_TRAIN_PATH",
        "TRAIN_SOURCE_PATH",
        "FINAL_00A_TRAIN_PATH",
        "TRAIN_PATH",
    ]

    value = _get_attr(registry, direct_names)
    if value is not None:
        return Path(value)

    # Common dictionary-style registry contracts.
    dict_candidates = [
        "SOURCE_SPLIT_PATHS",
        "FOUNDATION_SPLIT_PATHS",
        "FINAL_00A_SPLIT_PATHS",
        "SPLIT_PATHS",
        "DATASET_PATHS",
    ]

    for attr_name in dict_candidates:
        if not hasattr(registry, attr_name):
            continue
        obj = getattr(registry, attr_name)
        if isinstance(obj, Mapping):
            for key in ("train", "TRAIN"):
                if key in obj:
                    return Path(obj[key])

    # Last safe fallback from known project contract: data/Final_00A_Foundation.
    project_root = resolve_project_root(registry)
    fallback = project_root / "data" / "Final_00A_Foundation" / "splits" / "train.parquet"
    if fallback.exists():
        return fallback

    raise AttributeError(
        "Unable to resolve the FULL registered train dataset from the registry. "
        "Expected one of: SOURCE_TRAIN_PATH, FULL_TRAIN_PATH, TRAIN_SOURCE_PATH, "
        "FINAL_00A_TRAIN_PATH, TRAIN_PATH, or a split-path dictionary containing "
        "'train'. Importantly, sampled profile paths are intentionally ignored."
    )


def registry_metadata(registry: Any) -> Dict[str, Any]:
    keys = [
        "REGISTRY_VERSION",
        "REGISTRY_NAME",
        "REGISTRY_STATUS",
        "PIPELINE_STAGE",
        "IS_FROZEN",
    ]
    return {k: getattr(registry, k) for k in keys if hasattr(registry, k)}


# =============================================================================
# 5. Manifest contract
# =============================================================================


@dataclass
class Manifest:
    topology_schema_version: str
    stage_name: str
    created_at_utc: str
    updated_at_utc: str
    status: str
    registry_path: str
    registry_metadata: Dict[str, Any]
    source_train_path: str
    output_root: str
    batch_size: int
    compression: str
    required_columns: List[str]
    entity_columns: List[str]
    temporal_node_types: List[str]
    sampling_independent: bool = True
    split: str = "train"
    completed_batches: List[int] = field(default_factory=list)
    total_rows_processed: int = 0
    edge_rows_written: Dict[str, int] = field(default_factory=dict)
    source_file_size_bytes: Optional[int] = None
    source_file_sha256: Optional[str] = None
    last_committed_batch: Optional[int] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================================
# 6. Schema validation
# =============================================================================


def validate_input_schema(parquet_file: pq.ParquetFile) -> None:
    schema_names = set(parquet_file.schema_arrow.names)
    missing = [c for c in REQUIRED_INPUT_COLS if c not in schema_names]
    if missing:
        raise ValueError(
            f"Registered training dataset is missing required columns: {missing}. "
            f"Available columns: {sorted(schema_names)}"
        )


def require_unique_source_id_within_batch(batch: pa.RecordBatch) -> None:
    """
    Cheap local integrity check.

    Global uniqueness across 100M+ rows is intentionally not checked here because
    doing so exactly would require a large in-memory set or an external sort.
    Source-id uniqueness should already be certified by the registered source
    dataset stage. This check catches accidental duplication inside a streamed
    batch.
    """
    ids = batch.column(batch.schema.get_field_index(SOURCE_ID_COL))
    n = len(ids)
    unique_n = pc.count_distinct(ids).as_py()
    if unique_n != n:
        raise ValueError(
            f"Duplicate {SOURCE_ID_COL} values detected within current batch: "
            f"rows={n:,}, distinct={unique_n:,}"
        )


# =============================================================================
# 7. Temporal feature derivation
# =============================================================================


def _timestamp_array(table: pa.Table) -> pa.ChunkedArray:
    arr = table[TIMESTAMP_COL]
    if not pa.types.is_timestamp(arr.type):
        try:
            arr = pc.strptime(arr, format="%Y-%m-%d %H:%M:%S", unit="s")
        except Exception as exc:
            raise TypeError(
                f"{TIMESTAMP_COL} must be Arrow timestamp or parseable text; got {arr.type}"
            ) from exc
    return arr


def derive_temporal_columns(table: pa.Table) -> Dict[str, pa.Array | pa.ChunkedArray]:
    ts = _timestamp_array(table)

    hour = pc.hour(ts).cast(pa.int16())
    minute = pc.minute(ts).cast(pa.int16())

    minute_5_bucket = pc.floor(pc.divide(minute, pa.scalar(5, pa.int16()))).cast(pa.int8())
    minute_15_bucket = pc.floor(pc.divide(minute, pa.scalar(15, pa.int16()))).cast(pa.int8())

    # Stable 4-part semantic segmentation; does not encode date/day identity.
    # 0 = night   [00:00, 05:59]
    # 1 = morning [06:00, 11:59]
    # 2 = afternoon [12:00, 17:59]
    # 3 = evening [18:00, 23:59]
    h = hour
    seg = pc.if_else(
        pc.less(h, pa.scalar(6, pa.int16())),
        pa.scalar(0, pa.int8()),
        pc.if_else(
            pc.less(h, pa.scalar(12, pa.int16())),
            pa.scalar(1, pa.int8()),
            pc.if_else(
                pc.less(h, pa.scalar(18, pa.int16())),
                pa.scalar(2, pa.int8()),
                pa.scalar(3, pa.int8()),
            ),
        ),
    )

    return {
        "hour": hour.cast(pa.int8()),
        "minute_5_bucket": minute_5_bucket,
        "minute_15_bucket": minute_15_bucket,
        "time_of_day_segment": seg,
    }


# =============================================================================
# 8. Edge construction
# =============================================================================


def build_edge_table(
    source_click_id: pa.ChunkedArray,
    dst_values: pa.Array | pa.ChunkedArray,
    dst_name: str,
) -> pa.Table:
    """
    Construct one typed edge table.

    Keeping one relation type per directory avoids duplicating an edge_type string
    across 100M+ rows and therefore reduces storage overhead.
    """
    return pa.table(
        {
            SOURCE_ID_COL: source_click_id,
            "dst_id": dst_values,
        }
    )


# =============================================================================
# 9. Output validation and checkpoint handling
# =============================================================================


def expected_edge_path(output_root: Path, relation: str, batch_id: int) -> Path:
    return output_root / "edges" / relation / f"part-{batch_id:08d}.parquet"


def click_node_path(output_root: Path, batch_id: int) -> Path:
    return output_root / "nodes" / "click" / f"part-{batch_id:08d}.parquet"


def all_batch_outputs_exist(output_root: Path, batch_id: int) -> bool:
    relations = [*ENTITY_COLS, *TEMPORAL_NODE_TYPES]
    return (
        click_node_path(output_root, batch_id).exists()
        and all(expected_edge_path(output_root, rel, batch_id).exists() for rel in relations)
    )


def validate_committed_batch_outputs(
    output_root: Path,
    batch_id: int,
    expected_rows: Optional[int] = None,
) -> None:
    """Fast restart validation using Parquet metadata only."""
    node_path = click_node_path(output_root, batch_id)
    if not node_path.exists():
        raise FileNotFoundError(f"Committed batch missing click-node output: {node_path}")
    node_meta = pq.read_metadata(node_path)
    if expected_rows is not None and node_meta.num_rows != expected_rows:
        raise ValueError(
            f"Committed click-node row mismatch: {node_path} has {node_meta.num_rows:,}, "
            f"expected {expected_rows:,}."
        )

    for relation in [*ENTITY_COLS, *TEMPORAL_NODE_TYPES]:
        path = expected_edge_path(output_root, relation, batch_id)
        if not path.exists():
            raise FileNotFoundError(f"Committed batch missing output: {path}")
        meta = pq.read_metadata(path)
        if expected_rows is not None and meta.num_rows != expected_rows:
            raise ValueError(
                f"Committed output row mismatch: {path} has {meta.num_rows:,}, "
                f"expected {expected_rows:,}."
            )


# =============================================================================
# 10. Main streaming builder
# =============================================================================


def run_builder(args: argparse.Namespace) -> Path:
    registry_path = Path(args.registry).expanduser().resolve()
    registry = import_registry(registry_path)

    project_root = resolve_project_root(registry)
    train_path = resolve_full_train_path(registry).expanduser().resolve()

    if not train_path.exists():
        raise FileNotFoundError(f"Registered full train dataset does not exist: {train_path}")

    output_root = (
        Path(args.output_root).expanduser().resolve()
        if args.output_root
        else project_root / "data" / STAGE_NAME / "full_train"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    logger = configure_logging(output_root / "logs" / "build.log")
    manifest_path = output_root / "manifest.json"

    logger.info("=" * 100)
    logger.info("RAGFormer Praxis — Full-Training Shared Temporal Topology")
    logger.info("=" * 100)
    logger.info("Registry: %s", registry_path)
    logger.info("Registered TRAIN source: %s", train_path)
    logger.info("Output root: %s", output_root)
    logger.info("Sampling profiles are NOT used by this stage.")

    parquet_file = pq.ParquetFile(train_path, memory_map=True)
    validate_input_schema(parquet_file)

    source_size = train_path.stat().st_size
    free_disk = disk_free_bytes(output_root)
    logger.info("Source size: %s", human_bytes(source_size))
    logger.info("Available output disk: %s", human_bytes(free_disk))

    if free_disk < args.min_free_disk_gb * (1024**3):
        raise RuntimeError(
            f"Refusing to start: only {human_bytes(free_disk)} free; "
            f"minimum requested is {args.min_free_disk_gb:.1f} GB."
        )

    # Resume or initialize manifest.
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        manifest = Manifest(**raw)

        if Path(manifest.source_train_path).resolve() != train_path:
            raise RuntimeError(
                "Existing manifest points to a different training dataset. "
                "Use a different output directory or remove the old stage deliberately."
            )
        if manifest.batch_size != args.batch_size:
            raise RuntimeError(
                f"Cannot resume with a different --batch-size. Existing={manifest.batch_size}, "
                f"requested={args.batch_size}."
            )
        if manifest.compression != args.compression:
            raise RuntimeError(
                f"Cannot resume with different compression. Existing={manifest.compression}, "
                f"requested={args.compression}."
            )

        logger.info(
            "Resume mode: %d previously committed batches, %,d rows processed.",
            len(manifest.completed_batches),
            manifest.total_rows_processed,
        )
    else:
        manifest = Manifest(
            topology_schema_version=TOPOLOGY_SCHEMA_VERSION,
            stage_name=STAGE_NAME,
            created_at_utc=utc_now_iso(),
            updated_at_utc=utc_now_iso(),
            status="RUNNING",
            registry_path=str(registry_path),
            registry_metadata=registry_metadata(registry),
            source_train_path=str(train_path),
            output_root=str(output_root),
            batch_size=args.batch_size,
            compression=args.compression,
            required_columns=list(REQUIRED_INPUT_COLS),
            entity_columns=list(ENTITY_COLS),
            temporal_node_types=list(TEMPORAL_NODE_TYPES),
            source_file_size_bytes=source_size,
            edge_rows_written={rel: 0 for rel in [*ENTITY_COLS, *TEMPORAL_NODE_TYPES]},
        )
        atomic_write_json(manifest_path, manifest.to_dict())

    # Optional checksum is done once because a 100M+ row source can be large.
    if args.hash_source and not manifest.source_file_sha256:
        logger.info("Computing source SHA-256...")
        manifest.source_file_sha256 = sha256_file(train_path)
        manifest.updated_at_utc = utc_now_iso()
        atomic_write_json(manifest_path, manifest.to_dict())
        logger.info("Source SHA-256: %s", manifest.source_file_sha256)

    completed = set(manifest.completed_batches)

    # iter_batches traverses row groups without loading the entire file.
    batch_iter = parquet_file.iter_batches(
        batch_size=args.batch_size,
        columns=list(REQUIRED_INPUT_COLS),
        use_threads=args.use_threads,
    )

    try:
        for batch_id, batch in enumerate(batch_iter):
            rows = batch.num_rows

            if batch_id in completed:
                if args.validate_resume:
                    validate_committed_batch_outputs(output_root, batch_id, rows)
                if batch_id % max(1, args.log_every_batches) == 0:
                    logger.info("Skipping committed batch %d (%,d rows).", batch_id, rows)
                continue

            available = available_memory_bytes()
            if available is not None and available < args.min_available_ram_gb * (1024**3):
                logger.warning(
                    "Available RAM is low (%s). Forcing garbage collection before batch %d.",
                    human_bytes(available),
                    batch_id,
                )
                gc.collect()
                available = available_memory_bytes()
                if available is not None and available < args.abort_available_ram_gb * (1024**3):
                    raise MemoryError(
                        f"Available RAM fell to {human_bytes(available)}. "
                        "Stopping cleanly before processing the next batch."
                    )

            free_disk = disk_free_bytes(output_root)
            if free_disk < args.min_free_disk_gb * (1024**3):
                raise RuntimeError(
                    f"Free disk fell below safety threshold: {human_bytes(free_disk)}."
                )

            started = time.time()
            logger.info("Processing batch %d | rows=%,d", batch_id, rows)

            require_unique_source_id_within_batch(batch)
            table = pa.Table.from_batches([batch])

            source_ids = table[SOURCE_ID_COL]
            click_time = _timestamp_array(table)
            temporal = derive_temporal_columns(table)

            # Store click identity and timestamp once. Avoid repeating click_time in every edge.
            click_nodes = pa.table({SOURCE_ID_COL: source_ids, TIMESTAMP_COL: click_time})
            atomic_write_parquet(
                click_nodes, click_node_path(output_root, batch_id), compression=args.compression
            )
            del click_nodes

            # Write entity edges one relation at a time to keep peak memory bounded.
            for relation in ENTITY_COLS:
                edge = build_edge_table(source_ids, table[relation], relation)
                path = expected_edge_path(output_root, relation, batch_id)
                atomic_write_parquet(edge, path, compression=args.compression)
                manifest.edge_rows_written[relation] = (
                    int(manifest.edge_rows_written.get(relation, 0)) + rows
                )
                del edge

            # Write temporal relation edges.
            for relation in TEMPORAL_NODE_TYPES:
                edge = build_edge_table(source_ids, temporal[relation], relation)
                path = expected_edge_path(output_root, relation, batch_id)
                atomic_write_parquet(edge, path, compression=args.compression)
                manifest.edge_rows_written[relation] = (
                    int(manifest.edge_rows_written.get(relation, 0)) + rows
                )
                del edge

            # Commit checkpoint only AFTER all relation outputs for the batch exist.
            validate_committed_batch_outputs(output_root, batch_id, rows)

            manifest.completed_batches.append(batch_id)
            manifest.last_committed_batch = batch_id
            manifest.total_rows_processed += rows
            manifest.updated_at_utc = utc_now_iso()
            manifest.status = "RUNNING"
            manifest.error = None
            atomic_write_json(manifest_path, manifest.to_dict())

            elapsed = time.time() - started
            logger.info(
                "Committed batch %d | rows=%,d | total=%,d | %.1fs",
                batch_id,
                rows,
                manifest.total_rows_processed,
                elapsed,
            )

            # Explicit release matters in long Colab/Arrow runs.
            del table, temporal, source_ids, click_time, batch
            gc.collect()

        manifest.status = "COMPLETE"
        manifest.updated_at_utc = utc_now_iso()
        manifest.error = None
        atomic_write_json(manifest_path, manifest.to_dict())

        # Small machine-readable topology contract for downstream stages.
        contract = {
            "topology_schema_version": TOPOLOGY_SCHEMA_VERSION,
            "status": "COMPLETE",
            "split": "train",
            "sampling_independent": True,
            "source_click_id_column": SOURCE_ID_COL,
            "timestamp_column": TIMESTAMP_COL,
            "entity_relations": list(ENTITY_COLS),
            "temporal_relations": list(TEMPORAL_NODE_TYPES),
            "click_node_root": str(output_root / "nodes" / "click"),
            "edge_root": str(output_root / "edges"),
            "manifest_path": str(manifest_path),
            "source_train_path": str(train_path),
            "total_click_rows": manifest.total_rows_processed,
            "methodology_note": (
                "Topology is constructed once from the complete registered TRAIN split. "
                "Sampling memberships must be applied downstream as supervised masks only."
            ),
        }
        atomic_write_json(output_root / "topology_contract.json", contract)

        logger.info("=" * 100)
        logger.info("TOPOLOGY BUILD COMPLETE")
        logger.info("Clicks processed: %,d", manifest.total_rows_processed)
        logger.info("Relations: %s", ", ".join([*ENTITY_COLS, *TEMPORAL_NODE_TYPES]))
        logger.info("Manifest: %s", manifest_path)
        logger.info("Contract: %s", output_root / "topology_contract.json")
        logger.info("=" * 100)

        return output_root

    except Exception as exc:
        manifest.status = "FAILED_RESUMABLE"
        manifest.updated_at_utc = utc_now_iso()
        manifest.error = f"{type(exc).__name__}: {exc}"
        atomic_write_json(manifest_path, manifest.to_dict())
        logger.exception("Topology build stopped safely. The next run will resume from the manifest.")
        raise


# =============================================================================
# 11. CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a sampling-independent shared temporal topology from the full "
            "registered RAGFormer Praxis training split."
        )
    )

    parser.add_argument(
        "--registry",
        default="/content/drive/MyDrive/RAGFormer_Praxis/registry/ragf_registry.py",
        help="Path to ragf_registry.py",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help=(
            "Optional output directory. Default: "
            "<PROJECT_ROOT>/data/Final_00C_Shared_Temporal_Topology/full_train"
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500_000,
        help="Rows per streaming batch. Lower this if RAM is constrained.",
    )
    parser.add_argument(
        "--compression",
        choices=["zstd", "snappy", "gzip", "brotli", "none"],
        default="zstd",
        help="Parquet compression codec.",
    )
    parser.add_argument(
        "--min-available-ram-gb",
        type=float,
        default=4.0,
        help="Trigger GC when available RAM drops below this amount.",
    )
    parser.add_argument(
        "--abort-available-ram-gb",
        type=float,
        default=2.0,
        help="Stop cleanly before OOM when available RAM drops below this amount.",
    )
    parser.add_argument(
        "--min-free-disk-gb",
        type=float,
        default=10.0,
        help="Stop before writes if free disk falls below this amount.",
    )
    parser.add_argument(
        "--hash-source",
        action="store_true",
        help="Compute SHA-256 of the registered full train parquet once.",
    )
    parser.add_argument(
        "--validate-resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Validate committed output row counts while resuming.",
    )
    parser.add_argument(
        "--use-threads",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow PyArrow threaded parquet decoding.",
    )
    parser.add_argument(
        "--log-every-batches",
        type=int,
        default=10,
        help="Progress logging cadence for skipped/resumed batches.",
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.abort_available_ram_gb >= args.min_available_ram_gb:
        parser.error(
            "--abort-available-ram-gb must be smaller than --min-available-ram-gb"
        )
    if args.compression == "none":
        args.compression = None

    return args


if __name__ == "__main__":
    run_builder(parse_args())
