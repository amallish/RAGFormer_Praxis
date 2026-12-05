# =============================================================================
# HGAT-STAB-07 V2 — DIRECT MASTER-DEFINED MODEL/PREPROCESSING BINDING
# =============================================================================
# Complete replacement for V1. Uses exact Master Cells 03, 16A, 16B, 26.
# No guessed candidate paths, broad search, or notebook globals.
# No training scan, checkpoint load, graph inference, or production.
# =============================================================================
from pathlib import Path
import ast, json, hashlib, os, uuid
import pandas as pd

ROOT=Path("/content/drive/MyDrive/RAGFormer_Praxis/model_outputs/rq3_explainability_current")
MAN=ROOT/"evaluation/stability/HGAT_GNNExplainer/manifests"
MAIN=Path("/content/HGAT_STAB_05_Frozen_Runtime_Source_Bundle.json")
EXTRA_EMBEDDED_B64 = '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'
V3=MAN/"hgat_stab06_v3_runtime_configuration.json"
STAB03=MAN/"hgat_stab03_v2_direct_master_source_binding.json"
STAB02=MAN/"hgat_stab02_direct_master_authority_binding.parquet"
OUT=MAN/"hgat_stab07_v2_exact_master_defined_binding.json"
def require(ok,msg):
    if not ok:raise RuntimeError("HGAT-STAB-07 V2 STOP: "+msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()
def atomic_json(obj,p):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp."+uuid.uuid4().hex)
    try:
        with tmp.open("x",encoding="utf-8") as f:
            json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:tmp.unlink(missing_ok=True)
for p in (MAIN,V3,STAB03,STAB02):
    require(p.is_file(),f"required exact source/authority missing: {p}")
main=json.loads(MAIN.read_text())
import base64, zlib
extra=json.loads(zlib.decompress(base64.b64decode(EXTRA_EMBEDDED_B64)).decode("utf-8"))
v3=json.loads(V3.read_text())
s03=json.loads(STAB03.read_text())
binding=pd.read_parquet(STAB02)
require(v3.get("contract")=="RQ3_HGAT_STAB06_RUNTIME_CONFIGURATION_V3"
        and v3.get("runtime_config_bound") is True,
        "HGAT-STAB-06 V3 configuration mismatch")
require(s03.get("source_provenance_bound") is True,
        "HGAT-STAB-03 source authority mismatch")
require(len(binding)==9 and int(binding.explanations.sum())==3600,
        "final HGAT cohort binding mismatch")
for key in ("03","16A"):
    source=extra["source_cells"][key]
    require(hashlib.sha256(source.encode()).hexdigest()==extra["sha256"][key],
            f"Master Cell {key} source hash mismatch")
    ast.parse(source)
for key in ("16B_V3","26_V5"):
    source=main["source_cells"][key]
    require(hashlib.sha256(source.encode()).hexdigest()==
            main["sha256"][key],f"Master Cell {key} source mismatch")
    ast.parse(source)

# Master Cell 03 explicitly CONSTRUCTS RQ3_FROZEN_MODEL_MANIFEST in
# memory using cell03_resolve_hgat. It is not a known persisted JSON file.
tree03=ast.parse(extra["source_cells"]["03"])
functions={n.name:n for n in tree03.body if isinstance(n,ast.FunctionDef)}
require("cell03_resolve_hgat" in functions,
        "exact original HGAT model resolver missing")
resolver=ast.get_source_segment(extra["source_cells"]["03"],
                                functions["cell03_resolve_hgat"])
require(resolver is not None and "model_sha256" in resolver and
        "model_path" in resolver,"HGAT resolver contract mismatch")
require("RQ3_FROZEN_MODEL_MANIFEST" in extra["source_cells"]["03"] and
        "cell03_resolve_hgat(" in extra["source_cells"]["03"],
        "original model manifest construction missing")
# Master 16B builds a value-level preprocessing dictionary from the
# training-only scan + DuckDB medians, then fingerprints its exact payload.
src16b=main["source_cells"]["16B_V3"]
for term in ("RQ3_HGAT_FROZEN_PREPROCESSING_AUTHORITY",
             "rq3_cell16b_scan_training",
             "rq3_cell16b_duckdb_medians",
             "rq3_cell16b_expected_sha",
             "feature_preprocessing_sha256"):
    require(term in src16b,f"preprocessing construction missing: {term}")
# Master 16A is responsible for registered HGAT feature and artifact
# authorities, not a substitute for Cell 16B's exact numerical values.
src16a=extra["source_cells"]["16A"]
for term in ("RQ3_HGAT_ARTIFACT_AUTHORITY",
             "RQ3_HGAT_REGISTERED_CONTRACTS",
             "RQ3_CELL16A_FEATURE_ORDERS"):
    require(term in src16a,f"16A authority missing: {term}")
# Source-derived contract, not a claim that values have been reconstructed.
report={
 "contract":"RQ3_HGAT_STAB07_DIRECT_MASTER_DEFINED_BINDING_V2",
 "architecture":"HGAT","conditions":9,
 "master_source_sha256":{
     "03":extra["sha256"]["03"],
     "16A":extra["sha256"]["16A"],
     "16B_V3":main["sha256"]["16B_V3"],
     "26_V5":main["sha256"]["26_V5"]},
 "model_manifest_origin":"MASTER_CELL03_RUNTIME_CONSTRUCTION",
 "model_resolver":"cell03_resolve_hgat",
 "model_resolver_source_sha256":hashlib.sha256(resolver.encode()).hexdigest(),
 "model_manifest_persisted_path":None,
 "preprocessing_origin":"MASTER_CELL16B_TRAINING_ONLY_SCAN_AND_DUCKDB_MEDIAN",
 "preprocessing_fingerprint_origin":
     "RQ3_HGAT_ARTIFACT_AUTHORITY[condition_id].embedded_authorities.experiment_identity.feature_preprocessing_sha256",
 "preprocessing_value_artifact_path":None,
 "original_model_manifest_values_reconstructed":False,
 "original_preprocessing_values_reconstructed":False,
 "model_checkpoint_files_sha_verified":False,
 "graph_forward_reproduced":False,
 "stability_production_authorized":False,
 "source_provenance_certified":True,
 "note":"Do not assume the in-memory Master Cell 03 or 16B dictionaries are persisted files."
}
atomic_json(report,OUT)
require(json.loads(OUT.read_text())==report,"readback mismatch")
print("="*110)
print("HGAT-STAB-07 V2 — DIRECT MASTER-DEFINED BINDING")
print("Master Cells 03, 16A, 16B, 26: SOURCE INTEGRITY PASS")
print("Exact HGAT model resolver: cell03_resolve_hgat")
print("Model manifest: built in Master Cell 03, not located by guessed JSON paths")
print("Preprocessing: built in Master Cell 16B using training-only DuckDB medians")
print("Numerical value reconstruction: PENDING")
print("No model/graph load or training scan | Stability production: OFF")
print("Certification:",OUT)
print("SHA256:",sha(OUT))
print("="*110)
