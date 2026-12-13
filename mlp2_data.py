"""MLP-2 beam-label asset discovery and strict, scenario-level preparation.

The current Sionna acquisition schema contains isotropic path records, not
directional candidate measurements. This module never invents beam utilities.
It accepts aligned actual beam records only after an acquisition/preprocessing
step has materialized the documented supervised_sequences.npz contract.
"""
from __future__ import annotations
import hashlib
import json
import math
import random
from pathlib import Path
import numpy as np
from mlp1_data import ROOT, discover_raw_dataset, _read_parquet

MLP2_ROOT = ROOT / "data" / "mlp2"
REQUIRED_ARRAYS = (
    "digital_twin_sequence", "vehicle_sequence", "path_survival_probs",
    "path_quality_mean", "path_quality_log_variance", "path_embeddings",
    "path_mask", "path_directions", "trp_features", "beam_features",
    "beam_directions", "candidate_mask", "temporal_mask", "trp_indices",
    "beam_indices", "scenario_id", "trajectory_id", "decision_frame",
    "target_sinr_db",
)


def _codebook_files():
    candidates = [MLP2_ROOT / "beam_codebook_52.json", ROOT / "beam_codebook_52.json"]
    candidates.extend(ROOT.glob("**/*52*beam*codebook*.json"))
    candidates.extend(ROOT.glob("**/beam_codebook*.json"))
    return sorted({p.resolve() for p in candidates if p.is_file() and "__pycache__" not in str(p)})


def _label_files():
    files = list((ROOT / "data" / "live_acquisitions").glob("run_id=*/frame=*/beam_measurements.parquet"))
    files.extend((ROOT / "data" / "live_acquisitions").glob("run_id=*/beam_measurements.parquet"))
    return sorted(set(files))


def discover_mlp2_assets() -> dict:
    raw = discover_raw_dataset()
    ckpts = sorted((ROOT / "data" / "mlp1" / "experiments").glob("mlp1-*/best.pt"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    codebooks = [p for p in [MLP2_ROOT/"s3_beam_codebook.csv"] if p.exists()]
    labels = []
    record_file = MLP2_ROOT / "supervised_sequences.npz"
    manifest_file = MLP2_ROOT / "supervised_sequences_manifest.json"
    blockers = []
    if not ckpts: blockers.append("No completed MLP-1 best checkpoint is available.")
    if not codebooks: blockers.append("The project has no 52-beam codebook with beam-to-direction mapping.")
    if not raw["training_ready"]: blockers.append("Save three independent capture scenarios first.")
    return {
        "status": "ready" if not blockers else "blocked_missing_beam_data",
        "scenario_count": raw["scenario_count"], "scenarios": raw["scenarios"],
        "frames": raw["frame_count"], "path_observations": raw["path_observations"],
        "mlp1_checkpoint": str(ckpts[0]) if ckpts else None,
        "mlp1_checkpoint_count": len(ckpts),
        "codebook_files": [str(p) for p in codebooks],
        "beam_measurement_files": [str(p) for p in labels],
        "supervised_records": str(record_file) if record_file.exists() else None,
        "supervised_manifest": str(manifest_file) if manifest_file.exists() else None,
        "beam_label_records": sum(sum(json.loads(p.read_text())["counts"].values()) * 104 for p in (MLP2_ROOT/"datasets").glob("rt-v1-*/prepared_manifest.json")), "blockers": blockers,
        "expected": {
            "codebook": str(MLP2_ROOT / "beam_codebook_52.json"),
            "measurements": "time-indexed beamformed SINR/utility per scenario, trajectory, frame, TRP and codebook beam",
            "record_contract": str(record_file),
        },
    }


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_records(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def _load_codebook(path: Path) -> dict:
    data = _json(path)
    beams = data.get("beams") if isinstance(data, dict) else data
    if not isinstance(beams, list) or len(beams) != 52:
        raise ValueError("The active MLP-2 codebook must contain exactly 52 beam entries.")
    directions = []
    for i, beam in enumerate(beams):
        if not isinstance(beam, dict) or not all(k in beam for k in ("beam_id", "azimuth_rad", "elevation_rad")):
            raise ValueError(f"Beam {i} must include beam_id, azimuth_rad and elevation_rad.")
        az, el = float(beam["azimuth_rad"]), float(beam["elevation_rad"])
        if not (math.isfinite(az) and math.isfinite(el)):
            raise ValueError(f"Beam {i} direction is not finite.")
        directions.append([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)])
    return {"codebook_id": data.get("codebook_id", path.stem) if isinstance(data, dict) else path.stem, "beams": beams,
            "directions_xyz": np.asarray(directions, dtype=np.float32)}


def prepare_mlp2_dataset(seed: int = 41) -> dict:
    """Prepare strict grouped splits from actual MLP-1-enriched beam records.

    Input contract is documented in mlp2_data.py/README. target_sinr_db is the
    measured or Sionna-computed SINR at the declared future observation; labels
    become spectral efficiency log2(1+linear SINR), in bit/s/Hz.
    """
    assets = discover_mlp2_assets()
    if assets["blockers"]:
        return {**assets, "status": "blocked_missing_beam_data", "issues": assets["blockers"]}
    mpath = Path(assets["supervised_manifest"])
    source = Path(assets["supervised_records"])
    meta = _json(mpath)
    if meta.get("status") != "complete" or meta.get("mlp1_checkpoint_signature") is None:
        raise ValueError("Supervised sequence manifest must confirm complete actual MLP-1-enriched data and checkpoint provenance.")
    codebook = _load_codebook(Path(assets["codebook_files"][0]))
    arrays = _load_records(source)
    missing = sorted(set(REQUIRED_ARRAYS) - set(arrays))
    if missing: raise ValueError(f"MLP-2 supervised record arrays are missing: {', '.join(missing)}")
    n = len(arrays["scenario_id"])
    if n == 0 or any(len(arrays[k]) != n for k in REQUIRED_ARRAYS):
        raise ValueError("MLP-2 arrays must contain the same non-zero number of aligned examples.")
    if meta["mlp1_checkpoint_signature"] != meta.get("source_mlp1_checkpoint_signature"):
        raise ValueError("MLP-1 checkpoint provenance fields disagree.")
    if meta.get("codebook_id") != codebook["codebook_id"]:
        raise ValueError("Supervised data and beam codebook versions do not match.")
    if int(meta.get("future_horizon_observations", 0)) <= 0:
        raise ValueError("The beam utility prediction horizon must be a positive observation offset.")
    mask = arrays["candidate_mask"].astype(bool)
    sinr = arrays["target_sinr_db"].astype(np.float32)
    if sinr.shape != mask.shape: raise ValueError("target_sinr_db must align with [N,TRP,beam] candidate_mask.")
    if not np.isfinite(sinr[mask]).all(): raise ValueError("Valid beam utility labels must be finite.")
    scenario = arrays["scenario_id"].astype(str)
    scenario_ids = sorted(set(scenario.tolist()))
    if len(scenario_ids) < 3:
        raise ValueError("At least 3 independently configured scenarios are required for scenario-level train/validation/test splits.")
    random.Random(seed).shuffle(scenario_ids)
    if len(scenario_ids) == 3: train_ids, val_ids, test_ids = ([scenario_ids[0]], [scenario_ids[1]], [scenario_ids[2]])
    else:
        ntrain=max(1,round(len(scenario_ids)*.7)); nval=max(1,round(len(scenario_ids)*.15))
        if ntrain+nval>=len(scenario_ids): ntrain=len(scenario_ids)-2; nval=1
        train_ids,val_ids,test_ids=scenario_ids[:ntrain],scenario_ids[ntrain:ntrain+nval],scenario_ids[ntrain+nval:]
    split_ids={"train":train_ids,"validation":val_ids,"test":test_ids}
    index={name:np.flatnonzero(np.isin(scenario, ids)) for name,ids in split_ids.items()}
    if any(len(ix)==0 for ix in index.values()): raise ValueError("Every scenario split needs at least one labelled sequence.")
    trajectory=arrays["trajectory_id"].astype(str)
    trajectory_groups={name:set(trajectory[ix].tolist()) for name,ix in index.items()}
    if (trajectory_groups["train"]&trajectory_groups["validation"] or
        trajectory_groups["train"]&trajectory_groups["test"] or
        trajectory_groups["validation"]&trajectory_groups["test"]):
        raise ValueError("Trajectory leakage detected across MLP-2 train/validation/test splits.")
    if not mask.reshape(n,-1).any(axis=1).all():raise ValueError("Every supervised sequence must contain at least one valid TRP–beam candidate.")
    # Convert the actual future SINR labels to spectral efficiency. Candidate
    # masks remain authoritative; invalid labels are never used in the loss.
    utility=np.log2(1.0+np.power(10.0,np.clip(sinr,-120,80)/10.0)).astype(np.float32)
    output=MLP2_ROOT/"datasets"/f"mlp2-{hashlib.sha256(source.read_bytes()).hexdigest()[:16]}"
    (output/"splits").mkdir(parents=True,exist_ok=True)
    feature_keys=("digital_twin_sequence","vehicle_sequence","path_quality_mean",
                  "path_quality_log_variance","path_embeddings","trp_features","beam_features")
    normalizers={}
    for key in feature_keys:
        values=arrays[key][index["train"]].astype(np.float32)
        # Respect masks for ragged path tensors, and temporal masks for sequences.
        if key.startswith("path_"):
            pm=arrays["path_mask"][index["train"]].astype(bool)
            values=values[pm]
        elif key.endswith("sequence"):
            tm=arrays["temporal_mask"][index["train"]].astype(bool)
            values=values[tm]
        elif key=="trp_features":
            tm=arrays["temporal_mask"][index["train"]].astype(bool)
            rm=arrays["candidate_mask"][index["train"]].astype(bool).any(axis=-1)
            values=values[tm[:,:,None]&rm[:,None,:]]
        elif key=="beam_features":
            bm=arrays["candidate_mask"][index["train"]].astype(bool)
            values=values[bm]
        flat=values.reshape(-1,values.shape[-1]) if values.size else np.zeros((0,arrays[key].shape[-1]),np.float32)
        mean=flat.mean(0) if len(flat) else np.zeros(arrays[key].shape[-1],np.float32)
        std=flat.std(0) if len(flat) else np.ones(arrays[key].shape[-1],np.float32)
        std[std<1e-6]=1
        normalizers[key]={"mean":mean.tolist(),"std":std.tolist()}
    for name,ix in index.items():
        payload={k:arrays[k][ix] for k in REQUIRED_ARRAYS if k!="target_sinr_db"}
        payload["beam_utility"]=utility[ix]
        for key in feature_keys:
            payload[key]=np.clip((payload[key]-np.asarray(normalizers[key]["mean"]))/np.asarray(normalizers[key]["std"]),-12,12).astype(np.float32)
        np.savez_compressed(output/"splits"/f"{name}.npz",**payload)
    manifest={"status":"ready","dataset_version":"semantic-twin-mlp2/1.0",
              "source_manifest":str(mpath),"source_record_file":str(source),
              "source_signature":hashlib.sha256(source.read_bytes()).hexdigest()[:16],
              "scenario_split":{"strategy":"scenario-level","seed":seed,**split_ids},
              "normalization":normalizers,"codebook":codebook,
              "mlp1_checkpoint":assets["mlp1_checkpoint"],
              "mlp1_checkpoint_signature":meta["mlp1_checkpoint_signature"],
              "future_horizon_observations":meta["future_horizon_observations"],
              "utility_definition":"spectral efficiency log2(1 + 10^(future_SINR_dB/10)) bit/s/Hz",
              "communication_assumptions":meta.get("communication_assumptions"),
              "counts":{k:int(len(v)) for k,v in index.items()}}
    (output/"prepared_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return {"status":"ready","output_directory":str(output),"manifest":manifest}


def read_sionna_timeline(run_id: str, frame_index: int) -> dict:
    """Return one real, committed Twin/Sionna frame and its associated paths."""
    raw_root=ROOT/"data"/"live_acquisitions"
    run_dir=raw_root/f"run_id={Path(run_id).name}"
    manifest_path=run_dir/"run_manifest.json"
    if not manifest_path.is_file():raise FileNotFoundError("Selected capture has no completed run manifest.")
    meta=_json(manifest_path)
    if meta.get("validation",{}).get("status") not in ("pass","pass_so_far"):
        raise ValueError("Selected capture is not validated as a completed Sionna run.")
    frame_dir=run_dir/f"frame={int(frame_index):06d}"
    scene_path=frame_dir/"scene.parquet";path_path=frame_dir/"paths.parquet"
    if not scene_path.is_file():raise FileNotFoundError("No synchronized scene snapshot exists at this time step.")
    scene_rows=_read_parquet(scene_path); scene=scene_rows[0] if scene_rows else None
    if scene is None:raise ValueError("Scene snapshot is empty.")
    for key in ("target_position_m","target_velocity_mps","radio_nodes_json","all_vehicles_json","traffic_json","buildings_json","roads_x_json","roads_z_json"):
        try:scene[key]=json.loads(scene[key]) if isinstance(scene[key],str) else scene[key]
        except (ValueError,TypeError):scene[key]=None
    paths=[]
    if path_path.is_file():
        for row in _read_parquet(path_path):
            for key in ("interaction_types_json","object_ids_json","primitive_ids_json","vertices_xyz_json"):
                try:row[key]=json.loads(row[key]) if isinstance(row[key],str) else row[key]
                except (ValueError,TypeError):row[key]=[]
            paths.append(row)
    return {"run_id":run_id,"scenario_id":meta.get("scenario_id",run_id),
            "scenario_profile":meta.get("scenario_profile","legacy capture"),
            "scenario_parameters":meta.get("scenario_parameters",{}),
            "sionna_rt_version":meta.get("sionna_rt_version"),"frequency_hz":meta.get("frequency_hz"),
            "frame":scene,"paths":paths,"beam_candidates_available":False,
            "beam_data_note":"This frame records isotropic path results. It has no 52-beam codebook or beamformed SINR labels."}
