"""Raw Sionna capture discovery, conservative path tracking and MLP-1 targets.

Raw acquisition partitions are read-only inputs. Prepared tensors and rebuilt
associations are stored in a separate versioned tree.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np


ROOT = Path(__file__).resolve().parent
RAW_ROOT = ROOT / "data" / "live_acquisitions"
PREPARED_ROOT = ROOT / "data" / "mlp1" / "datasets"
DATASET_SCHEMA = "semantic-twin-mlp1/1.0"
SEQUENCE_LENGTH = 10
DEFAULT_HORIZONS = (1, 3, 5)  # future PathSolver observations, not seconds
MIN_ASSOCIATION_CONFIDENCE = 0.35
MIN_HISTORY = 3

PATH_FEATURES = [
    "log_delay_ns", "path_length_m", "coefficient_real", "coefficient_imag",
    "path_power_db_relative", "phase_sin", "phase_cos", "doppler_hz",
    "departure_azimuth_sin", "departure_azimuth_cos", "departure_zenith_unit",
    "arrival_azimuth_sin", "arrival_azimuth_cos", "arrival_zenith_unit",
    "interaction_depth", "interaction_code_1", "interaction_code_2",
    "interaction_code_3", "object_interaction_count", "association_confidence",
]
CONTEXT_FEATURES = [
    "relative_trp_x_m", "relative_trp_y_m", "relative_trp_z_m", "trp_distance_m",
    "ue_vx_mps", "ue_vy_mps", "ue_vz_mps", "ue_speed_mps",
    "ue_heading_sin", "ue_heading_cos", "target_x_m", "target_y_m", "target_z_m",
    "vehicle_count", "nearby_vehicle_count", "traffic_target_count",
    "radio_node_count", "building_count", "mean_vehicle_speed_mps", "elapsed_time_s",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_parquet(path: Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    except ImportError:
        import polars as pl
        return pl.read_parquet(path).to_dicts()


def _write_parquet(path: Path, rows: list[dict]) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist(rows), path)
    except ImportError:
        import polars as pl
        pl.DataFrame(rows).write_parquet(path)


def _json(value, fallback):
    if value is None:
        return fallback
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError, json.JSONDecodeError):
        return fallback


def _float(value, default=0.0) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _safe_float_list(value, length: int, default=0.0) -> list[float]:
    data = _json(value, [])
    out = [_float(v, default) for v in data[:length]] if isinstance(data, list) else []
    return out + [default] * max(0, length - len(out))


from functools import lru_cache

@lru_cache(maxsize=128)
def _committed_bytes(directory, frames):
    return sum(p.stat().st_size for p in Path(directory).glob("frame=*/*.parquet"))

def discover_raw_dataset() -> dict:
    """Inspect completed runs and their real row counts without reading targets."""
    runs, frames_total, paths_total, bytes_total = [], 0, 0, 0
    for run_dir in sorted(RAW_ROOT.glob("run_id=*")):
        manifest_path = run_dir / "run_manifest.json"
        if not manifest_path.exists():
            continue
        try:
            metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if metadata.get("validation", {}).get("status") != "pass":
            continue
        frame_count = int(metadata["frames"])
        path_count = int(metadata["paths"])
        size = _committed_bytes(str(run_dir), frame_count)
        frames_total += frame_count
        paths_total += path_count
        bytes_total += size
        scenario_id = str(metadata.get("scenario_id") or metadata.get("run_id") or run_dir.name)
        profile = str(metadata.get("scenario_profile", "legacy capture"))
        parameters = metadata.get("scenario_parameters") or {}
        group_payload = json.dumps({"profile": profile, "parameters": parameters}, sort_keys=True, separators=(",", ":"))
        split_group_id = hashlib.sha256(group_payload.encode("utf-8")).hexdigest()[:16]
        runs.append({
            "scenario_id": scenario_id,
            "split_group_id": split_group_id,
            "run_id": str(metadata.get("run_id", run_dir.name)),
            "profile": profile,
            "scenario_parameters": parameters,
            "sionna_rt_version": metadata.get("sionna_rt_version", "unknown"),
            "frames": frame_count,
            "path_observations": path_count,
            "radio_node_count": len(metadata.get("active_radio_nodes", [])),
            "target_vehicle_ids": metadata.get("target_vehicle_ids", [metadata.get("target_vehicle_id", "unknown")]),
            "status": metadata.get("validation", {}).get("status", "unknown"),
            "raw_directory": str(run_dir),
        })
    signature_input = "|".join(f"{r['run_id']}:{r['frames']}:{r['path_observations']}" for r in runs)
    signature = hashlib.sha256(signature_input.encode("utf-8")).hexdigest()[:16] if runs else None
    return {
        "raw_directory": str(RAW_ROOT), "scenario_count": len({r["split_group_id"] for r in runs}),
        "frame_count": frames_total, "path_observations": paths_total,
        "bytes": bytes_total, "size_mb": bytes_total / (1024 * 1024),
        "scenarios": runs, "source_signature": signature,
        "training_ready": len({r["split_group_id"] for r in runs}) >= 3,
        "required_scenarios": 3,
        "training_lock_reason": None if len({r["split_group_id"] for r in runs}) >= 3 else f"Need at least 3 distinct scenario configurations for scenario-level train/validation/test splits; found {len({r['split_group_id'] for r in runs})}.",
    }


def _angular_delta(a, b) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def _list_codes(row, key):
    values = _json(row.get(key), [])
    if not isinstance(values, list):
        return []
    return [int(_float(v, 0)) for v in values]


def _object_set(row):
    return {v for v in _list_codes(row, "object_ids_json") if v >= 0}


def _path_match_score(previous: dict, current: dict, dt: float) -> float:
    delay_delta = abs(_float(current.get("delay_s")) - _float(previous.get("delay_s")))
    angle_delta = sum(_angular_delta(_float(current.get(a)), _float(previous.get(a)))
                      for a in ("departure_azimuth_rad", "departure_zenith_rad",
                                "arrival_azimuth_rad", "arrival_zenith_rad"))
    if delay_delta > max(150e-9, dt * .12) or angle_delta > 2.4:
        return math.inf
    score = delay_delta / max(25e-9, dt * .035) + angle_delta / .45
    prev_codes, cur_codes = set(_list_codes(previous, "interaction_types_json")), set(_list_codes(current, "interaction_types_json"))
    prev_codes.discard(0); cur_codes.discard(0)
    if prev_codes != cur_codes:
        score += .35
    prev_objects, cur_objects = _object_set(previous), _object_set(current)
    if prev_objects and cur_objects and not prev_objects.intersection(cur_objects):
        score += .65
    return score


def _assign_tracks(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """One-to-one adjacent-frame matching; path_index is never an identity."""
    by_frame: dict[int, list[dict]] = {}
    for row in rows:
        by_frame.setdefault(int(row["frame_index"]), []).append(row)
    frame_ids = sorted(by_frame)
    serial, decisions = 0, []
    for frame_pos, frame_id in enumerate(frame_ids):
        current = by_frame[frame_id]
        prev_id = frame_ids[frame_pos - 1] if frame_pos else None
        previous = by_frame.get(prev_id, []) if prev_id is not None and frame_id == prev_id + 1 else []
        if not previous:
            for row in current:
                serial += 1
                row["_track_id"] = f"track-{serial:06d}"
                row["_assoc_state"] = "new"
                row["_assoc_confidence"] = 0.0
                decisions.append({"scenario_id": row["_scenario_id"], "trajectory_id": row["_trajectory_id"],
                                  "frame_index": row["frame_index"], "tx_id": row["tx_id"], "rx_id": row["rx_id"],
                                  "path_index": row.get("path_index"), "path_track_id": row["_track_id"],
                                  "state": "new", "confidence": 0.0,
                                  "policy": "one-to-one adjacent-frame delay/angle/interaction/object match"})
            continue
        dt = max(1e-6, _float(current[0].get("timestamp_sim_s")) - _float(previous[0].get("timestamp_sim_s")))
        candidates = []
        per_current = [[] for _ in current]
        per_previous = [[] for _ in previous]
        for ci, crow in enumerate(current):
            for pi, prow in enumerate(previous):
                if str(crow.get("tx_id")) != str(prow.get("tx_id")) or str(crow.get("rx_id")) != str(prow.get("rx_id")) or prow.get("_track_id") is None:
                    continue
                score = _path_match_score(prow, crow, dt)
                if math.isfinite(score):
                    candidates.append((score, ci, pi))
                    per_current[ci].append((score, pi))
                    per_previous[pi].append((score, ci))
        matched_current, matched_previous = set(), set()
        ambiguous_current = set()
        for entries in per_current:
            entries.sort()
        for entries in per_previous:
            entries.sort()
        # Mark close alternatives unknown rather than assigning arbitrary IDs.
        for ci, entries in enumerate(per_current):
            if len(entries) > 1 and entries[1][0] - entries[0][0] < .28:
                ambiguous_current.add(ci)
        for score, ci, pi in sorted(candidates):
            if score > 5.0 or ci in ambiguous_current or ci in matched_current or pi in matched_previous:
                continue
            reverse = per_previous[pi]
            if len(reverse) > 1 and reverse[1][0] - reverse[0][0] < .28:
                ambiguous_current.add(ci)
                continue
            confidence = float(math.exp(-score / 5.0))
            if confidence < MIN_ASSOCIATION_CONFIDENCE:
                continue
            current[ci]["_track_id"] = previous[pi]["_track_id"]
            current[ci]["_assoc_state"] = "continuing"
            current[ci]["_assoc_confidence"] = confidence
            matched_current.add(ci); matched_previous.add(pi)
        for ci, row in enumerate(current):
            if ci in matched_current:
                continue
            serial += 1
            row["_track_id"] = None if ci in ambiguous_current else f"track-{serial:06d}"
            row["_assoc_state"] = "ambiguous" if ci in ambiguous_current else "new"
            row["_assoc_confidence"] = 0.0
        for pi, row in enumerate(previous):
            if pi not in matched_previous:
                decisions.append({"scenario_id": row["_scenario_id"], "trajectory_id": row["_trajectory_id"],
                                  "frame_index": frame_id, "tx_id": row["tx_id"], "rx_id": row["rx_id"],
                                  "path_index": -1, "path_track_id": row["_track_id"],
                                  "state": "missing_observation", "confidence": 0.0,
                                  "policy": "one-frame miss recorded as unobserved; not physical death"})
        for row in current:
            decisions.append({"scenario_id": row["_scenario_id"], "trajectory_id": row["_trajectory_id"],
                              "frame_index": row["frame_index"], "tx_id": row["tx_id"], "rx_id": row["rx_id"],
                              "path_index": row.get("path_index"), "path_track_id": row.get("_track_id"),
                              "state": row["_assoc_state"], "confidence": row["_assoc_confidence"],
                              "policy": "one-to-one adjacent-frame delay/angle/interaction/object match"})
    return rows, decisions


def _context_features(scene: dict, tx_id: str, tx_lookup: dict) -> list[float]:
    target_pos = _safe_float_list(scene.get("target_position_m"), 3)
    target_vel = _safe_float_list(scene.get("target_velocity_mps"), 3)
    # GUI x,z,y is stored in Sionna x,y,z order by acquisition.
    vehicles = _json(scene.get("all_vehicles_json"), [])
    nodes = _json(scene.get("radio_nodes_json"), [])
    traffic = _json(scene.get("traffic_json"), {})
    building = _json(scene.get("buildings_json"), [])
    tx = tx_lookup.get(tx_id)
    if not tx:
        return [float("nan")] * len(CONTEXT_FEATURES)
    tx_pos = [_float(tx.get("x")), _float(tx.get("z")), _float(tx.get("y")) + 1.5]
    rel = [tx_pos[i] - target_pos[i] for i in range(3)]
    speed = math.sqrt(sum(v * v for v in target_vel))
    heading = _float(scene.get("target_heading_rad"))
    nearby = 0
    v_speeds = []
    for vehicle in vehicles if isinstance(vehicles, list) else []:
        vx, vy, vz = _float(vehicle.get("vx")), _float(vehicle.get("vy")), _float(vehicle.get("vz"))
        v_speeds.append(math.sqrt(vx * vx + vy * vy + vz * vz))
        dx = _float(vehicle.get("x")) - target_pos[0]
        dy = _float(vehicle.get("z")) - target_pos[1]
        if math.hypot(dx, dy) < 12:
            nearby += 1
    values = rel + [math.sqrt(sum(v * v for v in rel))] + target_vel + [speed,
        math.sin(heading), math.cos(heading)] + target_pos + [
            float(len(vehicles) if isinstance(vehicles, list) else 0), float(nearby),
            _float(traffic.get("target_count")), float(len(nodes) if isinstance(nodes, list) else 0),
            float(len(building) if isinstance(building, list) else 0),
            float(np.mean(v_speeds)) if v_speeds else 0.0,
            _float(scene.get("timestamp_sim_s")),
        ]
    return values


def _feature_vector(row: dict) -> list[float]:
    delay = max(1e-12, _float(row.get("delay_s")))
    mag = max(1e-15, _float(row.get("coefficient_magnitude")))
    phase = _float(row.get("coefficient_phase_rad"))
    dep_az, dep_el = _float(row.get("departure_azimuth_rad")), _float(row.get("departure_zenith_rad"))
    arr_az, arr_el = _float(row.get("arrival_azimuth_rad")), _float(row.get("arrival_zenith_rad"))
    codes = _list_codes(row, "interaction_types_json")
    objs = _object_set(row)
    codes_nonzero = [c for c in codes if c != 0]
    values = [
        math.log1p(delay * 1e9), _float(row.get("geometric_path_length_m")),
        _float(row.get("coefficient_real")), _float(row.get("coefficient_imag")),
        20.0 * math.log10(mag), math.sin(phase), math.cos(phase),
        _float(row.get("doppler_hz")), math.sin(dep_az), math.cos(dep_az), dep_el / math.pi,
        math.sin(arr_az), math.cos(arr_az), arr_el / math.pi,
        float(len(codes_nonzero)), float(codes[0]) if len(codes) > 0 else 0.0,
        float(codes[1]) if len(codes) > 1 else 0.0,
        float(codes[2]) if len(codes) > 2 else 0.0,
        float(len(objs)), float(row.get("_assoc_confidence", 0.0)),
    ]
    return values


def _load_raw() -> tuple[list[dict], dict, list[dict], list[dict]]:
    discovery = discover_raw_dataset()
    all_rows, scene_rows, run_meta = [], [], []
    for run in discovery["scenarios"]:
        run_dir = Path(run["raw_directory"])
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        scenario_id = run["split_group_id"]
        run_meta.append({**run, "manifest": manifest})
        scenes_by_frame = {}
        for file in sorted(run_dir.glob("frame=*/scene.parquet")):
            for row in _read_parquet(file):
                row["_scenario_id"] = scenario_id
                row["_run_id"] = run["run_id"]
                row["_trajectory_id"] = f"{scenario_id}:ue:{row.get('target_vehicle_id','unknown')}"
                scenes_by_frame[(row["frame_index"], str(row.get("target_vehicle_id", "")))] = row
                scene_rows.append(row)
        for file in sorted(run_dir.glob("frame=*/paths.parquet")):
            for row in _read_parquet(file):
                row["_scenario_id"] = scenario_id
                row["_run_id"] = run["run_id"]
                row["_trajectory_id"] = f"{scenario_id}:ue:{row.get('rx_id','unknown')}"
                row["_scene"] = scenes_by_frame.get((row["frame_index"], str(row.get("rx_id", ""))))
                row["_scene"] = row["_scene"] or scenes_by_frame.get((row["frame_index"], ""))
                all_rows.append(row)
    return all_rows, discovery, run_meta, scene_rows


def _split_scenarios(rows_by_scenario: dict[str, list], seed: int) -> dict[str, list[str]]:
    scenario_ids = sorted(rows_by_scenario)
    random.Random(seed).shuffle(scenario_ids)
    n = len(scenario_ids)
    if n < 3:
        return {"train": [], "validation": [], "test": []}
    if n == 3:
        counts = [1, 1, 1]
    else:
        train_n = max(1, int(round(n * .70)))
        val_n = max(1, int(round(n * .15)))
        if train_n + val_n >= n:
            train_n = n - 2; val_n = 1
        counts = [train_n, val_n, n - train_n - val_n]
    a, b = counts[0], counts[0] + counts[1]
    return {"train": scenario_ids[:a], "validation": scenario_ids[a:b], "test": scenario_ids[b:]}


def _safe_stacks(items, shape, dtype=np.float32):
    return np.stack(items).astype(dtype) if items else np.zeros((0, *shape), dtype=dtype)


def prepare_dataset(config: dict | None = None, progress: Callable | None = None) -> dict:
    config = config or {}
    horizons = tuple(int(v) for v in config.get("horizons", DEFAULT_HORIZONS))
    if not horizons or any(v <= 0 for v in horizons):
        raise ValueError("Prediction horizons must be positive observation offsets.")
    seed = int(config.get("seed", 41))
    if progress: progress({"stage": "discover", "progress": 5, "message": "Discovering completed raw Sionna captures."})
    raw_rows, discovery, run_meta, scene_rows = _load_raw()
    summary = {**discovery, "dataset_schema": DATASET_SCHEMA, "sequence_length": SEQUENCE_LENGTH,
               "prediction_horizons_observations": list(horizons), "path_feature_count": len(PATH_FEATURES),
               "context_feature_count": len(CONTEXT_FEATURES), "association_policy": "one-to-one adjacent-frame matching by delay, wrapped AoA/AoD, interaction codes, and intersected object IDs; ambiguous links masked; one-frame misses recorded as unobserved, not path death"}
    if not raw_rows:
        summary.update(status="no_data", usable_sequences=0, issues=["No completed raw path partitions were found."])
        return summary

    # Only raw records identify observations; legacy path_track_id and
    # association_confidence_heuristic are intentionally ignored.
    seen, deduped, duplicate_count = set(), [], 0
    for row in raw_rows:
        key = (row.get("_run_id"), row.get("frame_index"), row.get("tx_id"), row.get("rx_id"), row.get("path_index"))
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key); deduped.append(row)
    raw_rows = deduped

    # Rebuild associations independently per trajectory and TRP.
    groups: dict[tuple, list[dict]] = {}
    for row in raw_rows:
        groups.setdefault((row["_scenario_id"], row["_trajectory_id"], str(row["tx_id"])), []).append(row)
    association_rows = []
    for group in groups.values():
        group.sort(key=lambda r: (int(r["frame_index"]), int(r.get("path_index", -1))))
        _, decisions = _assign_tracks(group)
        association_rows.extend(decisions)

    by_scenario: dict[str, list[dict]] = {}
    # Attach scene context and actual geometries. Nodes use their live values.
    for row in raw_rows:
        scene = row.get("_scene") or {}
        node_list = _json(scene.get("radio_nodes_json"), [])
        node_lookup = {str(n.get("id")): n for n in node_list if isinstance(n, dict)}
        row["_path_features"] = _feature_vector(row)
        row["_context_features"] = _context_features(scene, str(row["tx_id"]), node_lookup)
        by_scenario.setdefault(row["_scenario_id"], []).append(row)
    scene_frames: dict[tuple[str, str], set[int]] = {}
    for scene in scene_rows:
        scenario_id = str(scene.get("_scenario_id"))
        trajectory_id = f"{scenario_id}:ue:{scene.get('target_vehicle_id','unknown')}"
        scene_frames.setdefault((scenario_id, trajectory_id), set()).add(int(scene["frame_index"]))

    split = _split_scenarios(by_scenario, seed)
    signature = discovery["source_signature"] or "empty"
    output_dir = PREPARED_ROOT / f"{DATASET_SCHEMA.replace('/', '-')}-{signature}"
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_dir / "associations.parquet.meta.json", {"source_signature": signature, "note": "The raw association files are preserved; rebuilt associations are emitted as a versioned derived artifact."})
    _write_parquet(output_dir / "associations.parquet", association_rows)
    summary["raw_duplicates_dropped"] = duplicate_count
    summary["rebuilt_associations"] = {
        "continuing": sum(r["state"] == "continuing" for r in association_rows),
        "new": sum(r["state"] == "new" for r in association_rows),
        "ambiguous": sum(r["state"] == "ambiguous" for r in association_rows),
        "missing_observation": sum(r["state"] == "missing_observation" for r in association_rows),
    }
    summary["scenario_split"] = split
    summary["split_status"] = "ready" if all(split.values()) else "insufficient_scenarios"
    summary["output_directory"] = str(output_dir)
    summary["issues"] = []
    # Temporal samples are grouped by reconstructed path track. No raw index
    # is used as an identity. Histories are right-padded and separately masked.
    track_rows: dict[tuple, list[dict]] = {}
    for row in raw_rows:
        if row.get("_track_id") is None or row.get("_assoc_state") == "ambiguous":
            continue
        key = (row["_scenario_id"], row["_trajectory_id"], str(row["tx_id"]), row["_track_id"])
        track_rows.setdefault(key, []).append(row)
    samples = []
    for (scenario_id, trajectory_id, tx_id, track_id), track in track_rows.items():
        track.sort(key=lambda r: int(r["frame_index"]))
        frame_map = {int(r["frame_index"]): r for r in track}
        all_frame_ids = sorted(scene_frames.get((scenario_id, trajectory_id), set()))
        frame_set = set(all_frame_ids)
        for anchor_pos, anchor in enumerate(track):
            history = track[max(0, anchor_pos - SEQUENCE_LENGTH + 1):anchor_pos + 1]
            if len(history) < MIN_HISTORY:
                continue
            anchor_frame = int(anchor["frame_index"])
            surv = np.zeros(len(horizons), dtype=np.float32)
            surv_mask = np.zeros(len(horizons), dtype=np.float32)
            quality_db = np.zeros(len(horizons), dtype=np.float32)
            quality_mask = np.zeros(len(horizons), dtype=np.float32)
            target_status = []
            for hi, offset in enumerate(horizons):
                target_frame = anchor_frame + offset
                future = frame_map.get(target_frame)
                if future is not None and (future.get("_assoc_state") == "new" or _float(future.get("_assoc_confidence")) >= MIN_ASSOCIATION_CONFIDENCE):
                    surv[hi] = 1.0; surv_mask[hi] = 1.0
                    quality_db[hi] = 20.0 * math.log10(max(1e-15, _float(future.get("coefficient_magnitude"))))
                    quality_mask[hi] = 1.0
                    target_status.append("reliably_observed")
                else:
                    confirmation_frames = [target_frame, target_frame + 1, target_frame + 2]
                    complete = all(f in frame_set for f in confirmation_frames)
                    has_ambiguous = any(r.get("_assoc_state") == "ambiguous" and int(r["frame_index"]) in confirmation_frames
                                        and str(r.get("tx_id")) == tx_id for r in raw_rows
                                        if r["_scenario_id"] == scenario_id and r["_trajectory_id"] == trajectory_id)
                    reappeared = any(f in frame_map for f in confirmation_frames)
                    if complete and not has_ambiguous and not reappeared:
                        surv[hi] = 0.0; surv_mask[hi] = 1.0
                        target_status.append("not_observed_3_snapshots")
                    else:
                        target_status.append("uncertain_or_right_censored")
            if not np.any(surv_mask) and not np.any(quality_mask):
                continue
            px = np.zeros((SEQUENCE_LENGTH, len(PATH_FEATURES)), dtype=np.float32)
            cx = np.zeros((SEQUENCE_LENGTH, len(CONTEXT_FEATURES)), dtype=np.float32)
            pm = np.zeros(SEQUENCE_LENGTH, dtype=np.float32)
            cm = np.zeros(SEQUENCE_LENGTH, dtype=np.float32)
            tm = np.zeros(SEQUENCE_LENGTH, dtype=np.float32)
            for ti, hist_row in enumerate(history):
                px[ti] = np.asarray(hist_row["_path_features"], dtype=np.float32)
                context = np.asarray(hist_row["_context_features"], dtype=np.float32)
                valid_context = bool(np.isfinite(context).all())
                cx[ti] = np.nan_to_num(context, nan=0.0, posinf=0.0, neginf=0.0)
                pm[ti] = 1.0; cm[ti] = float(valid_context); tm[ti] = 1.0
            samples.append({"scenario_id": scenario_id, "trajectory_id": trajectory_id,
                            "tx_id": tx_id, "path_track_id": track_id,
                            "anchor_frame": anchor_frame, "path_sequence": px,
                            "context_sequence": cx, "path_mask": pm,
                            "context_mask": cm, "temporal_mask": tm,
                            "survival_targets": surv, "survival_mask": surv_mask,
                            "quality_targets_db": quality_db, "quality_mask": quality_mask,
                            "target_status": target_status})
    summary["usable_sequences"] = len(samples)
    summary["split_counts"] = {}
    if len(split["train"]) == 0 or len(split["validation"]) == 0 or len(split["test"]) == 0:
        summary["status"] = "needs_scenarios"
        summary["split_status"] = "insufficient_scenarios"
        summary["issues"].append("Scenario-level train/validation/test split requires at least three distinct completed captures. Sequence inspection is available, but no training split was created.")
        atomic_write_json(output_dir / "inspection_summary.json", summary)
        if progress: progress({"stage": "complete", "progress": 100, "message": summary["issues"][0]})
        return summary
    if len(split["train"]) == 0 or len(split["validation"]) == 0 or len(split["test"]) == 0:
        summary["status"] = "needs_scenarios"
        summary["split_status"] = "insufficient_scenarios"
        summary["issues"].append("Scenario-level train/validation/test split requires at least three distinct completed captures. Sequence inspection is available, but no training split was created.")
        atomic_write_json(output_dir / "inspection_summary.json", summary)
        if progress: progress({"stage": "complete", "progress": 100, "message": summary["issues"][0]})
        return summary
    if not samples:
        summary["status"] = "no_usable_sequences"
        summary["issues"].append("No path tracks have enough history and observed future targets for the configured horizons.")
        atomic_write_json(output_dir / "inspection_summary.json", summary)
        return summary

    assignment = {sid: split_name for split_name, ids in split.items() for sid in ids}
    sample_splits = {k: [s for s in samples if assignment.get(s["scenario_id"]) == k] for k in ("train", "validation", "test")}
    summary["split_counts"] = {k: len(v) for k, v in sample_splits.items()}
    if any(not sample_splits[k] for k in sample_splits):
        summary["status"] = "needs_more_sequences"
        summary["issues"].append("Every scenario split must contain at least one fully labeled sequence.")
        atomic_write_json(output_dir / "inspection_summary.json", summary)
        return summary

    # Train-only normalization; held-out subsets never contribute statistics.
    train_path = np.concatenate([s["path_sequence"][s["path_mask"] > 0] for s in sample_splits["train"]], axis=0)
    train_context = np.concatenate([s["context_sequence"][s["context_mask"] > 0] for s in sample_splits["train"]], axis=0)
    train_quality = np.concatenate([s["quality_targets_db"][s["quality_mask"] > 0] for s in sample_splits["train"]])
    path_mean, path_std = train_path.mean(axis=0), train_path.std(axis=0)
    context_mean, context_std = train_context.mean(axis=0), train_context.std(axis=0)
    path_std[path_std < 1e-6] = 1.0; context_std[context_std < 1e-6] = 1.0
    quality_mean = float(train_quality.mean()) if train_quality.size else 0.0
    quality_std = float(train_quality.std()) if train_quality.size else 1.0
    quality_std = quality_std if quality_std >= 1e-6 else 1.0
    normalization = {"path_feature_names": PATH_FEATURES, "context_feature_names": CONTEXT_FEATURES,
                     "path_mean": path_mean.tolist(), "path_std": path_std.tolist(),
                     "context_mean": context_mean.tolist(), "context_std": context_std.tolist(),
                     "quality_target_mean_db": quality_mean, "quality_target_std_db": quality_std,
                     "fit_subset": "train only"}
    (output_dir / "splits").mkdir(exist_ok=True)
    for split_name, split_samples in sample_splits.items():
        npz = {
            "path_sequence": np.stack([s["path_sequence"] for s in split_samples]),
            "context_sequence": np.stack([s["context_sequence"] for s in split_samples]),
            "path_mask": np.stack([s["path_mask"] for s in split_samples]),
            "context_mask": np.stack([s["context_mask"] for s in split_samples]),
            "temporal_mask": np.stack([s["temporal_mask"] for s in split_samples]),
            "survival_targets": np.stack([s["survival_targets"] for s in split_samples]),
            "survival_mask": np.stack([s["survival_mask"] for s in split_samples]),
            "quality_targets_db": np.stack([s["quality_targets_db"] for s in split_samples]),
            "quality_mask": np.stack([s["quality_mask"] for s in split_samples]),
            "scenario_id": np.asarray([s["scenario_id"] for s in split_samples], dtype="U128"),
            "trajectory_id": np.asarray([s["trajectory_id"] for s in split_samples], dtype="U160"),
            "tx_id": np.asarray([s["tx_id"] for s in split_samples], dtype="U32"),
            "path_track_id": np.asarray([s["path_track_id"] for s in split_samples], dtype="U64"),
            "anchor_frame": np.asarray([s["anchor_frame"] for s in split_samples], dtype=np.int32),
        }
        # Apply feature normalization from the train-only statistics.
        npz["path_sequence"] = np.clip((npz["path_sequence"] - path_mean) / path_std, -12, 12).astype(np.float32)
        npz["context_sequence"] = np.clip((npz["context_sequence"] - context_mean) / context_std, -12, 12).astype(np.float32)
        npz["quality_targets"] = ((npz["quality_targets_db"] - quality_mean) / quality_std).astype(np.float32)
        np.savez_compressed(output_dir / "splits" / f"{split_name}.npz", **npz)
    _write_parquet(output_dir / "associations.parquet", association_rows)
    summary.update(status="ready", normalization=normalization,
                   scenario_split={"strategy": "scenario-level, deterministic seed", "seed": seed, **split},
                   horizon_policy={"offset_unit": "completed observations", "horizons": list(horizons),
                                   "positive": "same reconstructed path group is observed and reliably associated at the exact future offset",
                                   "negative": "group is absent at the horizon and next two complete snapshots; means not observed, not physical death",
                                   "unknown": "ambiguous association, a short miss that may reappear, or insufficient future snapshots; excluded by loss masks"},
                   target_definition={"quality": "20*log10(|complex path coefficient|), dB relative to Sionna's field coefficient; not dBm and not absolute received power", "survival": "continued observation and reliable adjacent-snapshot association of a radio-resolvable path group"},
                   num_horizons=len(horizons), issues=[])
    atomic_write_json(output_dir / "prepared_manifest.json", summary)
    if progress: progress({"stage": "complete", "progress": 100, "message": f"Prepared {len(samples)} path-group sequences."})
    return summary


def atomic_write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
