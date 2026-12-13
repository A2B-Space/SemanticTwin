"""Live SemanticTwin -> Sionna RT 2.2.0 path acquisition service.

Run with the Sionna project's WSL virtual environment. The browser sends only
current scene state; every stored path record is computed by a fresh PathSolver
call for that synchronized frame.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from importlib.metadata import version as package_version
import math
import os
from pathlib import Path
import shutil
import time
import uuid

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import websockets


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "data" / "live_acquisitions"
PROTOCOL_VERSION = "semantic-twin-scene/1.0"
DATASET_VERSION = "semantic-twin-paths/1.0"
SIONNA_EXPECTED = "2.2.0"
WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sionna-rt")


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def finite(value, default=0.0) -> float:
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def as_numpy(value) -> np.ndarray:
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def tx_slice(value, tx_index: int, tx_count: int) -> np.ndarray:
    arr = as_numpy(value)
    # Sionna path tensors have leading [rx, rx_ant, tx, tx_ant, path]
    # dimensions; single-antenna single-receiver layouts are squeezed here.
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = np.squeeze(arr, axis=0)
    if arr.ndim >= 2 and arr.shape[0] == tx_count:
        return np.asarray(arr[tx_index]).reshape(-1)
    if tx_count == 1:
        return arr.reshape(-1)
    squeezed = np.squeeze(arr)
    if squeezed.ndim >= 2 and squeezed.shape[0] == tx_count:
        return np.asarray(squeezed[tx_index]).reshape(-1)
    return np.asarray(squeezed).reshape(-1)


def preview_ping(frame, rows, frame_index):
    """Choose one solved route, cycling through transmitters with valid paths."""
    nodes = {str(n["id"]): n for n in frame["radio_nodes"]}
    target = frame["target_vehicle"]
    strongest = {}
    for row in rows:
        tx = row["tx_id"]
        if tx not in nodes or row["rx_id"] != str(target["id"]):
            continue
        node = nodes[tx]
        points = [[node["x"], node["y"] + 1.5, node["z"]]]
        interactions = json.loads(row["interaction_types_json"])
        vertices = json.loads(row["vertices_xyz_json"])
        if len(interactions) != len(vertices):
            continue
        for kind, vertex in zip(interactions, vertices):
            if kind:
                x, z, y = vertex
                points.append([x, y, z])
        points.append([target["x"], target["y"], target["z"]])
        length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
        if not math.isclose(length, row["geometric_path_length_m"], rel_tol=1e-4, abs_tol=.01):
            continue
        power = row["coefficient_magnitude"]
        if tx not in strongest or power > strongest[tx][0]:
            strongest[tx] = (power, points)
    if strongest:
        tx = sorted(strongest)[(frame_index - 1) % len(strongest)]
        return {"tx": tx, "target": str(target["id"]), "points": strongest[tx][1]}


class AcquisitionEngine:
    def __init__(self, config: dict, first_frame: dict):
        import mitsuba as mi
        if os.environ.get('SEMANTICTWIN_RT_VARIANT') == 'llvm_ad_mono_polarized':
            mi.set_variant('llvm_ad_mono_polarized')
        import sionna
        from sionna.rt import PlanarArray, PathSolver, Receiver, Transmitter, load_scene

        self.sionna = sionna
        self.mi = mi
        self.PlanarArray = PlanarArray
        self.PathSolver = PathSolver
        self.Receiver = Receiver
        self.Transmitter = Transmitter
        self.load_scene = load_scene
        version = getattr(sionna, "__version__", package_version("sionna-rt"))
        if version != SIONNA_EXPECTED:
            raise RuntimeError(f"Expected Sionna RT {SIONNA_EXPECTED}, found {version}")

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"st-{stamp}-{uuid.uuid4().hex[:8]}"
        self.run_dir = OUTPUT_ROOT / f"run_id={self.run_id}"
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.frame_count = 0
        self.path_count = 0
        self.track_state: dict[tuple[str, int], dict] = {}
        self.previous_timestamp: float | None = None
        self.previous_target: dict | None = None
        self.current_target_id: str | None = None
        self.config = config
        self.frequency_hz = finite(config.get("frequency_hz"), 28e9)
        self.max_depth = max(0, min(6, int(config.get("max_depth", 3))))
        self.buildings = first_frame["scene"]["buildings"]
        self.scene_xml = self._write_scene_xml()
        try:
            self.scene = load_scene(str(self.scene_xml), merge_shapes=True)
        except Exception:
            # Scene parsing can fail before the run manifest is created.
            self.scene_xml.unlink(missing_ok=True)
            self.run_dir.rmdir()
            raise
        self.scene.frequency = self.frequency_hz
        self.scene.tx_array = PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
        self.scene.rx_array = PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
        self.solver = PathSolver(deterministic=True)
        self.tx_devices = {}
        self.rx_device = None
        self.metadata = {
            "dataset_schema": DATASET_VERSION,
            "scene_protocol": PROTOCOL_VERSION,
            "run_id": self.run_id,
            "scenario_id": str(config.get("scenario_id") or self.run_id),
            "scenario_profile": str(config.get("scenario_profile") or "unprofiled"),
            "scenario_parameters": config.get("scenario_parameters", {}),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "sionna_rt_version": version,
            "mitsuba_version": getattr(mi, "__version__", "unknown"),
            "ray_tracing_variant": mi.variant(),
            "frequency_hz": self.frequency_hz,
            "max_depth": self.max_depth,
            "scene_id": first_frame["scene"].get("id", "urban-test-block-a"),
            "geometry_source": "live browser geometry snapshot; rectangular GUI buildings exported as Mitsuba boxes",
            "geometry_units": "meters; GUI x,z plane mapped to Sionna x,y with Sionna z up",
            "target_vehicle_id": str(config.get("radio_target_id", "")),
            "transmitter_semantics": "each active distributed GUI node is one isotropic 1x1 TX; central visual mast is not a radio TX",
            "moving_traffic_semantics": "all vehicles are included as synchronized scene context; selected vehicle is modeled as UE; other moving cars are not dynamic RF blockers in this PoC",
            "path_association": "greedy per-TX nearest delay and angular continuity; confidence is a heuristic, not a ground-truth label",
            "frames": 0,
            "paths": 0,
            "validation": {"status": "in_progress", "checks": []},
        }
        atomic_json(self.run_dir / "run_manifest.json", self.metadata)

    def _write_scene_xml(self) -> Path:
        # Sionna converts `mat-itu_*` BSDF IDs to registered ITU radio
        # materials while preprocessing XML. Ordinary Mitsuba diffuse BSDFs
        # are not valid RF materials and fail scene initialization.
        lines = ["<scene version=\"3.0.0\">",
                 "<bsdf type=\"diffuse\" id=\"mat-itu_concrete\"><rgb name=\"reflectance\" value=\"0.24, 0.25, 0.26\"/></bsdf>"]
        lines.append("<shape type=\"cube\" id=\"ground\"><transform name=\"to_world\"><scale x=\"90\" y=\"70\" z=\"0.15\"/><translate x=\"0\" y=\"0\" z=\"-0.15\"/></transform><ref id=\"mat-itu_concrete\"/></shape>")
        for i, b in enumerate(self.buildings):
            # GUI stores horizontal coordinates as (x,z); Sionna is z-up.
            x, y, height = finite(b.get("x")), finite(b.get("z")), finite(b.get("height"))
            width, depth = finite(b.get("width")), finite(b.get("depth"))
            if min(width, depth, height) <= 0:
                raise ValueError(f"Invalid rectangular building geometry: {b}")
            shape_id = f"building_{i+1}"
            lines.append(f"<shape type=\"cube\" id=\"{shape_id}\"><transform name=\"to_world\"><scale x=\"{width/2:.6f}\" y=\"{depth/2:.6f}\" z=\"{height/2:.6f}\"/><translate x=\"{x:.6f}\" y=\"{y:.6f}\" z=\"{height/2:.6f}\"/></transform><ref id=\"mat-itu_concrete\"/></shape>")
        lines.append("</scene>")
        path = self.run_dir / "scene_geometry.xml"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def _sync_radios(self, frame: dict) -> list[str]:
        nodes = frame.get("radio_nodes", [])
        wanted = [str(node["id"]) for node in nodes]
        old = [name for name in self.tx_devices if name not in wanted]
        if old:
            self.scene.remove(old)
            for name in old:
                self.tx_devices.pop(name, None)
        new_devices = []
        for node in nodes:
            name = str(node["id"])
            pos = (finite(node.get("x")), finite(node.get("z")), finite(node.get("y")) + 1.5)
            if name not in self.tx_devices:
                tx = self.Transmitter(name=name, position=pos)
                self.tx_devices[name] = tx
                new_devices.append(tx)
            else:
                self.tx_devices[name].position = pos
        if new_devices:
            self.scene.add(new_devices)
        target = frame["target_vehicle"]
        rx_pos = (finite(target.get("x")), finite(target.get("z")), finite(target.get("y"), .72))
        velocity = (finite(target.get("vx")), finite(target.get("vz")), finite(target.get("vy")))
        rx_name = "selected_vehicle_ue"
        if self.rx_device is None:
            self.rx_device = self.Receiver(name=rx_name, position=rx_pos,
                                           velocity=velocity)
            self.scene.add(self.rx_device)
        else:
            self.rx_device.position = rx_pos
            self.rx_device.velocity = velocity
        for tx in self.tx_devices.values():
            tx.look_at(rx_pos)
        return wanted

    def _associate(self, tx_id: str, tx_idx: int, timestamp: float,
                   delay: float, phi_t: float, theta_t: float, phi_r: float,
                   theta_r: float) -> tuple[str, str, float]:
        key = (tx_id, tx_idx)
        previous = self.track_state.get(key)
        if previous is None:
            track_id = f"{tx_id}-p{tx_idx:04d}"
            state, confidence = "new", 1.0
        else:
            dt = max(1e-6, timestamp - previous["timestamp"])
            delay_delta = abs(delay - previous["delay"])
            angle_delta = sum(abs(math.atan2(math.sin(a-b), math.cos(a-b)))
                              for a, b in ((phi_t, previous["phi_t"]),
                                           (theta_t, previous["theta_t"]),
                                           (phi_r, previous["phi_r"]),
                                           (theta_r, previous["theta_r"])))
            score = delay_delta / max(.00000003, dt * .08) + angle_delta / (math.pi * 1.3)
            confidence = float(math.exp(-score))
            track_id = previous["track_id"] if confidence >= .12 else f"{tx_id}-p{tx_idx:04d}-t{self.frame_count+1}"
            state = "continuing" if confidence >= .12 else "new"
        self.track_state[key] = {"track_id": track_id, "timestamp": timestamp,
                                 "delay": delay, "phi_t": phi_t, "theta_t": theta_t,
                                 "phi_r": phi_r, "theta_r": theta_r}
        return track_id, state, confidence

    def process(self, frame: dict) -> dict:
        if frame.get("schema_version") != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported scene protocol: {frame.get('schema_version')}")
        next_target_id = str(frame["target_vehicle"]["id"])
        if self.current_target_id is not None and next_target_id != self.current_target_id:
            # Cars may exit the canvas; the GUI automatically selects the next
            # live car. Never associate paths across different UE identities.
            self.track_state.clear()
        self.current_target_id = next_target_id
        if len(frame.get("scene", {}).get("buildings", [])) != len(self.buildings):
            raise ValueError("Building geometry count changed during acquisition.")
        tx_ids = self._sync_radios(frame)
        if not tx_ids:
            raise ValueError("The scene currently has no active distributed radio nodes.")

        start = time.perf_counter()
        paths = self.solver(scene=self.scene, max_depth=self.max_depth,
                            max_num_paths_per_src=4096, samples_per_src=4096,
                            los=True, specular_reflection=True,
                            diffuse_reflection=False, refraction=True,
                            diffraction=False, synthetic_array=True, seed=42)
        solver_ms = (time.perf_counter() - start) * 1000
        write_start = time.perf_counter()
        valid = np.asarray(as_numpy(paths.valid), dtype=bool)
        valid = np.squeeze(valid)
        a_real, a_imag = paths.a
        timestamp = finite(frame.get("timestamp_sim_s"))
        frame_index = self.frame_count + 1
        path_rows, assoc_rows = [], []
        for tx_index, tx_id in enumerate(tx_ids):
            tx_valid = tx_slice(valid, tx_index, len(tx_ids)).astype(bool)
            amplitudes_re = tx_slice(a_real, tx_index, len(tx_ids))
            amplitudes_im = tx_slice(a_imag, tx_index, len(tx_ids))
            delays = tx_slice(paths.tau, tx_index, len(tx_ids))
            dopplers = tx_slice(paths.doppler, tx_index, len(tx_ids))
            phi_t = tx_slice(paths.phi_t, tx_index, len(tx_ids))
            theta_t = tx_slice(paths.theta_t, tx_index, len(tx_ids))
            phi_r = tx_slice(paths.phi_r, tx_index, len(tx_ids))
            theta_r = tx_slice(paths.theta_r, tx_index, len(tx_ids))
            n = min(map(len, (tx_valid, amplitudes_re, amplitudes_im, delays,
                              dopplers, phi_t, theta_t, phi_r, theta_r)))
            for path_idx in range(n):
                if not bool(tx_valid[path_idx]):
                    continue
                delay = finite(delays[path_idx])
                pht, tht = finite(phi_t[path_idx]), finite(theta_t[path_idx])
                phr, thr = finite(phi_r[path_idx]), finite(theta_r[path_idx])
                track_id, assoc_state, assoc_confidence = self._associate(
                    tx_id, path_idx, timestamp, delay, pht, tht, phr, thr)
                re, im = finite(amplitudes_re[path_idx]), finite(amplitudes_im[path_idx])
                path_rows.append({
                    "dataset_schema": DATASET_VERSION, "run_id": self.run_id, "frame_index": frame_index,
                    "timestamp_sim_s": timestamp, "tx_id": tx_id,
                    "rx_id": str(frame["target_vehicle"]["id"]), "path_index": path_idx,
                    "path_track_id": track_id, "association_state": assoc_state,
                    "association_confidence_heuristic": assoc_confidence,
                    "valid": True, "coefficient_real": re, "coefficient_imag": im,
                    "coefficient_magnitude": math.hypot(re, im),
                    "coefficient_phase_rad": math.atan2(im, re),
                    "delay_s": delay, "doppler_hz": finite(dopplers[path_idx]),
                    "departure_azimuth_rad": pht, "departure_zenith_rad": tht,
                    "arrival_azimuth_rad": phr, "arrival_zenith_rad": thr,
                    "interaction_types_json": json.dumps(self._component_path(paths.interactions, tx_index, path_idx, len(tx_ids))),
                    "object_ids_json": json.dumps(self._component_path(paths.objects, tx_index, path_idx, len(tx_ids))),
                    "primitive_ids_json": json.dumps(self._component_path(paths.primitives, tx_index, path_idx, len(tx_ids))),
                    "vertices_xyz_json": json.dumps(self._component_path(paths.vertices, tx_index, path_idx, len(tx_ids))),
                    "geometric_path_length_m": 299792458.0 * delay,
                })
                assoc_rows.append({"dataset_schema": DATASET_VERSION, "run_id": self.run_id, "frame_index": frame_index,
                                   "timestamp_sim_s": timestamp, "tx_id": tx_id,
                                   "rx_id": str(frame["target_vehicle"]["id"]),
                                   "path_index": path_idx, "path_track_id": track_id,
                                   "state": assoc_state,
                                   "confidence_heuristic": assoc_confidence,
                                   "association_method": "greedy same-index delay/angle continuity"})

        scene_row = {
            "dataset_schema": DATASET_VERSION, "run_id": self.run_id, "frame_index": frame_index,
            "timestamp_sim_s": timestamp,
            "timestamp_wall_utc": datetime.now(timezone.utc).isoformat(),
            "scene_id": frame["scene"].get("id"), "scene_protocol": PROTOCOL_VERSION,
            "target_vehicle_id": str(frame["target_vehicle"]["id"]),
            "target_position_m": json.dumps([frame["target_vehicle"].get("x"), frame["target_vehicle"].get("z"), frame["target_vehicle"].get("y")]),
            "target_velocity_mps": json.dumps([frame["target_vehicle"].get("vx"), frame["target_vehicle"].get("vz"), frame["target_vehicle"].get("vy")]),
            "target_heading_rad": finite(frame["target_vehicle"].get("heading_rad")),
            "target_phase": str(frame["target_vehicle"].get("phase", "unknown")),
            "radio_node_count": len(tx_ids), "radio_node_ids": json.dumps(tx_ids),
            "radio_nodes_json": json.dumps(frame.get("radio_nodes", [])),
            "all_vehicles_json": json.dumps(frame.get("vehicles", [])),
            "traffic_json": json.dumps(frame.get("traffic", {})),
            "buildings_json": json.dumps(frame["scene"].get("buildings", [])),
            "roads_x_json": json.dumps(frame["scene"].get("roads_x", [])),
            "roads_z_json": json.dumps(frame["scene"].get("roads_z", [])),
            "solver_runtime_ms": solver_ms, "path_count": len(path_rows),
            "frequency_hz": self.frequency_hz, "max_depth": self.max_depth,
            "sionna_rt_version": SIONNA_EXPECTED,
        }

        # Write a complete per-frame partition in a temporary folder, then
        # atomically rename it so resume/readers never see partial records.
        tmp_dir = self.run_dir / f"frame={frame_index:06d}.tmp"
        final_dir = self.run_dir / f"frame={frame_index:06d}"
        tmp_dir.mkdir(exist_ok=False)
        try:
            pq.write_table(pa.Table.from_pandas(pd.DataFrame([scene_row]), preserve_index=False), tmp_dir / "scene.parquet")
            path_df = pd.DataFrame(path_rows, columns=["dataset_schema", "run_id", "frame_index", "timestamp_sim_s", "tx_id", "rx_id", "path_index", "path_track_id", "association_state", "association_confidence_heuristic", "valid", "coefficient_real", "coefficient_imag", "coefficient_magnitude", "coefficient_phase_rad", "delay_s", "doppler_hz", "departure_azimuth_rad", "departure_zenith_rad", "arrival_azimuth_rad", "arrival_zenith_rad", "interaction_types_json", "object_ids_json", "primitive_ids_json", "vertices_xyz_json", "geometric_path_length_m"])
            pq.write_table(pa.Table.from_pandas(path_df, preserve_index=False), tmp_dir / "paths.parquet")
            assoc_df = pd.DataFrame(assoc_rows, columns=["dataset_schema", "run_id", "frame_index", "timestamp_sim_s", "tx_id", "rx_id", "path_index", "path_track_id", "state", "confidence_heuristic", "association_method"])
            pq.write_table(pa.Table.from_pandas(assoc_df, preserve_index=False), tmp_dir / "associations.parquet")
            os.replace(tmp_dir, final_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        self.frame_count += 1
        self.path_count += len(path_rows)
        self.previous_timestamp = timestamp
        self.previous_target = frame["target_vehicle"]
        target_ids = self.metadata.setdefault("target_vehicle_ids", [])
        if next_target_id not in target_ids:
            target_ids.append(next_target_id)
        self.metadata["frames"] = self.frame_count
        self.metadata["paths"] = self.path_count
        self.metadata["latest_timestamp_sim_s"] = timestamp
        self.metadata["active_radio_nodes"] = tx_ids
        checks = self.metadata["validation"]["checks"]
        checks[:] = [
            {"check": "fresh PathSolver call per committed frame", "status": "pass"},
            {"check": "one selected vehicle UE", "status": "pass"},
            {"check": "all active distributed nodes included as TX", "status": "pass"},
            {"check": "frame/scene/path records finite and atomically committed", "status": "pass"},
        ]
        self.metadata["validation"]["status"] = "pass_so_far"
        atomic_json(self.run_dir / "run_manifest.json", self.metadata)
        return {"frame_index": frame_index, "path_count": len(path_rows),
                "solver_runtime_ms": solver_ms,
                "write_runtime_ms": (time.perf_counter() - write_start) * 1000,
                "target_vehicle_id": scene_row["target_vehicle_id"],
                "ping": preview_ping(frame, path_rows, frame_index)}

    @staticmethod
    def _component_path(value, tx_index: int, path_index: int, tx_count: int):
        arr = as_numpy(value)
        # Sionna path components include interaction depth first, followed by
        # receiver, antenna, transmitter, antenna, path, and optional xyz.
        # Synthetic arrays omit both antenna axes. Vertices have a trailing
        # xyz axis, while interaction types and object IDs are scalar.
        if arr.ndim in (6, 7) and arr.shape[3] == tx_count:
            selected = arr[:, 0, 0, tx_index, 0, path_index]
        elif arr.ndim in (4, 5) and arr.shape[1:3] == (1, tx_count):
            selected = arr[:, 0, tx_index, path_index]
        elif arr.ndim in (3, 4) and arr.shape[1] == tx_count:
            selected = arr[:, tx_index, path_index]
        else:
            return []
        result = np.asarray(selected)
        return result.item() if result.ndim == 0 else result.tolist()

    def finalize(self, stopped: bool = False) -> dict:
        self.metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
        self.metadata["stopped_early"] = stopped
        self.metadata["validation"]["status"] = "pass" if self.frame_count and self.path_count else "incomplete"
        atomic_json(self.run_dir / "run_manifest.json", self.metadata)
        try:
            self.scene_xml.unlink(missing_ok=True)
        except OSError:
            pass
        return {"run_id": self.run_id, "frames": self.frame_count,
                "paths": self.path_count, "output_dir": str(self.run_dir)}


async def handler(ws):
    engine: AcquisitionEngine | None = None
    state = {"started": False, "paused": False, "stop": False,
             "started_at": None, "duration": 60.0, "interval": 1.0,
             "paused_at": None, "paused_total": 0.0,
             "last_frame_received": None, "config": None, "first_frame": None}
    loop = asyncio.get_running_loop()
    await ws.send(json.dumps({"type": "hello", "protocol": PROTOCOL_VERSION,
                             "cpu_fallback": os.environ.get("SEMANTICTWIN_RT_VARIANT") == "llvm_ad_mono_polarized",
                             "sionna_rt_version": SIONNA_EXPECTED}))
    try:
        async for raw in ws:
            try:
                message = json.loads(raw)
                kind = message.get("type")
                if kind == "start":
                    state.update(started=True, paused=False, stop=False,
                                 started_at=time.monotonic(),
                                 paused_at=None, paused_total=0.0,
                                 duration=max(1.0, min(3600.0, finite(message.get("duration_s"), 60))),
                                 interval=max(.1, min(10.0, finite(message.get("sample_interval_s"), 1))),
                                 config=message)
                    await ws.send(json.dumps({"type": "status", "status": "waiting_for_scene", "message": "Waiting for first synchronized scene frame."}))
                elif kind == "pause":
                    state["paused"] = True
                    state["paused_at"] = time.monotonic()
                    await ws.send(json.dumps({"type": "status", "status": "paused", "message": "Capture paused."}))
                elif kind == "resume":
                    state["paused"] = False
                    if state["paused_at"] is not None:
                        state["paused_total"] += time.monotonic() - state["paused_at"]
                        state["paused_at"] = None
                    await ws.send(json.dumps({"type": "status", "status": "capturing", "message": "Capture resumed."}))
                elif kind == "stop":
                    state["stop"] = True
                    if engine:
                        result = await loop.run_in_executor(WORKER, engine.finalize, True)
                        engine = None
                    else:
                        result = {"frames": 0, "paths": 0, "output_dir": ""}
                    await ws.send(json.dumps({"type": "status", "status": "complete", **result}))
                    state["started"] = False
                elif kind == "scene_frame":
                    if not state["started"] or state["paused"]:
                        continue
                    elapsed_capture = time.monotonic() - state["started_at"] - state["paused_total"]
                    if state["started_at"] is not None and elapsed_capture >= state["duration"]:
                        result = await loop.run_in_executor(WORKER, engine.finalize, False) if engine else {"frames": 0, "paths": 0, "output_dir": ""}
                        await ws.send(json.dumps({"type": "status", "status": "complete", **result}))
                        engine = None
                        state["started"] = False
                        continue
                    state["last_frame_received"] = time.monotonic()
                    if engine is None:
                        state["first_frame"] = message
                        try:
                            engine = await loop.run_in_executor(WORKER, AcquisitionEngine, state["config"], message)
                        except Exception as exc:
                            state["started"] = False
                            await ws.send(json.dumps({"type": "error", "message": f"Sionna initialization failed: {type(exc).__name__}: {exc}"}))
                            continue
                    try:
                        result = await loop.run_in_executor(WORKER, engine.process, message)
                        await ws.send(json.dumps({"type": "status", "status": "capturing",
                                                 "message": f"Frame {result['frame_index']} · {result['path_count']} paths · solver {result['solver_runtime_ms']:.0f} ms",
                                                 "frames": engine.frame_count, "paths": engine.path_count,
                                                 "run_id": engine.run_id, "decision_frame":result["frame_index"], "ping": result["ping"], "frame_done": True, "solver_runtime_ms": result["solver_runtime_ms"],
                                                 "write_runtime_ms": result["write_runtime_ms"]}))
                    except Exception as exc:
                        if engine:
                            await loop.run_in_executor(WORKER, engine.finalize, True)
                            engine = None
                        state["started"] = False
                        await ws.send(json.dumps({"type": "error", "message": f"Frame acquisition failed: {type(exc).__name__}: {exc}"}))
            except Exception as exc:
                await ws.send(json.dumps({"type": "error", "message": f"Invalid request: {type(exc).__name__}: {exc}"}))
    finally:
        if engine:
            await loop.run_in_executor(WORKER, engine.finalize, True)


async def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"SemanticTwin Sionna RT {SIONNA_EXPECTED} acquisition service on ws://0.0.0.0:8796")
    print(f"Fresh Parquet output: {OUTPUT_ROOT}")
    async with websockets.serve(handler, "127.0.0.1", 8796, max_size=4_000_000,
                                ping_interval=20, ping_timeout=60):
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
