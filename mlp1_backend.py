"""Single-job service coordinator for the integrated MLP-1 workspace."""
from __future__ import annotations

import json
import copy
from pathlib import Path
import threading
import time

from mlp1_data import discover_raw_dataset, prepare_dataset
from mlp1_training import EXPERIMENT_ROOT, evaluate_checkpoint, train_model


class MLP1Manager:
    def __init__(self):
        self.lock = threading.RLock()
        self.discovery = discover_raw_dataset()
        self.prepared = None
        self.prepared_dir = None
        self.results = {}
        self.thread = None
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.state = {"status": "idle", "progress": None, "progress_mode": "indeterminate",
                      "message": "Waiting for dataset inspection.", "epoch": 0, "epochs": 0,
                      "batch": 0, "batches": 0, "history": [], "events": [],
                      "completed_checkpoint": None, "device": None, "error": None,
                      "updated_at": time.time()}

        datasets = EXPERIMENT_ROOT.parent / "datasets"
        for path in sorted(datasets.glob("*/prepared_manifest.json"), key=lambda p:p.stat().st_mtime, reverse=True):
            manifest = json.loads(path.read_text())
            if manifest.get("status")=="ready" and manifest.get("source_signature")==self.discovery["source_signature"]:
                self.prepared=manifest
                self.prepared_dir=path.parent
                break
        for path in sorted(EXPERIMENT_ROOT.glob("*/training_summary.json"),key=lambda p:p.stat().st_mtime,reverse=True):
            summary=json.loads(path.read_text())
            exp=path.parent
            if summary.get("status")=="completed" and (exp/"best.pt").exists():
                self.state.update(status="completed",message="Saved MLP-1 checkpoint ready.",history=summary.get("history",[]),
                                  completed_checkpoint=str(exp/"best.pt"),latest_checkpoint=str(exp/"latest.pt"))
                for split in ("validation","test"):
                    metrics=exp/f"{split}_metrics.json"
                    if metrics.exists(): self.results[split]=json.loads(metrics.read_text())
                break

    def _update(self, patch: dict):
        with self.lock:
            self.state.update(patch)
            self.state["updated_at"] = time.time()
            self.state["events"] = (self.state.get("events", []) + [{
                "time": self.state["updated_at"], "status": self.state.get("status"),
                "message": patch.get("message", self.state.get("message")),
                "epoch": patch.get("epoch", self.state.get("epoch")),
                "progress": patch.get("progress", self.state.get("progress")),
            }])[-100:]

    def snapshot(self, refresh=False) -> dict:
        if refresh:
            self.discovery = discover_raw_dataset()
        with self.lock:
            return {**copy.deepcopy(self.state), "dataset": copy.deepcopy(self.discovery),
                    "prepared": copy.deepcopy(self.prepared),
                    "prepared_directory": str(self.prepared_dir) if self.prepared_dir else None,
                    "results": copy.deepcopy(self.results),
                    "can_train": bool(self.prepared and self.prepared.get("status") == "ready"
                                       and self.prepared_dir and self.state.get("status") not in ("training", "paused", "preparing")),
                    "can_validate_test": bool(self.state.get("status") == "completed"
                        and self.state.get("completed_checkpoint") and Path(self.state["completed_checkpoint"]).is_file())}

    def prepare(self, config: dict | None = None):
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("An MLP-1 operation is already running.")
            self.discovery = discover_raw_dataset()
            self._update({"status": "preparing", "progress": None, "progress_mode": "indeterminate",
                          "message": "Inspecting raw captures and rebuilding conservative path associations.", "error": None})
            self.thread = threading.Thread(target=self._prepare_worker, args=(config or {},), daemon=True)
            self.thread.start()

    def _prepare_worker(self, config):
        def update(evt):
            complete = evt.get("progress") >= 100
            self._update({"status": "preparing", "progress_mode": "determinate" if complete else "indeterminate",
                          "progress": 1.0 if complete else None, "message": evt.get("message", evt.get("stage", "Preparing dataset"))})
        try:
            result = prepare_dataset(config, update)
            with self.lock:
                self.prepared = result
                self.prepared_dir = Path(result["output_directory"]) if result.get("output_directory") else None
                self.discovery = discover_raw_dataset()
            status = "ready" if result.get("status") == "ready" else "needs_scenarios" if result.get("status") == "needs_scenarios" else result.get("status", "failed")
            self._update({"status": status, "progress": 1.0, "progress_mode": "determinate",
                          "message": (f"Prepared {result.get('usable_sequences',0)} valid path-group sequences." if status == "ready"
                                      else (result.get("issues") or ["Dataset inspection complete."])[0]),
                          "error": None, "prepared_at": time.time()})
        except Exception as exc:
            self._update({"status": "failed", "progress": None,
                          "message": f"Dataset preparation failed: {type(exc).__name__}: {exc}",
                          "error": f"{type(exc).__name__}: {exc}"})

    def start_training(self, config: dict, resume=False):
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("Only one MLP-1 job can run at a time.")
            if not self.prepared or self.prepared.get("status") != "ready" or not self.prepared_dir:
                raise RuntimeError((self.prepared or {}).get("issues", ["Prepare a scenario-split dataset first."])[0])
            self.pause_event.clear(); self.stop_event.clear()
            if resume:
                latest = self.state.get("latest_checkpoint")
                if not latest:
                    candidates = sorted(EXPERIMENT_ROOT.glob("mlp1-*/latest.pt"), key=lambda p: p.stat().st_mtime, reverse=True) if EXPERIMENT_ROOT.exists() else []
                    latest = str(candidates[0]) if candidates else None
                if not latest or not Path(latest).is_file():
                    raise RuntimeError("No resumable latest checkpoint exists.")
                config = {**config, "resume_checkpoint": latest}
            self._update({"status": "training", "progress": 0.0, "progress_mode": "determinate",
                          "message": "Starting the actual PyTorch training job.", "error": None,
                          "history": [], "epoch": 0, "epochs": int(config.get("epochs", 40)),
                          "batch": 0, "batches": 0, "started_at": time.time()})
            self.thread = threading.Thread(target=self._training_worker, args=(dict(config),), daemon=True)
            self.thread.start()

    def _training_worker(self, config):
        try:
            result = train_model(self.prepared_dir, config, self._on_training_event,
                                 self.pause_event, self.stop_event)
            status = result.get("status", "failed")
            self._update({"status": status, "progress": 1.0 if status == "completed" else self.state.get("progress"),
                          "progress_mode": "determinate", "message": f"Training {status}: {result.get('epochs_completed',0)} epochs.",
                          "error": None, "training_summary": result,
                          "completed_checkpoint": result.get("best_checkpoint") if status == "completed" else None,
                          "latest_checkpoint": result.get("latest_checkpoint"),
                          "history": result.get("history", self.state.get("history", [])),
                          "elapsed_seconds": result.get("elapsed_seconds"), "device": result.get("device")})
        except Exception as exc:
            self._update({"status": "failed", "message": f"Training failed: {type(exc).__name__}: {exc}",
                          "error": f"{type(exc).__name__}: {exc}"})

    def _on_training_event(self, event):
        if event.get("history"):
            self.state["history"] = event["history"]
        progress = event.get("progress")
        patch = {**event, "status": "paused" if self.pause_event.is_set() else event.get("status", "training"),
                 "progress_mode": "determinate" if progress is not None else "indeterminate",
                 "progress": progress}
        self._update(patch)

    def pause(self):
        if self.snapshot()["status"] != "training":
            raise RuntimeError("There is no running training job to pause.")
        self.pause_event.set()
        self._update({"status": "paused", "message": "Paused at the next batch boundary; current checkpoint is preserved."})

    def resume(self):
        if self.snapshot()["status"] != "paused":
            raise RuntimeError("Training is not paused.")
        self.pause_event.clear()
        self._update({"status": "training", "message": "Training resumed."})

    def stop(self):
        if self.snapshot()["status"] not in ("training", "paused"):
            raise RuntimeError("There is no active training job to stop.")
        self.stop_event.set(); self.pause_event.clear()
        self._update({"status": "stopping", "message": "Stopping at a batch boundary and saving the latest checkpoint."})

    def evaluate(self, split_name: str):
        snap = self.snapshot()
        if not snap["can_validate_test"]:
            raise RuntimeError("Validation and testing unlock only after a completed training run with a best checkpoint.")
        if split_name not in ("validation", "test"):
            raise ValueError("Split must be validation or test.")
        checkpoint = self.state["completed_checkpoint"]
        self._update({"status": "evaluating", "message": f"Evaluating the independent {split_name} split."})
        def worker():
            try:
                config = json.loads((Path(checkpoint).parent / "config.json").read_text())
                dataset = EXPERIMENT_ROOT.parent / "datasets" / Path(config["dataset_directory"]).name
                result = evaluate_checkpoint(checkpoint, dataset, split_name)
                self.results[split_name] = result
                self._update({"status": "completed", "message": f"{split_name.title()} evaluation completed.",
                              "evaluation_result": result, "error": None})
            except Exception as exc:
                self._update({"status": "completed", "message": f"{split_name.title()} evaluation failed.",
                              "error": f"{type(exc).__name__}: {exc}"})
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("An MLP-1 job is already running.")
            self.thread = threading.Thread(target=worker, daemon=True)
            self.thread.start()

    def checkpoints(self):
        files = []
        if EXPERIMENT_ROOT.exists():
            for p in sorted(EXPERIMENT_ROOT.glob("mlp1-*/*"), key=lambda x: x.stat().st_mtime, reverse=True):
                if p.suffix == ".pt" and p.is_file():
                    files.append({"name": p.name, "path": str(p), "bytes": p.stat().st_size,
                                  "modified": p.stat().st_mtime, "best": p.name == "best.pt",
                                  "latest": p.name == "latest.pt"})
        return files
