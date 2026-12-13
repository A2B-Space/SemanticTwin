"""Training, checkpointing and held-out evaluation for MLP-1 only."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
import uuid

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mlp1_data import atomic_write_json
from mlp1_model import MLP1UAMSN


ROOT = Path(__file__).resolve().parent
EXPERIMENT_ROOT = ROOT / "data" / "mlp1" / "experiments"


def _seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def _load_manifest(dataset_dir: Path) -> dict:
    path = dataset_dir / "prepared_manifest.json"
    if not path.exists():
        raise FileNotFoundError("Prepared MLP-1 dataset manifest is missing. Prepare the dataset first.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "ready":
        raise RuntimeError(manifest.get("issues", ["Prepared dataset is not training-ready."])[0])
    return manifest


def _load_split(dataset_dir: Path, name: str) -> dict:
    file = dataset_dir / "splits" / f"{name}.npz"
    if not file.exists():
        raise FileNotFoundError(f"The {name} split is missing.")
    with np.load(file, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _to_dataset(data: dict) -> TensorDataset:
    names = ("path_sequence", "context_sequence", "path_mask", "context_mask",
             "temporal_mask", "survival_targets", "survival_mask", "quality_targets",
             "quality_mask")
    return TensorDataset(*(torch.from_numpy(np.asarray(data[n], dtype=np.float32)) for n in names))


def _masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


def _losses(outputs, batch, survival_weight=.6, quality_weight=.4):
    survival_target, survival_mask, quality_target, quality_mask = batch[5], batch[6], batch[7], batch[8]
    bce = nn.functional.binary_cross_entropy_with_logits(outputs["survival_logits"], survival_target, reduction="none")
    survival_loss = _masked_mean(bce, survival_mask)
    logvar = outputs["quality_log_variance"]
    gaussian = .5 * (logvar + (quality_target - outputs["quality_mean"]).square() * torch.exp(-logvar))
    quality_loss = _masked_mean(gaussian, quality_mask)
    total = survival_weight * survival_loss + quality_weight * quality_loss
    return total, survival_loss, quality_loss


def _telemetry(device, started, elapsed, batch_rate):
    result = {"elapsed_seconds": elapsed, "device": str(device),
              "cpu_percent": None, "ram_used_mb": None,
              "gpu_utilization_percent": None, "gpu_memory_used_mb": None,
              "gpu_memory_total_mb": None, "batches_per_second": batch_rate}
    try:
        import psutil
        result["cpu_percent"] = psutil.cpu_percent(interval=None)
        result["ram_used_mb"] = psutil.virtual_memory().used / (1024 * 1024)
    except Exception:
        pass
    if device.type == "cuda":
        result["gpu_memory_used_mb"] = torch.cuda.memory_allocated(device) / (1024 * 1024)
        result["gpu_memory_total_mb"] = torch.cuda.get_device_properties(device).total_memory / (1024 * 1024)
        try:
            raw = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                  "--format=csv,noheader,nounits"], capture_output=True,
                                 text=True, timeout=1, check=True).stdout.splitlines()[0]
            util, used = [float(x.strip()) for x in raw.split(",")[:2]]
            result["gpu_utilization_percent"] = util
            result["gpu_memory_used_mb"] = used
        except Exception:
            pass
    return result


def _save_checkpoint(path: Path, model, optimizer, epoch, history, config,
                     manifest, normalizer, seed, split_manifest, state):
    payload = {"model_name": "MLP-1 — UAMSN", "architecture_version": 2,
               "architecture": {"path_encoder": "shared path-wise MLP", "context_encoder": "separate context MLP",
                                "temporal_network": "2-layer unidirectional LSTM", "hidden_size": 128,
                                "sequence_length": 10}, "model_state_dict": model.state_dict(),
               "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch,
               "history": history, "config": config, "dataset_manifest": manifest,
               "normalization": normalizer, "random_seed": seed,
               "split_manifest": split_manifest, "training_state": state}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _run_epoch(model, loader, optimizer, device, amp_enabled, scaler,
               pause_event, stop_event, progress_cb, epoch, epochs,
               batches_seen, total_batches, job_started, best_epoch,
               lr, train_mode=True):
    model.train(train_mode)
    totals = {"total": 0.0, "survival": 0.0, "quality": 0.0}
    denominators = 0
    start = time.perf_counter()
    for batch_index, batch in enumerate(loader, 1):
        while pause_event.is_set() and not stop_event.is_set():
            time.sleep(.1)
        if stop_event.is_set():
            break
        batch = tuple(t.to(device, non_blocking=device.type == "cuda") for t in batch)
        if train_mode: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train_mode):
            with torch.autocast(device_type=device.type, enabled=amp_enabled,
                                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16):
                outputs = model(*batch[:5])
                loss, survival_loss, quality_loss = _losses(outputs, batch)
            if train_mode:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer); scaler.update()
        weight = int(batch[0].shape[0])
        totals["total"] += float(loss.detach()) * weight
        totals["survival"] += float(survival_loss.detach()) * weight
        totals["quality"] += float(quality_loss.detach()) * weight
        denominators += weight
        batches_seen += 1
        if train_mode and progress_cb:
            elapsed = time.perf_counter() - job_started
            rate = batches_seen / max(elapsed, 1e-6)
            done = (epoch - 1 + batch_index / max(1, len(loader))) / epochs
            progress_cb({"status": "training", "epoch": epoch, "epochs": epochs,
                         "batch": batch_index, "batches": len(loader),
                         "progress": min(0.999, done), "train_loss": totals["total"] / denominators,
                         "survival_loss": totals["survival"] / denominators,
                         "quality_loss": totals["quality"] / denominators,
                         "learning_rate": lr, "epoch_seconds": time.perf_counter() - start,
                         "throughput_batches_s": rate,
                         "eta_seconds": (epochs * len(loader) - batches_seen) / max(rate, 1e-6),
                         "telemetry": _telemetry(device, job_started, elapsed, rate)})
    result = {key: val / max(1, denominators) for key, val in totals.items()}
    result["duration_seconds"] = time.perf_counter() - start
    result["batches"] = batches_seen
    return result


def train_model(dataset_dir: str | Path, config: dict,
                progress_cb=None, pause_event=None, stop_event=None) -> dict:
    dataset_dir = Path(dataset_dir)
    manifest = _load_manifest(dataset_dir)
    cfg = {"epochs": max(1, int(config.get("epochs", 40))),
           "batch_size": max(1, min(512, int(config.get("batch_size", 16)))),
           "learning_rate": float(config.get("learning_rate", 0.001)),
           "optimizer": config.get("optimizer", "AdamW"),
           "seed": int(config.get("seed", 41)),
           "checkpoint_frequency": max(1, int(config.get("checkpoint_frequency", 1))),
           "early_stopping_patience": max(1, int(config.get("early_stopping_patience", 8))),
           "device": config.get("device", "auto"),
           "hidden_size": 128, "layers": 2, "sequence_length": 10,
           "horizons": manifest["prediction_horizons_observations"],
           "mixed_precision": bool(config.get("mixed_precision", True))}
    if cfg["learning_rate"] <= 0 or not math.isfinite(cfg["learning_rate"]):
        raise ValueError("Learning rate must be a positive finite value.")
    if pause_event is None:
        import threading
        pause_event = threading.Event()
    if stop_event is None:
        import threading
        stop_event = threading.Event()
    _seed_everything(cfg["seed"])
    if cfg["device"] == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was selected but is unavailable.")
    else:
        device = torch.device(cfg["device"])
    splits = {name: _load_split(dataset_dir, name) for name in ("train", "validation", "test")}
    train_dataset = _to_dataset(splits["train"])
    val_dataset = _to_dataset(splits["validation"])
    loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True,
                        pin_memory=device.type == "cuda", num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"], shuffle=False,
                            pin_memory=device.type == "cuda", num_workers=0)
    horizons = len(cfg["horizons"])
    model = MLP1UAMSN(len(manifest["normalization"]["path_feature_names"]),
                      len(manifest["normalization"]["context_feature_names"]), horizons,
                      hidden_size=cfg["hidden_size"], num_layers=cfg["layers"]).to(device)
    optimizer_cls = torch.optim.AdamW if cfg["optimizer"].lower() == "adamw" else torch.optim.Adam
    optimizer = optimizer_cls(model.parameters(), lr=cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=.5, patience=3)
    amp_enabled = device.type == "cuda" and cfg["mixed_precision"]
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    resume_path = Path(config["resume_checkpoint"]) if config.get("resume_checkpoint") else None
    resume_payload = None
    if resume_path:
        resume_payload = torch.load(resume_path, map_location=device, weights_only=False)
        if resume_payload.get("architecture_version") != 2:
            raise RuntimeError("This checkpoint uses the previous 1-layer architecture. Start a new 2-layer MLP-1 run instead of resuming it.")
        if resume_payload.get("dataset_manifest", {}).get("source_signature") != manifest.get("source_signature"):
            raise RuntimeError("Resume checkpoint belongs to a different prepared dataset version.")
        model.load_state_dict(resume_payload["model_state_dict"])
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        experiment_dir = resume_path.parent
        experiment_id = resume_payload.get("training_state", {}).get("experiment_id", experiment_dir.name)
    else:
        exp_stamp = datetime_now().replace(":", "").replace("-", "")
        experiment_id = f"mlp1-{exp_stamp}-{uuid.uuid4().hex[:6]}"
        experiment_dir = EXPERIMENT_ROOT / experiment_id
        experiment_dir.mkdir(parents=True, exist_ok=False)
    config_record = {**cfg, "device_actual": str(device), "dataset_directory": str(dataset_dir),
                     "path_feature_names": manifest["normalization"]["path_feature_names"],
                     "context_feature_names": manifest["normalization"]["context_feature_names"],
                     "survival_loss_weight": .6, "quality_loss_weight": .4,
                     "quality_target": manifest["target_definition"]["quality"]}
    atomic_write_json(experiment_dir / "config.json", config_record)
    atomic_write_json(experiment_dir / "normalization.json", manifest["normalization"])
    atomic_write_json(experiment_dir / "split_manifest.json", manifest["scenario_split"])
    history = list(resume_payload.get("history", [])) if resume_payload else []
    start_epoch = int(resume_payload.get("epoch", 0)) + 1 if resume_payload else 1
    previous_best = min(history, key=lambda item: item.get("validation_loss", math.inf)) if history else None
    best_loss = previous_best.get("validation_loss", math.inf) if previous_best else math.inf
    best_epoch = previous_best.get("epoch", 0) if previous_best else 0
    stale = 0
    batches_seen = sum(len(loader) for _ in history)
    job_started = time.perf_counter()
    total_batches = len(loader) * cfg["epochs"]
    stop_reason = "completed"
    if progress_cb: progress_cb({"status": "training", "phase": "started", "experiment_id": experiment_id,
                                  "device": str(device), "total_batches": total_batches,
                                  "progress": 0.0, "message": f"Training on {device} with {len(train_dataset)} sequences."})
    for epoch in range(start_epoch, cfg["epochs"] + 1):
        if stop_event.is_set():
            stop_reason = "stopped"; break
        lr = optimizer.param_groups[0]["lr"]
        tr = _run_epoch(model, loader, optimizer, device, amp_enabled, scaler,
                        pause_event, stop_event, progress_cb, epoch, cfg["epochs"],
                        batches_seen, total_batches, job_started, best_epoch, lr, True)
        batches_seen = tr["batches"]
        if stop_event.is_set():
            stop_reason = "stopped"; break
        va = _run_epoch(model, val_loader, optimizer, device, False, scaler,
                        pause_event, stop_event, None, epoch, cfg["epochs"],
                        batches_seen, total_batches, job_started, best_epoch, lr, False)
        scheduler.step(va["total"])
        row = {"epoch": epoch, "train_loss": tr["total"], "validation_loss": va["total"],
               "survival_loss": tr["survival"], "validation_survival_loss": va["survival"],
               "quality_loss": tr["quality"], "validation_quality_loss": va["quality"],
               "learning_rate": optimizer.param_groups[0]["lr"],
               "epoch_seconds": tr["duration_seconds"],
               "train_sequences": len(train_dataset), "validation_sequences": len(val_dataset)}
        history.append(row)
        checkpoint_state = {"status": "training", "experiment_id": experiment_id}
        _save_checkpoint(experiment_dir / "latest.pt", model, optimizer, epoch, history,
                         config_record, manifest, manifest["normalization"], cfg["seed"],
                         manifest["scenario_split"], checkpoint_state)
        if va["total"] < best_loss:
            best_loss, best_epoch, stale = va["total"], epoch, 0
            _save_checkpoint(experiment_dir / "best.pt", model, optimizer, epoch, history,
                             config_record, manifest, manifest["normalization"], cfg["seed"],
                             manifest["scenario_split"], {"status": "best", "experiment_id": experiment_id})
        else:
            stale += 1
        if epoch % cfg["checkpoint_frequency"] == 0:
            _save_checkpoint(experiment_dir / f"epoch-{epoch:04d}.pt", model, optimizer, epoch, history,
                             config_record, manifest, manifest["normalization"], cfg["seed"],
                             manifest["scenario_split"], checkpoint_state)
        atomic_write_json(experiment_dir / "history.json", {"epochs": history})
        if progress_cb:
            elapsed = time.perf_counter() - job_started
            progress_cb({"status": "training", "phase": "epoch_complete", "experiment_id": experiment_id,
                         "epoch": epoch, "epochs": cfg["epochs"], "batch": len(loader), "batches": len(loader),
                         "progress": epoch / cfg["epochs"], "train_loss": tr["total"],
                         "validation_loss": va["total"], "survival_loss": tr["survival"],
                         "validation_survival_loss": va["survival"], "quality_loss": tr["quality"],
                         "validation_quality_loss": va["quality"], "learning_rate": optimizer.param_groups[0]["lr"],
                         "epoch_seconds": tr["duration_seconds"], "elapsed_seconds": elapsed,
                         "eta_seconds": elapsed / epoch * max(0, cfg["epochs"] - epoch),
                         "device": str(device), "telemetry": _telemetry(device, job_started, elapsed,
                              batches_seen / max(elapsed, 1e-6)), "history": history[-100:]})
        if stale >= cfg["early_stopping_patience"]:
            stop_reason = "early_stopping"; break
    status = "completed" if stop_reason in ("completed", "early_stopping") and best_epoch > 0 else "interrupted"
    if stop_reason == "stopped": status = "stopped"
    summary = {"status": status, "stop_reason": stop_reason, "experiment_id": experiment_id,
               "experiment_directory": str(experiment_dir), "best_checkpoint": str(experiment_dir / "best.pt") if best_epoch else None,
               "latest_checkpoint": str(experiment_dir / "latest.pt") if history else None,
               "best_epoch": best_epoch, "best_validation_loss": best_loss if math.isfinite(best_loss) else None,
               "epochs_completed": len(history), "elapsed_seconds": time.perf_counter() - job_started,
               "device": str(device), "history": history}
    atomic_write_json(experiment_dir / "training_summary.json", summary)
    if progress_cb: progress_cb({**summary, "progress": 1.0 if status == "completed" else None,
                                  "phase": "completed" if status == "completed" else status})
    return summary


def datetime_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _binary_metrics(prob, target, mask):
    valid = mask.astype(bool)
    p, y = prob[valid], target[valid].astype(np.int64)
    if not len(y): return {"count": 0, "brier_score": None, "precision": None, "recall": None, "f1": None, "accuracy": None, "auc": None}
    pred = (p >= .5).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(1, tp + fp); recall = tp / max(1, tp + fn)
    metrics = {"count": len(y), "brier_score": float(np.mean((p-y)**2)),
               "precision": precision, "recall": recall,
               "f1": 2*precision*recall/max(1e-12, precision+recall),
               "accuracy": (tp+tn)/len(y), "confusion": {"tp":tp,"fp":fp,"tn":tn,"fn":fn}}
    if len(np.unique(y)) > 1:
        try:
            from sklearn.metrics import roc_auc_score
            metrics["auc"] = float(roc_auc_score(y, p))
        except Exception:
            metrics["auc"] = None
    else: metrics["auc"] = None
    edges = np.linspace(0, 1, 11); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if idx.any(): ece += idx.mean() * abs(float(p[idx].mean()) - float(y[idx].mean()))
    metrics["expected_calibration_error"] = ece
    return metrics


def evaluate_checkpoint(checkpoint_path: str | Path, dataset_dir: str | Path,
                        split_name: str) -> dict:
    if split_name not in ("validation", "test"):
        raise ValueError("Only independent validation or held-out test evaluation is supported.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("architecture_version") != 2:
        raise RuntimeError("This is a legacy 1-layer checkpoint and cannot be evaluated as the current 2-layer MLP-1 model. Retrain MLP-1 to create a compatible checkpoint.")
    if checkpoint.get("training_state", {}).get("status") != "best":
        raise RuntimeError("A completed best checkpoint is required before validation or testing.")
    dataset_dir = Path(dataset_dir)
    manifest = _load_manifest(dataset_dir)
    if checkpoint.get("dataset_manifest", {}).get("source_signature") != manifest.get("source_signature"):
        raise RuntimeError("The checkpoint and prepared dataset version do not match.")
    data = _load_split(dataset_dir, split_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP1UAMSN(len(manifest["normalization"]["path_feature_names"]),
                      len(manifest["normalization"]["context_feature_names"]),
                      len(manifest["prediction_horizons_observations"]),
                      hidden_size=128, num_layers=2).to(device)
    model.load_state_dict(checkpoint["model_state_dict"]); model.eval()
    ds = _to_dataset(data)
    loader = DataLoader(ds, batch_size=128, shuffle=False)
    outputs_list = {k: [] for k in ("survival_logits", "quality_mean", "quality_log_variance")}
    losses = {"total": 0.0, "survival": 0.0, "quality": 0.0}; n = 0
    with torch.no_grad():
        for batch in loader:
            batch = tuple(t.to(device) for t in batch)
            out = model(*batch[:5]); loss, sl, ql = _losses(out, batch)
            weight = int(batch[0].shape[0]); n += weight
            losses["total"] += float(loss)*weight; losses["survival"] += float(sl)*weight; losses["quality"] += float(ql)*weight
            for key in outputs_list: outputs_list[key].append(out[key].cpu().numpy())
    pred = {k: np.concatenate(v) if v else np.zeros((0, len(manifest["prediction_horizons_observations"]))) for k,v in outputs_list.items()}
    normalization = manifest["normalization"]
    survival = []
    for hi, horizon in enumerate(manifest["prediction_horizons_observations"]):
        survival.append({"horizon_observations": horizon,
                         **_binary_metrics(1/(1+np.exp(-pred["survival_logits"][:,hi])), data["survival_targets"][:,hi], data["survival_mask"][:,hi])})
    qmask = data["quality_mask"].astype(bool)
    mu_db = pred["quality_mean"] * normalization["quality_target_std_db"] + normalization["quality_target_mean_db"]
    sigma_db = np.sqrt(np.exp(pred["quality_log_variance"])) * normalization["quality_target_std_db"]
    y_db = data["quality_targets_db"]
    diff = mu_db[qmask] - y_db[qmask]
    quality = {"count": int(qmask.sum()), "mae_db": float(np.mean(np.abs(diff))) if len(diff) else None,
               "rmse_db": float(np.sqrt(np.mean(diff**2))) if len(diff) else None,
               "mean_predicted_sigma_db": float(np.mean(sigma_db[qmask])) if qmask.any() else None,
               "within_1_sigma": float(np.mean(np.abs(diff) <= sigma_db[qmask])) if qmask.any() else None,
               "target_definition": "20*log10(|Sionna complex path coefficient|), relative dB; not dBm"}
    result = {"status": "complete", "split": split_name,
              "experiment_id": checkpoint.get("training_state", {}).get("experiment_id"),
              "scenario_ids": sorted(set(data["scenario_id"].tolist())),
              "total_loss": losses["total"] / max(1,n), "survival_loss": losses["survival"] / max(1,n),
              "quality_loss": losses["quality"] / max(1,n), "survival_by_horizon": survival,
              "quality": quality, "prediction_sample": {
                  "actual_db": y_db[qmask][:120].tolist(),
                  "predicted_mean_db": mu_db[qmask][:120].tolist(),
                  "predicted_sigma_db": sigma_db[qmask][:120].tolist()},
              "test_was_used_for_training_or_selection": False if split_name == "test" else None,
              "evaluated_utc": datetime_now()}
    EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    out_dir = Path(checkpoint_path).parent
    atomic_write_json(out_dir / f"{split_name}_metrics.json", result)
    return result
