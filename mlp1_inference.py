"""Frozen MLP-1 checkpoint loader used by MLP-2; never trains or overwrites MLP-1."""
from __future__ import annotations
from pathlib import Path
import json
import torch
from mlp1_model import MLP1UAMSN


def latest_best_checkpoint(root: Path | None = None) -> Path | None:
    root = root or Path(__file__).resolve().parent / "data" / "mlp1" / "experiments"
    candidates = sorted(root.glob("mlp1-*/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


class FrozenMLP1Inference:
    def __init__(self, checkpoint_path: str | Path | None = None,
                 device: str | torch.device = "auto"):
        checkpoint_path = Path(checkpoint_path) if checkpoint_path else latest_best_checkpoint()
        if not checkpoint_path or not checkpoint_path.is_file():
            raise FileNotFoundError("No completed MLP-1 best checkpoint was found.")
        self.checkpoint_path = checkpoint_path
        self.checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if self.checkpoint.get("architecture_version") != 2:
            raise RuntimeError("The selected MLP-1 checkpoint is not the current 2-layer architecture.")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        manifest = self.checkpoint["dataset_manifest"]
        norm = self.checkpoint["normalization"]
        config = self.checkpoint.get("config", {})
        self.horizons = tuple(manifest["prediction_horizons_observations"])
        self.path_mean = torch.tensor(norm["path_mean"], dtype=torch.float32, device=self.device)
        self.path_std = torch.tensor(norm["path_std"], dtype=torch.float32, device=self.device)
        self.context_mean = torch.tensor(norm["context_mean"], dtype=torch.float32, device=self.device)
        self.context_std = torch.tensor(norm["context_std"], dtype=torch.float32, device=self.device)
        self.quality_mean_db = float(norm["quality_target_mean_db"])
        self.quality_std_db = float(norm["quality_target_std_db"])
        self.model = MLP1UAMSN(len(norm["path_feature_names"]), len(norm["context_feature_names"]),
                               len(self.horizons), hidden_size=128, num_layers=2).to(self.device)
        self.model.load_state_dict(self.checkpoint["model_state_dict"], strict=True)
        self.model.eval()
        self.source_signature = manifest.get("source_signature")

    @torch.inference_mode()
    def predict(self, path_sequence: torch.Tensor, context_sequence: torch.Tensor,
                path_mask: torch.Tensor, context_mask: torch.Tensor,
                temporal_mask: torch.Tensor, *, normalized: bool = True) -> dict:
        """Infer on [N,10,F] path-group windows using current/past observations only."""
        tensors = [path_sequence, context_sequence, path_mask, context_mask, temporal_mask]
        path, context, pm, cm, tm = [x.to(self.device, dtype=torch.float32) for x in tensors]
        if not normalized:
            path = torch.clamp((path - self.path_mean) / self.path_std, -12, 12)
            context = torch.clamp((context - self.context_mean) / self.context_std, -12, 12)
        output = self.model(path, context, pm, cm, tm)
        mean_db = output["quality_mean"] * self.quality_std_db + self.quality_mean_db
        logvar_db = output["quality_log_variance"] + 2.0 * torch.log(
            torch.tensor(self.quality_std_db, dtype=torch.float32, device=self.device))
        return {
            "survival_probs": torch.sigmoid(output["survival_logits"]),
            "quality_mean_db": mean_db,
            "quality_log_variance_db": logvar_db,
            "path_embeddings": output["path_embedding"],
            "horizons_observations": self.horizons,
        }
