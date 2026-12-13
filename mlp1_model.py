"""MLP-1 — Uncertainty-Aware Multipath Survival Network (UAMSN)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class MLP1UAMSN(nn.Module):
    """Per-path sequence model with explicit path/context/temporal masks."""

    def __init__(self, path_features: int, context_features: int,
                 horizons: int, hidden_size: int = 128,
                 num_layers: int = 2,
                 path_embedding_size: int = 64, dropout: float = 0.12):
        super().__init__()
        self.path_encoder = nn.Sequential(
            nn.Linear(path_features, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 64), nn.GELU(),
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(context_features, 48), nn.LayerNorm(48), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(48, 32), nn.GELU(),
        )
        self.fusion = nn.Sequential(nn.Linear(96, hidden_size), nn.LayerNorm(hidden_size), nn.GELU())
        self.temporal_lstm = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size,
                                     num_layers=num_layers, batch_first=True, bidirectional=False,
                                     dropout=dropout if num_layers > 1 else 0.0)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.path_embedding = nn.Sequential(nn.Linear(hidden_size, path_embedding_size), nn.LayerNorm(path_embedding_size), nn.Tanh())
        self.survival_head = nn.Linear(path_embedding_size, horizons)
        self.quality_mean_head = nn.Linear(path_embedding_size, horizons)
        self.quality_log_variance_head = nn.Linear(path_embedding_size, horizons)

    def forward(self, path_sequence, context_sequence, path_mask,
                context_mask, temporal_mask):
        path_encoded = self.path_encoder(path_sequence)
        context_encoded = self.context_encoder(context_sequence)
        path_encoded = path_encoded * path_mask.unsqueeze(-1)
        context_encoded = context_encoded * context_mask.unsqueeze(-1)
        fused = self.fusion(torch.cat((path_encoded, context_encoded), dim=-1))
        lengths = temporal_mask.sum(dim=1).to(dtype=torch.int64).clamp(min=1).cpu()
        packed = pack_padded_sequence(fused, lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.temporal_lstm(packed)
        embedding = self.path_embedding(hidden[-1])
        return {
            "survival_logits": self.survival_head(embedding),
            "quality_mean": self.quality_mean_head(embedding),
            "quality_log_variance": self.quality_log_variance_head(embedding).clamp(-8.0, 8.0),
            "path_embedding": embedding,
        }
