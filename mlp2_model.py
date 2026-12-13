"""MLP-2: Temporal Distributed Beam Ranking Network.

Input contract (all values are available at the current decision time):
  digital_twin_sequence: [B,T,D]
  vehicle_sequence:      [B,T,V]
  path_survival_probs, path_quality_mean, path_quality_log_variance:
                         [B,T,R,P,H]
  path_embeddings:       [B,T,R,P,E]
  path_mask:             [B,T,R,P]
  path_directions:       [B,T,R,P,3] unit vectors, path-to-TRP association retained
  trp_features:          [B,T,R,Ft]
  beam_features:         [B,R,K,Fb], beam_directions [B,R,K,3]
  candidate_mask:        [B,R,K]; true means the candidate is valid
  temporal_mask:         [B,T], prefix-valid and right-padded

Returns candidate scores [B,R,K], a flattened valid-only ranking, top-k indices,
plus learned modality gates and path-attention weights for diagnostics.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class TemporalDistributedBeamRankingNetwork(nn.Module):
    """Four connected stages: temporal encoding, gated fusion, TRP/path/beam
    conditioned attention, and one shared per-candidate ranking scorer.
    """
    ARCHITECTURE_VERSION = 1

    def __init__(self, digital_dim: int, vehicle_dim: int, trp_feature_dim: int,
                 beam_feature_dim: int, horizons: int = 3, path_embedding_dim: int = 64,
                 hidden_size: int = 128, max_trp_ids: int = 64,
                 max_beam_ids: int = 256, dropout: float = 0.1):
        super().__init__()
        self.config = {
            "digital_dim": int(digital_dim), "vehicle_dim": int(vehicle_dim),
            "trp_feature_dim": int(trp_feature_dim), "beam_feature_dim": int(beam_feature_dim),
            "horizons": int(horizons), "path_embedding_dim": int(path_embedding_dim),
            "hidden_size": int(hidden_size), "max_trp_ids": int(max_trp_ids),
            "max_beam_ids": int(max_beam_ids), "dropout": float(dropout),
            "lstm_layers": 1, "bidirectional": False,
        }
        h = hidden_size
        self.digital_encoder = self._encoder(digital_dim, h, dropout)
        self.vehicle_encoder = self._encoder(vehicle_dim, h, dropout)
        self.path_encoder = self._encoder(path_embedding_dim + 3 * horizons, h, dropout)

        # Stage 1: one shared causal, unidirectional LSTM processes each stream.
        self.temporal_lstm = nn.LSTM(h, h, num_layers=1, batch_first=True,
                                     bidirectional=False)

        # Stage 2: project each temporally encoded modality and learn per-TRP gates.
        self.digital_projection = nn.Linear(h, h)
        self.vehicle_projection = nn.Linear(h, h)
        self.path_projection = nn.Linear(h, h)
        self.gate_network = nn.Sequential(nn.Linear(3 * h, h), nn.GELU(),
                                          nn.Dropout(dropout), nn.Linear(h, 3))

        # Stage 3: retain TRP and beam identity, condition candidate queries on
        # mobility/context, and attend over only paths belonging to each TRP.
        self.trp_encoder = self._encoder(trp_feature_dim, h, dropout)
        self.trp_identity = nn.Embedding(max_trp_ids, h)
        self.beam_encoder = self._encoder(beam_feature_dim, h, dropout)
        self.beam_identity = nn.Embedding(max_beam_ids, h)
        self.query_projection = nn.Sequential(nn.Linear(4 * h, h), nn.LayerNorm(h), nn.GELU())
        self.key_projection = nn.Linear(h, h, bias=False)
        self.value_projection = nn.Linear(h, h, bias=False)
        self.spatial_attention_scale = nn.Parameter(torch.tensor(1.0))

        # Stage 4: shared score for every TRP-beam candidate; no per-beam heads.
        self.candidate_scorer = nn.Sequential(
            nn.Linear(4 * h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, 1),
        )

    @staticmethod
    def _encoder(input_dim: int, hidden: int, dropout: float) -> nn.Module:
        return nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden),
                             nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden),
                             nn.LayerNorm(hidden), nn.GELU())

    def _temporal(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Prefix-masked causal sequence encoding, returns [B,T,H]."""
        b, t, _ = values.shape
        lengths = mask.to(torch.long).sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(values, lengths, batch_first=True,
                                      enforce_sorted=False)
        encoded, _ = self.temporal_lstm(packed)
        output, _ = pad_packed_sequence(encoded, batch_first=True, total_length=t)
        return output * mask.unsqueeze(-1).to(output.dtype)

    @staticmethod
    def _last(values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        idx = (lengths.to(values.device).long().clamp(min=1) - 1)
        return values[torch.arange(values.shape[0], device=values.device), idx]

    @staticmethod
    def _normalize_gates(logits: torch.Tensor, available: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(logits.masked_fill(~available, -1e4), dim=-1)
        weights = weights * available.to(weights.dtype)
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def forward(self, *, digital_twin_sequence: torch.Tensor,
                vehicle_sequence: torch.Tensor,
                path_survival_probs: torch.Tensor,
                path_quality_mean: torch.Tensor,
                path_quality_log_variance: torch.Tensor,
                path_embeddings: torch.Tensor,
                path_mask: torch.Tensor,
                path_directions: torch.Tensor,
                trp_features: torch.Tensor,
                beam_features: torch.Tensor,
                beam_directions: torch.Tensor,
                candidate_mask: torch.Tensor,
                temporal_mask: torch.Tensor,
                trp_indices: torch.Tensor,
                beam_indices: torch.Tensor,
                digital_mask: torch.Tensor | None = None,
                vehicle_mask: torch.Tensor | None = None,
                top_k: tuple[int, ...] = (1, 3, 5, 7, 9)) -> dict:
        b, t, r, p, _ = path_embeddings.shape
        hzn = self.config["horizons"]
        if path_survival_probs.shape != (b, t, r, p, hzn):
            raise ValueError(f"Path horizons must have shape {(b,t,r,p,hzn)}.")
        if temporal_mask.shape != (b, t) or path_mask.shape != (b, t, r, p):
            raise ValueError("Temporal or path masks do not match the input tensors.")
        if candidate_mask.shape != beam_features.shape[:3]:
            raise ValueError("Candidate mask must match [batch, TRP, beam] dimensions.")
        if r != trp_features.shape[2] or beam_directions.shape != (*beam_features.shape[:3], 3):
            raise ValueError("TRP features or beam direction dimensions are inconsistent.")

        temporal_mask = temporal_mask.bool()
        path_mask = path_mask.bool()
        candidate_mask = candidate_mask.bool()
        digital_mask = temporal_mask if digital_mask is None else (digital_mask.bool() & temporal_mask)
        vehicle_mask = temporal_mask if vehicle_mask is None else (vehicle_mask.bool() & temporal_mask)
        lengths = temporal_mask.sum(dim=1).clamp(min=1)

        # Stage 1: encode every path independently through the shared temporal
        # LSTM. Pooling happens only after each path has retained its own history.
        d_encoded = self.digital_encoder(digital_twin_sequence)
        v_encoded = self.vehicle_encoder(vehicle_sequence)
        m1_features = torch.cat((path_survival_probs, path_quality_mean,
                                 path_quality_log_variance, path_embeddings), dim=-1)
        path_tokens = self.path_encoder(m1_features)
        # Shared temporal LSTM is applied causally to D, V and each individual
        # (TRP, path) sequence. Missing path observations are zero-masked while
        # the recurrent state preserves earlier valid context.
        h_d = self._temporal(d_encoded, digital_mask)
        h_v = self._temporal(v_encoded, vehicle_mask)
        path_input = path_tokens * path_mask.unsqueeze(-1).to(path_tokens.dtype)
        path_flat = path_input.permute(0, 2, 3, 1, 4).reshape(b * r * p, t, -1)
        path_sequence_mask = path_mask.permute(0, 2, 3, 1).reshape(b * r * p, t)
        path_time_encoded = self._temporal(path_flat, temporal_mask[:, None, None, :].expand(-1, r, p, -1).reshape(b * r * p, t))
        path_time_encoded = path_time_encoded * path_sequence_mask.unsqueeze(-1).to(path_time_encoded.dtype)
        path_tokens = path_time_encoded.reshape(b, r, p, t, self.config["hidden_size"]).permute(0, 3, 1, 2, 4)
        pm = path_mask.unsqueeze(-1).to(path_tokens.dtype)
        path_summary = (path_tokens * pm).sum(dim=3) / pm.sum(dim=3).clamp_min(1.0)
        h_p = path_summary

        # Stage 2: softmax-normalized adaptive multimodal gating for every TRP/time.
        d = self.digital_projection(h_d).unsqueeze(2).expand(-1, -1, r, -1)
        v = self.vehicle_projection(h_v).unsqueeze(2).expand(-1, -1, r, -1)
        p_repr = self.path_projection(h_p)
        available = torch.stack((digital_mask[:, :, None].expand(-1, -1, r),
                                 vehicle_mask[:, :, None].expand(-1, -1, r),
                                 path_mask.any(dim=3)), dim=-1)
        gate_logits = self.gate_network(torch.cat((d, v, p_repr), dim=-1))
        fusion_weights = self._normalize_gates(gate_logits, available)
        fused = (fusion_weights[..., 0:1] * d + fusion_weights[..., 1:2] * v
                 + fusion_weights[..., 2:3] * p_repr)
        fused = fused * temporal_mask[:, :, None, None].to(fused.dtype)

        # Stage 3: final-time TRP and path representations condition each beam query.
        fused_last = self._last(fused.permute(0, 2, 1, 3).reshape(b * r, t, -1),
                                lengths[:, None].expand(-1, r).reshape(-1)).reshape(b, r, -1)
        trp_last = self._last(trp_features.permute(0, 2, 1, 3).reshape(b * r, t, -1),
                              lengths[:, None].expand(-1, r).reshape(-1)).reshape(b, r, -1)
        trp_repr = self.trp_encoder(trp_last)
        trp_id = self.trp_identity(trp_indices.long().clamp(0, self.config["max_trp_ids"] - 1))
        beam_repr = self.beam_encoder(beam_features) + self.beam_identity(
            beam_indices.long().clamp(0, self.config["max_beam_ids"] - 1))
        vehicle_last = self._last(h_v, lengths)
        candidate_query = self.query_projection(torch.cat((
            fused_last[:, :, None, :].expand(-1, -1, beam_features.shape[2], -1),
            trp_repr[:, :, None, :].expand(-1, -1, beam_features.shape[2], -1),
            trp_id[:, :, None, :].expand(-1, -1, beam_features.shape[2], -1),
            beam_repr + vehicle_last[:, None, None, :].expand_as(beam_repr),
        ), dim=-1))
        last_time = (lengths - 1).to(path_tokens.device)
        batch_ix = torch.arange(b, device=path_tokens.device)
        path_last = path_tokens[batch_ix, last_time]  # [B,R,P,H], one temporal state per path
        mask_last = path_mask[batch_ix, last_time]
        dir_last = path_directions[batch_ix, last_time]
        keys = self.key_projection(path_last)
        values = self.value_projection(path_last)
        attn_logits = torch.einsum("brkh,brph->brkp", candidate_query, keys) / math.sqrt(self.config["hidden_size"])
        spatial_similarity = torch.einsum("brkd,brpd->brkp", beam_directions, dir_last)
        attn_logits = attn_logits + self.spatial_attention_scale * spatial_similarity
        attn_mask = mask_last[:, :, None, :].expand_as(attn_logits)
        attention = torch.softmax(attn_logits.masked_fill(~attn_mask, -1e4), dim=-1)
        attention = attention * attn_mask.to(attention.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        attended_path = torch.einsum("brkp,brph->brkh", attention, values)

        # Stage 4: shared scorer; invalid candidates receive -inf and are omitted
        # from each returned valid-only ranking.
        candidate_state = torch.cat((
            fused_last[:, :, None, :].expand_as(candidate_query),
            trp_repr[:, :, None, :].expand_as(candidate_query),
            beam_repr, attended_path,
        ), dim=-1)
        raw_scores = self.candidate_scorer(candidate_state).squeeze(-1)
        scores = raw_scores.masked_fill(~candidate_mask, -torch.inf)
        flat_scores = scores.flatten(1)
        flat_valid = candidate_mask.flatten(1)
        rankings = [torch.argsort(flat_scores[i][flat_valid[i]], descending=True)
                    for i in range(b)]
        # Convert per-example compact ranks back into the full flattened candidate ids.
        rankings = [torch.nonzero(flat_valid[i], as_tuple=False).squeeze(-1)[order]
                    for i, order in enumerate(rankings)]
        width = min(max(top_k, default=1), flat_scores.shape[1])
        topk_indices = torch.full((b, width), -1, dtype=torch.long, device=scores.device)
        for i, ranking in enumerate(rankings):
            n = min(width, ranking.numel())
            if n: topk_indices[i, :n] = ranking[:n]
        return {
            "candidate_scores": scores,
            "ranked_flat_indices": rankings,
            "topk_flat_indices": topk_indices,
            "candidate_mask": candidate_mask,
            "fusion_weights": fusion_weights[batch_ix, last_time],
            "path_attention_weights": attention,
            "path_attention_mask": attn_mask,
        }


def listwise_utility_loss(scores: torch.Tensor, utility: torch.Tensor,
                          candidate_mask: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Soft-target listwise cross entropy over channel-derived candidate utility.

    Utility is expected to be future spectral efficiency derived from measured
    or Sionna beamformed SINR, not a beam index. Only valid candidates contribute.
    """
    if scores.shape != utility.shape or scores.shape != candidate_mask.shape:
        raise ValueError("scores, utility and candidate_mask must have equal shapes [B,R,K].")
    mask = candidate_mask.bool()
    valid_utility = utility.masked_fill(~mask, -torch.inf)
    any_valid = mask.flatten(1).any(dim=1)
    if not any_valid.all():
        raise ValueError("Each training example must contain at least one valid candidate.")
    target = torch.softmax((valid_utility.flatten(1) / max(temperature, 1e-6)), dim=-1)
    log_prediction = torch.log_softmax(scores.flatten(1), dim=-1)
    terms = torch.where(mask.flatten(1), target * log_prediction, torch.zeros_like(target))
    return -terms.sum(dim=-1).mean()


def topk_ranking_metrics(scores: torch.Tensor, utility: torch.Tensor,
                         candidate_mask: torch.Tensor,
                         cutoffs: tuple[int, ...] = (1, 3, 5, 7, 9)) -> dict:
    """Utility-optimal hit rate and cumulative best-of-K utility, per cutoff."""
    if scores.shape != utility.shape or scores.shape != candidate_mask.shape:
        raise ValueError("scores, utility and candidate_mask must have equal shapes.")
    s, u, m = scores.flatten(1), utility.flatten(1), candidate_mask.bool().flatten(1)
    s = s.masked_fill(~m, -torch.inf)
    u = u.masked_fill(~m, -torch.inf)
    optimal = u.argmax(dim=-1)
    result = {}
    max_candidates = s.shape[-1]
    for k in cutoffs:
        kk = min(int(k), max_candidates)
        hit_values, utility_values, oracle_values = [], [], []
        for row in range(s.shape[0]):
            valid_ids = torch.nonzero(m[row], as_tuple=False).squeeze(-1)
            order = valid_ids[s[row, valid_ids].argsort(descending=True)[:kk]]
            oracle = valid_ids[u[row, valid_ids].argsort(descending=True)[:kk]]
            hit_values.append((order == optimal[row]).any().float())
            utility_values.append(u[row, order].mean())
            oracle_values.append(u[row, oracle].mean())
        result[str(k)] = {
            "topk_accuracy": float(torch.stack(hit_values).mean().detach().cpu()),
            "mean_utility_at_k": float(torch.stack(utility_values).mean().detach().cpu()),
            "oracle_mean_utility_at_k": float(torch.stack(oracle_values).mean().detach().cpu()),
            "valid_count": int(m.sum().detach().cpu()),
        }
    return result
