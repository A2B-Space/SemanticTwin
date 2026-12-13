from pathlib import Path
import sys
import tempfile
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlp1_inference import FrozenMLP1Inference
from mlp2_model import TemporalDistributedBeamRankingNetwork, listwise_utility_loss, topk_ranking_metrics
from mlp2_training import load_checkpoint

test_npz = ROOT / "data/mlp1/datasets/semantic-twin-mlp1-1.0-96e40e1650166464/splits/test.npz"
mlp1_ckpt = ROOT / "data/mlp1/experiments/mlp1-20261113T013849Z-0a2ce8/best.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"
with np.load(test_npz, allow_pickle=False) as z:
    m1 = FrozenMLP1Inference(mlp1_ckpt, device=device)
    actual = m1.predict(*[torch.from_numpy(z[k][:8]) for k in
        ("path_sequence", "context_sequence", "path_mask", "context_mask", "temporal_mask")])
    # End-to-end current-decision smoke: actual MLP-1 path forecasts are shaped
    # into per-path tokens and passed into MLP-2 with actual held-out context.
    integ = TemporalDistributedBeamRankingNetwork(digital_dim=20, vehicle_dim=20,
        trp_feature_dim=8, beam_feature_dim=6, horizons=3, path_embedding_dim=64,
        hidden_size=128, max_trp_ids=8, max_beam_ids=64).to(device).eval()
    to = lambda x: x.to(device=device, dtype=torch.float32)
    integration_input = dict(
        digital_twin_sequence=to(torch.from_numpy(z["context_sequence"][:1,-1:,:])),
        vehicle_sequence=to(torch.from_numpy(z["context_sequence"][:1,-1:,:])),
        path_survival_probs=actual["survival_probs"].reshape(1,1,1,8,3),
        path_quality_mean=actual["quality_mean_db"].reshape(1,1,1,8,3),
        path_quality_log_variance=actual["quality_log_variance_db"].reshape(1,1,1,8,3),
        path_embeddings=actual["path_embeddings"].reshape(1,1,1,8,64),
        path_mask=torch.ones(1,1,1,8,dtype=torch.bool,device=device),
        path_directions=torch.nn.functional.normalize(torch.randn(1,1,1,8,3,device=device),dim=-1),
        trp_features=torch.zeros(1,1,1,8,device=device), beam_features=torch.zeros(1,1,52,6,device=device),
        beam_directions=torch.nn.functional.normalize(torch.randn(1,1,52,3,device=device),dim=-1),
        candidate_mask=torch.ones(1,1,52,dtype=torch.bool,device=device),
        temporal_mask=torch.ones(1,1,dtype=torch.bool,device=device),
        trp_indices=torch.zeros(1,1,dtype=torch.long,device=device),
        beam_indices=torch.arange(52,device=device).reshape(1,1,52),
    )
    with torch.inference_mode(): integrated=integ(**integration_input)
    assert integrated["candidate_scores"].shape==(1,1,52)
assert actual["survival_probs"].shape == (8, 3)
assert actual["quality_mean_db"].shape == (8, 3)
assert actual["quality_log_variance_db"].shape == (8, 3)
assert actual["path_embeddings"].shape == (8, 64)

torch.manual_seed(17)
B,T,R,P,K,H,E = 2,10,2,3,52,3,64
cfg = dict(digital_dim=20, vehicle_dim=20, trp_feature_dim=8, beam_feature_dim=6,
           horizons=H, path_embedding_dim=E, hidden_size=128, max_trp_ids=8, max_beam_ids=64)
model = TemporalDistributedBeamRankingNetwork(**cfg)
model.eval()
inp = dict(
    digital_twin_sequence=torch.randn(B,T,20), vehicle_sequence=torch.randn(B,T,20),
    path_survival_probs=torch.sigmoid(torch.randn(B,T,R,P,H)),
    path_quality_mean=torch.randn(B,T,R,P,H), path_quality_log_variance=torch.randn(B,T,R,P,H),
    path_embeddings=torch.randn(B,T,R,P,E), path_mask=torch.ones(B,T,R,P,dtype=torch.bool),
    path_directions=torch.nn.functional.normalize(torch.randn(B,T,R,P,3),dim=-1),
    trp_features=torch.randn(B,T,R,8), beam_features=torch.randn(B,R,K,6),
    beam_directions=torch.nn.functional.normalize(torch.randn(B,R,K,3),dim=-1),
    candidate_mask=torch.ones(B,R,K,dtype=torch.bool), temporal_mask=torch.ones(B,T,dtype=torch.bool),
    trp_indices=torch.arange(R).expand(B,-1), beam_indices=torch.arange(K).expand(B,R,K),
)
inp["candidate_mask"][:,1,50:] = False
out = model(**inp)
assert out["candidate_scores"].shape == (B,R,K)
assert out["fusion_weights"].shape == (B,R,3)
assert out["path_attention_weights"].shape == (B,R,K,P)
assert torch.isneginf(out["candidate_scores"][:,1,50:]).all()
for rank in out["ranked_flat_indices"]:
    assert not bool(torch.isin(rank, torch.tensor([R*K-2,R*K-1])).any())

utility = torch.randn(B,R,K)
loss = listwise_utility_loss(out["candidate_scores"],utility,inp["candidate_mask"])
assert torch.isfinite(loss), loss
loss.backward()
prefixes = {
    "stage1": ("digital_encoder", "vehicle_encoder", "path_encoder", "temporal_lstm"),
    "stage2": ("digital_projection", "vehicle_projection", "path_projection", "gate_network"),
    "stage3": ("trp_encoder", "trp_identity", "beam_encoder", "beam_identity", "query_projection", "key_projection", "value_projection"),
    "stage4": ("candidate_scorer",),
}
grad = {}
for stage, names in prefixes.items():
    vals = [p.grad.norm().item() for n,p in model.named_parameters() if p.grad is not None and n.startswith(names)]
    grad[stage] = float(np.sqrt(np.square(vals).sum())) if vals else 0
assert all(v > 0 for v in grad.values()), grad

metrics = topk_ranking_metrics(out["candidate_scores"].detach(),utility,inp["candidate_mask"])
assert list(metrics) == ["1","3","5","7","9"]
assert all(np.isfinite(x["mean_utility_at_k"]) and np.isfinite(x["oracle_mean_utility_at_k"]) for x in metrics.values())
small = topk_ranking_metrics(torch.tensor([[[0.9,0.8,-torch.inf]]]),
    torch.tensor([[[1.0,2.0,99.0]]]),torch.tensor([[[True,True,False]]]))
assert small["1"]["topk_accuracy"]==0.0 and small["3"]["topk_accuracy"]==1.0
assert small["1"]["mean_utility_at_k"]==1.0 and small["3"]["mean_utility_at_k"]==1.5

variable = TemporalDistributedBeamRankingNetwork(**cfg).eval()
with torch.inference_mode():
    variable_out=variable(
        digital_twin_sequence=torch.randn(1,3,20),vehicle_sequence=torch.randn(1,3,20),
        path_survival_probs=torch.rand(1,3,3,2,H),path_quality_mean=torch.randn(1,3,3,2,H),
        path_quality_log_variance=torch.randn(1,3,3,2,H),path_embeddings=torch.randn(1,3,3,2,E),
        path_mask=torch.ones(1,3,3,2,dtype=torch.bool),path_directions=torch.randn(1,3,3,2,3),
        trp_features=torch.randn(1,3,3,8),beam_features=torch.randn(1,3,7,6),
        beam_directions=torch.randn(1,3,7,3),candidate_mask=torch.ones(1,3,7,dtype=torch.bool),
        temporal_mask=torch.ones(1,3,dtype=torch.bool),trp_indices=torch.arange(3).reshape(1,3),
        beam_indices=torch.arange(7).reshape(1,1,7).expand(1,3,7))
assert variable_out["candidate_scores"].shape==(1,3,7)

with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/"roundtrip.pt"
    payload={"model_config":cfg,"model_state_dict":model.state_dict(),"normalization":{"fit_split":"train","digital_mean":[0.0]},"dataset_manifest":{"scenario_split":{"train":["a"],"validation":["b"],"test":["c"]}},"mlp1_checkpoint":str(mlp1_ckpt)}
    torch.save(payload,path)
    loaded,_=load_checkpoint(path,device="cpu")
    _,roundtrip=load_checkpoint(path,device="cpu")
    assert roundtrip["normalization"]==payload["normalization"] and roundtrip["dataset_manifest"]==payload["dataset_manifest"]
    check={k:v.detach().cpu() if torch.is_tensor(v) else v for k,v in inp.items()}
    reloaded=loaded(**check)["candidate_scores"]
    torch.testing.assert_close(reloaded,out["candidate_scores"].detach().cpu())

print({"device":device,"mlp1_checkpoint":"loaded; 8 held-out examples inferred","mlp1_outputs":{k:list(v.shape) for k,v in actual.items() if torch.is_tensor(v)},"mlp1_to_mlp2_forward":"pass; output shape "+str(list(integrated["candidate_scores"].shape)),"mlp2_candidate_shape":list(out["candidate_scores"].shape),"configurable_candidate_shape":list(variable_out["candidate_scores"].shape),"stage_gradient_norms":grad,"topk_cutoffs":list(metrics),"masked_candidates_excluded":True,"complete_checkpoint_roundtrip":"pass"})
