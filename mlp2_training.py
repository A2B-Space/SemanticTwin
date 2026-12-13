"""Supervised MLP-2 training/evaluation on actual future beam SINR labels."""
from __future__ import annotations
import json, math, os, random, time, uuid
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from mlp1_inference import FrozenMLP1Inference
from mlp2_model import TemporalDistributedBeamRankingNetwork, listwise_utility_loss, topk_ranking_metrics

ROOT=Path(__file__).resolve().parent
EXPERIMENT_ROOT=ROOT/"data"/"mlp2"/"experiments"
ARRAYS=("digital_twin_sequence","vehicle_sequence","path_survival_probs","path_quality_mean",
        "path_quality_log_variance","path_embeddings","path_mask","path_directions",
        "trp_features","beam_features","beam_directions","candidate_mask","temporal_mask",
        "trp_indices","beam_indices","beam_utility")

class _Split(Dataset):
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as z:self.data={k:z[k] for k in z.files}
        self.n=len(self.data["beam_utility"])
    def __len__(self):return self.n
    def __getitem__(self,i):return {k:torch.from_numpy(np.asarray(self.data[k][i])) for k in ARRAYS}

def _model_config(split):
    a=split.data
    return {"digital_dim":a["digital_twin_sequence"].shape[-1],"vehicle_dim":a["vehicle_sequence"].shape[-1],
            "trp_feature_dim":a["trp_features"].shape[-1],"beam_feature_dim":a["beam_features"].shape[-1],
            "horizons":a["path_survival_probs"].shape[-1],"path_embedding_dim":a["path_embeddings"].shape[-1],
            "hidden_size":128,"max_trp_ids":max(64,int(a["trp_indices"].max())+1),
            "max_beam_ids":max(256,int(a["beam_indices"].max())+1),"dropout":.1}

def _forward(model,b):
    args={k:b[k] for k in ("digital_twin_sequence","vehicle_sequence","path_survival_probs",
        "path_quality_mean","path_quality_log_variance","path_embeddings","path_mask","path_directions",
        "trp_features","beam_features","beam_directions","candidate_mask","temporal_mask","trp_indices","beam_indices")}
    return model(**args)

def _grad_norms(model):
    groups={"stage1_temporal_context":("digital_encoder","vehicle_encoder","path_encoder","temporal_lstm"),
            "stage2_gated_fusion":("digital_projection","vehicle_projection","path_projection","gate_network"),
            "stage3_trp_conditioned_attention":("trp_encoder","trp_identity","beam_encoder","beam_identity","query_projection","key_projection","value_projection"),
            "stage4_shared_ranking_head":("candidate_scorer",)}
    result={}
    for name,prefixes in groups.items():
        grads=[p.grad.detach().norm(2)**2 for n,p in model.named_parameters() if p.grad is not None and n.startswith(prefixes)]
        result[name]=float(torch.sqrt(torch.stack(grads).sum()).cpu()) if grads else 0.0
    return result

def _eval(model,loader,device):
    model.eval();losses=[];rows=[]
    with torch.no_grad():
        for batch in loader:
            batch={k:v.to(device=device, non_blocking=device.type=="cuda") for k,v in batch.items()}
            out=_forward(model,batch); loss=listwise_utility_loss(out["candidate_scores"],batch["beam_utility"],batch["candidate_mask"])
            losses.append(float(loss.cpu()));rows.append((out["candidate_scores"].cpu(),batch["beam_utility"].cpu(),batch["candidate_mask"].cpu()))
    if not rows: return {"loss":None,"top_k":{},"count":0}
    scores=torch.cat([r[0] for r in rows]);utility=torch.cat([r[1] for r in rows]);mask=torch.cat([r[2] for r in rows])
    metrics=topk_ranking_metrics(scores,utility,mask)
    pred=scores.flatten(1).masked_fill(~mask.flatten(1),-torch.inf).argmax(-1)
    truth=utility.flatten(1).masked_fill(~mask.flatten(1),-torch.inf).argmax(-1)
    ntrp, nbeam=scores.shape[1:]
    confusion=np.zeros((ntrp*nbeam,ntrp*nbeam),dtype=np.int64)
    for t,p in zip(truth.tolist(),pred.tolist()):confusion[t,p]+=1
    return {"loss":float(np.mean(losses)),"top_k":metrics,"count":len(scores),
            "confusion_matrix":confusion.tolist(),"candidate_dimensions":{"trps":ntrp,"beams_per_trp":nbeam},
            "mean_utility_all_valid":float((utility*mask).sum()/mask.sum().clamp_min(1)),
            "ranking_semantics":"True optimal candidate is the valid TRP-beam pair with highest future spectral efficiency."}

def load_checkpoint(path,device="cpu"):
    ckpt=torch.load(path,map_location=device,weights_only=False)
    model=TemporalDistributedBeamRankingNetwork(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"],strict=True);model.to(device).eval()
    return model,ckpt

def train_mlp2(dataset_dir,config,progress_cb=None,pause_event=None,stop_event=None):
    ds=Path(dataset_dir);manifest=json.loads((ds/"prepared_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status")!="ready":raise RuntimeError("MLP-2 supervised dataset is not ready.")
    inference=FrozenMLP1Inference(manifest.get("mlp1_checkpoint"),device="cpu")
    if inference.checkpoint.get("training_state",{}).get("status")!="best":raise RuntimeError("MLP-2 requires the frozen completed MLP-1 best checkpoint.")
    if inference.checkpoint.get("dataset_manifest",{}).get("source_signature")!=manifest.get("mlp1_dataset_source_signature"):
        raise RuntimeError("MLP-2 records were generated from a different MLP-1 dataset/checkpoint provenance.")
    splits={n:_Split(ds/"splits"/f"{n}.npz") for n in ("train","validation","test")}
    split_manifest=manifest["scenario_split"]
    if set(split_manifest["train"])&set(split_manifest["validation"]) or set(split_manifest["train"])&set(split_manifest["test"]) or set(split_manifest["validation"])&set(split_manifest["test"]):
        raise RuntimeError("Scenario leakage detected between MLP-2 data splits.")
    model_cfg=_model_config(splits["train"])
    seed=int(config.get("seed",41));random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    requested_device=config.get("device","auto")
    if requested_device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA was selected, but this Python environment has no available CUDA device.")
    device=torch.device("cuda" if requested_device=="auto" and torch.cuda.is_available() else ("cpu" if requested_device=="auto" else requested_device))
    model=TemporalDistributedBeamRankingNetwork(**model_cfg).to(device)
    opt_cls=torch.optim.AdamW if config.get("optimizer","AdamW").lower()=="adamw" else torch.optim.Adam
    opt=opt_cls(model.parameters(),lr=float(config.get("learning_rate",.001)))
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=0.5,patience=max(1,int(config.get("lr_patience",3))))
    train_loader=DataLoader(splits["train"],batch_size=int(config.get("batch_size",16)),shuffle=True)
    val_loader=DataLoader(splits["validation"],batch_size=int(config.get("batch_size",16)),shuffle=False)
    epochs=int(config.get("epochs",40));patience=int(config.get("early_stopping_patience",8))
    expid=f"mlp2-{time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())}-{uuid.uuid4().hex[:6]}"; exp=EXPERIMENT_ROOT/expid;exp.mkdir(parents=True,exist_ok=False)
    history=[];best=math.inf;best_epoch=0;stale=0;started=time.perf_counter();was_stopped=False
    (exp/"config.json").write_text(json.dumps({**config,"seed":seed,"model_config":model_cfg,"device_actual":str(device),"architecture":"MLP2 four-stage TRBN","loss":"utility-soft-target listwise cross entropy"},indent=2),encoding="utf-8")
    for epoch in range(1,epochs+1):
        if stop_event is not None and stop_event.is_set():was_stopped=True;break
        model.train();running=[];epoch_start=time.perf_counter();norms=[];gate_rows=[];attention_rows=[]
        for bi,batch in enumerate(train_loader,1):
            while pause_event is not None and pause_event.is_set() and not (stop_event and stop_event.is_set()):time.sleep(.1)
            if stop_event is not None and stop_event.is_set():was_stopped=True;break
            batch={k:v.to(device=device,non_blocking=device.type=="cuda") for k,v in batch.items()}
            opt.zero_grad(set_to_none=True);out=_forward(model,batch)
            loss=listwise_utility_loss(out["candidate_scores"],batch["beam_utility"],batch["candidate_mask"])
            loss.backward();norms.append(_grad_norms(model));gate_rows.append(out["fusion_weights"].detach().mean(dim=(0,1)).cpu())
            attention_rows.append(out["path_attention_weights"].detach().mean(dim=(0,2)).cpu())
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.0);opt.step();running.append(float(loss.detach().cpu()))
            if progress_cb:progress_cb({"status":"training","epoch":epoch,"epochs":epochs,"batch":bi,"batches":len(train_loader),"progress":((epoch-1)+bi/max(1,len(train_loader)))/epochs,"train_loss":float(np.mean(running),),"device":str(device)})
        val=_eval(model,val_loader,device)
        if val["loss"] is not None:scheduler.step(val["loss"])
        lr=opt.param_groups[0]["lr"]
        elapsed_epoch=time.perf_counter()-epoch_start
        row={"epoch":epoch,"train_ranking_loss":float(np.mean(running)) if running else None,"validation_ranking_loss":val["loss"],"learning_rate":lr,"epoch_seconds":elapsed_epoch,
             "samples_per_second":len(splits["train"])/max(elapsed_epoch,1e-9),
             "gradient_norms":{k:float(np.mean([x[k] for x in norms])) for k in (norms[0] if norms else {})},
             "fusion_weights":({"digital_twin":float(np.mean([x[0] for x in gate_rows])),"vehicle":float(np.mean([x[1] for x in gate_rows])),"mlp1_multipath":float(np.mean([x[2] for x in gate_rows]))} if gate_rows else {}),
             "path_attention_by_trp":torch.stack(attention_rows).mean(dim=0).tolist() if attention_rows else [],
             "telemetry":{"gpu_utilization_percent":None,"gpu_memory_used_mb":float(torch.cuda.max_memory_allocated(device)/1e6) if device.type=="cuda" else None},
             "validation_top_k":val["top_k"]}
        history.append(row)
        payload={"model_name":"MLP-2 Temporal Distributed Beam Ranking Network","architecture_version":1,"model_config":model_cfg,"model_state_dict":model.state_dict(),"optimizer_state_dict":opt.state_dict(),"lr_scheduler_state_dict":scheduler.state_dict(),"epoch":epoch,"history":history,"config":config,"normalization":manifest["normalization"],"dataset_manifest":manifest,"random_seed":seed,"split_manifest":split_manifest,"mlp1_checkpoint":manifest["mlp1_checkpoint"],"mlp1_checkpoint_provenance":manifest["mlp1_checkpoint_signature"]}
        tmp=exp/"latest.pt.tmp";torch.save(payload,tmp);os.replace(tmp,exp/"latest.pt")
        if val["loss"] is not None and val["loss"]<best:
            best=val["loss"];best_epoch=epoch;stale=0
            p={**payload,"best_validation_loss":best};tmp=exp/"best.pt.tmp";torch.save(p,tmp);os.replace(tmp,exp/"best.pt")
        else:stale+=1
        (exp/"history.json").write_text(json.dumps({"epochs":history},indent=2),encoding="utf-8")
        if progress_cb:progress_cb({"status":"training","phase":"epoch_complete","epoch":epoch,"epochs":epochs,"progress":epoch/epochs,"history":history,"train_loss":row["train_ranking_loss"],"validation_loss":row["validation_ranking_loss"],"learning_rate":lr,"epoch_seconds":row["epoch_seconds"],"device":str(device)})
        if stale>=patience:break
    status="stopped" if was_stopped else ("completed" if best_epoch else "stopped")
    summary={"status":status,"experiment_id":expid,"dataset_directory":str(ds),"best_epoch":best_epoch,"best_validation_ranking_loss":None if not best_epoch else best,"best_checkpoint":str(exp/"best.pt") if best_epoch else None,"latest_checkpoint":str(exp/"latest.pt") if history else None,"early_stopped":stale>=patience,"stop_requested":was_stopped,"epochs_completed":len(history),"elapsed_seconds":time.perf_counter()-started,"device":str(device),"history":history}
    (exp/"training_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    if progress_cb:progress_cb({**summary,"phase":"completed","progress":1.0 if status=="completed" else None})
    return summary

def evaluate_checkpoint(checkpoint_path,dataset_dir,split_name):
    if split_name not in ("validation","test"):raise ValueError("Use validation or held-out test split.")
    model,ckpt=load_checkpoint(checkpoint_path,"cuda" if torch.cuda.is_available() else "cpu")
    manifest=json.loads((Path(dataset_dir)/"prepared_manifest.json").read_text(encoding="utf-8"))
    if ckpt["dataset_manifest"]["source_signature"]!=manifest["source_signature"]:raise RuntimeError("Checkpoint and MLP-2 dataset versions differ.")
    loader=DataLoader(_Split(Path(dataset_dir)/"splits"/f"{split_name}.npz"),batch_size=128,shuffle=False)
    result=_eval(model,loader,next(model.parameters()).device)
    result.update({"split":split_name,"status":"complete","experiment_id":ckpt.get("dataset_manifest",{}).get("experiment_id"),"evaluated_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"test_used_for_training_or_selection":False if split_name=="test" else None})
    out=Path(checkpoint_path).parent/f"{split_name}_metrics.json";out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result
