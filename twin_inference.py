"""Model Studio inference and deployment on the local Digital Twin."""
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from beam_pipeline import BASE, BeamPipeline, MODEL_INPUTS
from mlp1_data import ROOT, _json, _read_parquet, atomic_write_json
from mlp1_inference import FrozenMLP1Inference
from mlp2_training import load_checkpoint

DEPLOYMENT = BASE/"deployment.json"


@lru_cache(maxsize=2)
def models(path):
    ranker, checkpoint = load_checkpoint(path, "cpu")
    parent = Path(checkpoint["mlp1_checkpoint"])
    if hashlib.sha256(parent.read_bytes()).hexdigest()!=checkpoint["mlp1_checkpoint_provenance"]:
        raise ValueError("The saved MLP-1 weights differ from the MLP-2 training checkpoint.")
    return BeamPipeline(parent),ranker,checkpoint


def prediction(weights,example,include_scores=False):
    pipeline,ranker,ckpt=models(weights)
    batch={k:torch.as_tensor(example[k])[None] for k in MODEL_INPUTS}
    with torch.inference_mode(): scores=ranker(**batch)["candidate_scores"][0].numpy()
    valid=np.flatnonzero(example["candidate_mask"].ravel())
    ids=valid[np.argsort(-scores.ravel()[valid],kind="stable")[:9]]
    ranking=[{"node":int(example["trp_indices"][i//scores.shape[1]]),"beam":int(i%scores.shape[1]),
             "score":float(scores.ravel()[i])} for i in ids]
    result={"ranking":ranking}
    if include_scores:
        result.update(scores=np.where(np.isfinite(scores),scores,0).tolist(),nodes=example["trp_indices"].tolist())
    return result


def deploy(weights):
    if not weights: raise ValueError("Train MLP-2 first.")
    _,_,ckpt=models(weights)
    record={"mlp2":str(weights),"mlp1":ckpt["mlp1_checkpoint"]}
    atomic_write_json(DEPLOYMENT,record)
    return record


def live_prediction(run,frame):
    if not DEPLOYMENT.exists():return {"message":"Deploy the trained pair from Model Studio."}
    if Path(run).name!=run or not run.startswith("st-"):raise ValueError("Invalid capture ID")
    root=ROOT/"data/live_acquisitions"/("run_id="+run)
    weight=json.loads(DEPLOYMENT.read_text())["mlp2"]
    pipeline,_,ckpt=models(weight)
    scenes,groups={},{}
    for i in range(max(1,frame-18),frame+1):
        d=root/f"frame={i:06d}"
        s=_read_parquet(d/"scene.parquet")[0]
        if scenes and s["target_vehicle_id"]!=scenes[max(scenes)]["target_vehicle_id"]:
            scenes.clear();groups.clear()
        scenes[i]=s
        for row in _read_parquet(d/"paths.parquet"):
            row.update(_scenario_id=run,_trajectory_id=str(s["target_vehicle_id"]))
            groups.setdefault(row["tx_id"],[]).append(row)
    if len(scenes)<10:return {"message":"Collecting ten observations for the current target."}
    txs=sorted(n["id"] for n in _json(s["radio_nodes_json"],[]))[:2]
    tokens=pipeline.path_tokens({tx:groups.get(tx,[]) for tx in txs},scenes)
    example=pipeline.example(sorted(scenes)[-10:],scenes,txs,tokens)
    for k,v in ckpt["normalization"].items():
        example[k]=np.clip((example[k]-v["mean"])/v["std"],-12,12).astype(np.float32)
    return {"frame":frame,"target":s["target_vehicle_id"],**prediction(weight,example)}


def path_prediction(weights,index):
    model=FrozenMLP1Inference(weights,device="cpu")
    dataset=next(p.parent for p in (ROOT/"data/mlp1/datasets").glob("*/prepared_manifest.json")
                 if json.loads(p.read_text())["source_signature"]==model.source_signature and
                 json.loads(p.read_text())["normalization"]==model.checkpoint["normalization"])
    with np.load(dataset/"splits/test.npz") as z:
        i=index%len(z["anchor_frame"])
        out=model.predict(*(torch.from_numpy(z[k][i:i+1]) for k in
                            ("path_sequence","context_sequence","path_mask","context_mask","temporal_mask")))
        return {"frame":int(z["anchor_frame"][i]),"node":str(z["tx_id"][i]),"horizons":list(model.horizons),
                "survival":out["survival_probs"][0].tolist(),"quality":out["quality_mean_db"][0].tolist()}


def heldout(weights):
    _,_,ck=models(weights)
    d=BASE/"datasets"/("rt-v1-"+ck["mlp1_checkpoint_provenance"][:16])
    return np.load(d/"splits/test.npz",allow_pickle=False)


def replay(weights,index):
    with heldout(weights) as z:
        i=index%len(z["decision_frame"])
        return {"frame":int(z["decision_frame"][i]),"run":str(z["run_id"][i]),**prediction(weights,{k:z[k][i] for k in MODEL_INPUTS},True)}


def experiment(weights):
    if DEPLOYMENT.is_file():
        weights=json.loads(DEPLOYMENT.read_text())["mlp2"]
    else:
        raise ValueError("Deploy the trained pair before running the experiment.")
    _,model,_=models(weights)
    with heldout(weights) as z:
        with torch.inference_mode():
            scores=torch.cat([model(**{k:torch.from_numpy(z[k][i:i+32]) for k in MODEL_INPUTS})["candidate_scores"].flatten(1)
                              for i in range(0,len(z["timestamp"]),32)])
        probs=scores.softmax(1).numpy()
        truth=z["beam_utility"].reshape(len(probs),-1).argmax(1)
        times=z["timestamp"];trajs=z["trajectory_id"];runs=z["run_id"];frames=z["decision_frame"]
    order=np.lexsort((frames,trajs,runs))
    results=[]
    for policy,period in (("Every observation",0),("Every 5 observations",-1),("Every 0.5 s",.5),("Every 1 s",1),("Every 2 s",2),("Frozen JS ≥ 0.005",-2)):
        sent=0;hits=[];ages=[];last=None
        for j,i in enumerate(order):
            new=j==0 or (runs[i],trajs[i],frames[i]-1)!=(runs[order[j-1]],trajs[order[j-1]],frames[order[j-1]])
            if new: steps=0
            fire=new or period==0
            if not fire:
                if period==-1:fire=steps%5==0
                elif period>0:fire=times[i]-times[last]>=period
                else:
                    p,q=probs[i],probs[last];m=(p+q)/2
                    fire=.5*(p*np.log((p+1e-12)/(m+1e-12))+q*np.log((q+1e-12)/(m+1e-12))).sum()>=.005
            if fire:last=i;sent+=1
            rank=np.argsort(-probs[last],kind="stable")
            hits.append([truth[i] in rank[:k] for k in (1,3,5)])
            ages.append(times[i]-times[last]);steps+=1
        rates=np.mean(hits,axis=0)*100
        results.append(dict(policy=policy,observations=len(order),transmissions=sent,transmission_rate_pct=100*sent/len(order),
                            mean_aoi_s=float(np.mean(ages)),top1_pct=rates[0],top3_pct=rates[1],top5_pct=rates[2]))
    with (BASE/"frozen_policy_test_summary_unit3.csv").open() as stream: reference=list(csv.DictReader(stream))
    report=dict(checkpoint=weights,twin=results,deepsense=reference)
    atomic_write_json(Path(weights).parent/"policy_experiment.json",report)
    return report
