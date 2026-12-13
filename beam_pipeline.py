"""Build beam-ranking examples from saved RT paths and a frozen path predictor."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mlp1_data import (_assign_tracks, _context_features, _feature_vector, _json,
                       _load_raw, MIN_HISTORY, ROOT, atomic_write_json)
from mlp1_inference import FrozenMLP1Inference

BASE = ROOT / "data/mlp2"
MODEL_INPUTS = ("digital_twin_sequence", "vehicle_sequence", "path_survival_probs",
                "path_quality_mean", "path_quality_log_variance", "path_embeddings",
                "path_mask", "path_directions", "trp_features", "beam_features",
                "beam_directions", "candidate_mask", "temporal_mask", "trp_indices", "beam_indices")
NORMALIZED = ("digital_twin_sequence","vehicle_sequence","path_quality_mean",
              "path_quality_log_variance","path_embeddings","trp_features","beam_features")


def direction(row):
    az, zen = row["departure_azimuth_rad"], row["departure_zenith_rad"]
    return np.array([np.cos(az)*np.sin(zen), np.sin(az)*np.sin(zen), np.cos(zen)])


class BeamPipeline:
    def __init__(self, checkpoint=None):
        self.path_model = FrozenMLP1Inference(checkpoint)
        with (BASE/"s3_beam_codebook.csv").open() as stream:
            beams = list(csv.DictReader(stream))
        self.directions = np.array([[float(b[k]) for k in ("u_x_local","u_y_local","u_z_local")] for b in beams], np.float32)
        self.weights = np.array([[complex(float(b[f"w{i:02}_real"]),float(b[f"w{i:02}_imag"])) for i in range(64)] for b in beams])
        self.positions = np.load(BASE/"s3_positions.npy")

    def utility(self, rows):
        # Fixed global axes, isotropic array elements, carrier-frequency CFR.
        channel = np.zeros(64, complex)
        for row in rows:
            channel += complex(row["coefficient_real"],row["coefficient_imag"]) * np.exp(
                2j*np.pi*(self.positions @ direction(row)))
        # Equal 0 dBm TX, -94 dBm receiver noise, orthogonal transmissions.
        return np.log2(1 + 10**9.4 * abs(self.weights @ channel)**2).astype(np.float32)

    def path_tokens(self, groups, scenes):
        tokens = defaultdict(dict)
        windows, keys = [], []
        for tx,rows in groups.items():
            _assign_tracks(rows)
            histories = defaultdict(list)
            for row in sorted(rows,key=lambda r:r["frame_index"]):
                track = row["_track_id"]
                if not track: continue
                f = row["frame_index"]
                s = scenes[f]
                nodes = {n["id"]:n for n in _json(s["radio_nodes_json"],[])}
                hist = histories[track]
                hist.append((_feature_vector(row),_context_features(s,tx,nodes)))
                if len(hist)<MIN_HISTORY: continue
                window=np.zeros((2,10,20),np.float32)
                recent=hist[-10:]
                window[:,:len(recent)]=np.array(recent).transpose(1,0,2)
                windows.append((window,len(recent)))
                keys.append((f,tx,track,direction(row)))
        for offset in range(0,len(keys),256):
            chunk=windows[offset:offset+256]
            x=torch.from_numpy(np.stack([w for w,n in chunk]))
            mask=torch.arange(10)[None,:]<torch.tensor([n for w,n in chunk])[:,None]
            forecast=self.path_model.predict(x[:,0],x[:,1],mask,mask,mask,normalized=False)
            values=[forecast[k].cpu().numpy() for k in ("survival_probs","quality_mean_db","quality_log_variance_db","path_embeddings")]
            for i,(frame,tx,track,vec) in enumerate(keys[offset:offset+256]):
                tokens[frame,tx][track]=[v[i] for v in values]+[vec]
        return tokens

    def example(self,frames,scenes,txs,tokens):
        times=len(frames)
        h=len(self.path_model.horizons)
        out={k:np.zeros((times,2,4,d),np.float32) for k,d in zip(
            ("path_survival_probs","path_quality_mean","path_quality_log_variance","path_embeddings","path_directions"),(h,h,h,64,3))}
        out["path_mask"]=np.zeros((times,2,4),bool)
        contexts=[]
        for f in frames:
            s=scenes[f]
            nodes={n["id"]:n for n in _json(s["radio_nodes_json"],[])}
            contexts.append([_context_features(s,tx,nodes) for tx in txs])
        ctx=np.array(contexts,np.float32)
        for r,tx in enumerate(txs):
            tracks=list(dict.fromkeys(track for f in reversed(frames) for track in tokens[f,tx]))[:4]
            for t,f in enumerate(frames):
                for p,track in enumerate(tracks):
                    vals=tokens[f,tx].get(track)
                    if vals is None:continue
                    out["path_mask"][t,r,p]=True
                    for k,v in zip(("path_survival_probs","path_quality_mean","path_quality_log_variance","path_embeddings","path_directions"),vals):
                        out[k][t,r,p]=v
        vehicle=ctx[:,0,4:13]
        acceleration=np.zeros((times,3),np.float32)
        acceleration[1:]=np.diff(vehicle[:,:3],axis=0)/np.maximum(np.diff(ctx[:,0,-1: ],axis=0),.001)
        beams=np.broadcast_to(self.directions,(2,*self.directions.shape)).copy()
        out.update(digital_twin_sequence=ctx[:,0,13:],vehicle_sequence=np.concatenate((vehicle,acceleration),axis=1),
                   trp_features=ctx[:,:,:4],beam_features=beams,beam_directions=beams,
                   trp_indices=np.array([int(tx.split("-")[-1]) for tx in txs]),
                   beam_indices=np.tile(np.arange(len(self.weights)),(2,1)),candidate_mask=np.ones(beams.shape[:2],bool),
                   temporal_mask=np.ones(times,bool))
        return out


def prepare_from_rt(seed=41):
    pipeline=BeamPipeline()
    checkpoint=pipeline.path_model.checkpoint_path
    signature=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    source=pipeline.path_model.checkpoint["dataset_manifest"]
    directory=BASE/"datasets"/("rt-v1-"+signature[:16])
    manifest_file=directory/"prepared_manifest.json"
    if manifest_file.exists():
        return dict(status="ready",output_directory=str(directory),manifest=json.loads(manifest_file.read_text()))
    rows,_,_,scenes=_load_raw()
    allowed={s["run_id"] for s in source["scenarios"]}
    by_run=defaultdict(dict)
    paths=defaultdict(lambda:defaultdict(list))
    for s in scenes:
        if s["_run_id"] in allowed: by_run[s["_run_id"],s["_trajectory_id"]][s["frame_index"]]=s
    for row in rows:
        if row["_run_id"] in allowed:paths[row["_run_id"],row["_trajectory_id"]][row["tx_id"]].append(row)
    parts=defaultdict(list)
    for key,frame_map in by_run.items():
        ordered=sorted(frame_map)
        group=frame_map[ordered[0]]["_scenario_id"]
        split=next(n for n in ("train","validation","test") if group in source["scenario_split"][n])
        txs=sorted(n["id"] for n in _json(frame_map[ordered[0]]["radio_nodes_json"],[]))[:2]
        if len(txs)<2:continue
        grouped={tx:paths[key][tx] for tx in txs}
        tokens=pipeline.path_tokens(grouped,frame_map)
        utilities={}
        for tx,records in grouped.items():
            grouped_frames=defaultdict(list)
            for row in records:grouped_frames[row["frame_index"]].append(row)
            for f in ordered:utilities[f,tx]=pipeline.utility(grouped_frames[f])
        for f in ordered:
            frames=list(range(f-9,f+1))
            if any(k not in frame_map for k in frames+[f+1]):continue
            utility=np.stack([utilities[f+1,tx] for tx in txs])
            if not utility.any():continue
            item=pipeline.example(frames,frame_map,txs,tokens)
            item.update(beam_utility=utility,run_id=key[0],scenario_id=group,trajectory_id=key[1],decision_frame=f,
                        timestamp=frame_map[f]["timestamp_sim_s"])
            parts[split].append(item)
    if any(not parts[k] for k in ("train","validation","test")):
        raise ValueError("Each MLP-1 scenario split needs a contiguous target trajectory of at least 11 frames with future RT paths.")
    arrays={s:{k:np.stack([row[k] for row in items]) for k in items[0]} for s,items in parts.items()}
    norm={}
    for k in NORMALIZED:
        x=arrays["train"][k]
        vals=x[arrays["train"]["path_mask"]] if k.startswith("path_") else x.reshape(-1,x.shape[-1])
        mean=vals.mean(0) if len(vals) else np.zeros(x.shape[-1])
        std=vals.std(0) if len(vals) else np.ones(x.shape[-1])
        std[std<1e-6]=1
        norm[k]=dict(mean=mean.tolist(),std=std.tolist())
        for arr in arrays.values(): arr[k]=np.clip((arr[k]-mean)/std,-12,12).astype(np.float32)
    (directory/"splits").mkdir(parents=True,exist_ok=True)
    for split,arr in arrays.items(): np.savez_compressed(directory/"splits"/f"{split}.npz",**arr)
    manifest=dict(status="ready",source_signature=signature+"-rt-v1",mlp1_checkpoint=str(checkpoint),
                  mlp1_checkpoint_signature=signature,mlp1_dataset_source_signature=source["source_signature"],
                  scenario_split=source["scenario_split"],normalization=norm,counts={s:len(v) for s,v in parts.items()},
                  future_horizon_observations=1,codebook="s3_beam_codebook.csv",communication_assumptions=
                  "Fixed global 8x8 half-wavelength isotropic UPA, coherent center-frequency paths, independent beams, 0 dBm TX, -94 dBm noise. Utility log2(1+SNR), next observation.")
    atomic_write_json(manifest_file,manifest)
    return dict(status="ready",output_directory=str(directory),manifest=manifest)
