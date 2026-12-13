"""Paired held-out single-receiver traces competing for beam probes in replay."""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from beam_pipeline import MODEL_INPUTS
from mlp2_training import load_checkpoint

DATA = ROOT / "data/mlp2/datasets/rt-v1-36ea4695dec5e369"
WEIGHTS = ROOT / "data/mlp2/experiments/mlp2-20261202T162407Z-73f6be/best.pt"
PARENT = ROOT / "data/mlp1/experiments/mlp1-20261202T154430Z-533e6f/best.pt"
FLOOR = 1.0
K = 3

def load_split(name, ranker, norms):
    with np.load(DATA / "splits" / f"{name}.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    with torch.inference_mode():
        scores = ranker(**{key: torch.from_numpy(data[key]) for key in MODEL_INPUTS})
    data["scores"] = scores["candidate_scores"].numpy().reshape(-1, 104)
    assert np.isfinite(data["scores"]).all()
    data["rank"] = np.argsort(-data["scores"], axis=1, kind="stable")
    data["utility"] = data["beam_utility"].reshape(-1, 104)
    # Recover physical forecast units from the train-normalized inputs.
    mu = data["path_quality_mean"][:, -1, :, :, 0]
    mu = mu * norms["path_quality_mean"]["std"][0] + norms["path_quality_mean"]["mean"][0]
    v = data["path_quality_log_variance"][:, -1, :, :, 0]
    v = v * norms["path_quality_log_variance"]["std"][0] + norms["path_quality_log_variance"]["mean"][0]
    survival = data["path_survival_probs"][:, -1, :, :, 0]
    mask = data["path_mask"][:, -1]
    angles = np.einsum("nrbd,nrpd->nrbp", data["beam_directions"], data["path_directions"][:, -1])
    # Use path direction and forecast gain to summarize paths for each beam.
    weights = np.exp(12 * (angles - 1) + np.log(10) * (mu[:, :, None, :] + 120) / 10)
    weights *= mask[:, :, None, :]
    weights /= np.maximum(weights.sum(axis=-1, keepdims=True), 1e-18)
    def aggregate(values):
        return np.sum(weights * values[:, :, None, :], axis=-1).reshape(-1,104)
    available = np.repeat(mask.any(-1), 52, axis=1)
    scores = data["scores"]
    data["risk_features"] = np.stack([
        scores, scores.max(axis=1, keepdims=True)-scores,
        aggregate(survival), np.where(available,aggregate(mu),-145),
        aggregate(v), available],axis=-1)
    return data

def segments(data):
    """Return strictly consecutive runs, separated at all observed gaps."""
    result = {}
    for run in np.unique(data["run_id"]):
        indices = np.flatnonzero(data["run_id"] == run)
        indices = indices[np.argsort(data["decision_frame"][indices])]
        cuts = np.where((np.diff(data["decision_frame"][indices]) != 1) |
                        (data["trajectory_id"][indices][1:] != data["trajectory_id"][indices][:-1]))[0] + 1
        result[run] = np.split(indices, cuts)
    return result

def fit_risk(train, columns):
    features, labels = [], []
    ranks = train["rank"]
    for groups in segments(train).values():
        for segment in groups:
            for i, row in enumerate(segment):
                candidates = np.unique(np.r_[ranks[row,:5],*(ranks[segment[i-gap],:3] for gap in (1,2,4) if i>=gap)])
                features.extend(train["risk_features"][row,candidates])
                labels.extend(train["utility"][row,candidates]<FLOOR)
    return make_pipeline(StandardScaler(), LogisticRegression(random_state=41)).fit(np.asarray(features)[:, columns],labels)

def make_pairs(data):
    by_run = segments(data)
    # Two longest distinct held-out captures, selected by decision count.
    runs = sorted(by_run, key=lambda run: -sum(map(len, by_run[run])))[:2]
    for a,b in itertools.product(*(by_run[r] for r in runs)):
        length = min(len(a),len(b))
        if length < 12:
            continue
        matches = [(a[:length],b[:length]),(a[-length:],b[-length:])]
        if np.array_equal(matches[0], matches[1]):
            matches.pop()
        for alignment, pair in enumerate(matches):
            for role in (0,1):
                yield tuple(pair), role, alignment

def replay(data, failure, pair, initial_priority, policy, period, frames=None):
    utility, rank = data["utility"],data["rank"]
    # Symmetric warm-start probe transaction, excluded from all metrics.
    def best_from(row,candidates):
        return candidates[np.argmax(utility[row,candidates])]
    held = np.array([best_from(pair[u][0],rank[pair[u][0],:K]) for u in (0,1)])
    last = np.zeros(2,dtype=int)
    events = []
    for t in range(1,len(pair[0])):
        high = (initial_priority + (t-1)//8) % 2
        row = np.array([p[t] for p in pair])
        age = t-last
        chosen = None
        if (t-1) % period == 0:
            if policy == "round_robin":
                chosen = ((t-1)//period) % 2
            elif age.max() >= 5*period:
                chosen = int(age.argmax())
            elif policy == "dispatch_only":
                chosen = high
            else:
                current_risk = failure[row,held]
                alternatives = failure[row[:,None],rank[row,:K]].min(axis=1)
                gain = np.maximum(0,current_risk-alternatives)
                priority = np.ones(2)
                priority[high] = 2
                chosen = int(np.argmax(priority*(.25+.5*current_risk+gain)+.2*np.minimum(age/(5*period),1)))
            # Next-observation probe outcomes select the installed candidate.
            options = rank[row[chosen],:K]
            held[chosen] = best_from(row[chosen], options)
            last[chosen] = t
        if frames is not None:
            frames.append({
                "slot": t,
                "vehicles": [
                    {"position": data["position"][row[u]].tolist(),
                     "heading": data["heading"][row[u]].tolist(),
                     "nodes": data["node_positions"][row[u]].tolist(),
                     "node": int(data["trp_indices"][row[u], held[u] // 52]),
                     "beam": int(data["beam_indices"][row[u], held[u] // 52, held[u] % 52]),
                     "utility": round(float(utility[row[u], held[u]]), 5),
                     "outage": bool(utility[row[u], held[u]] < FLOOR),
                     "age": int(t-last[u]), "priority": bool(u==high), "probed": bool(u==chosen),
                     "source_frame": int(data["decision_frame"][row[u]]),
                     "source_time": round(float(data["timestamp"][row[u]]), 4)}
                    for u in (0,1)],
            })
        for u in (0,1):
            events.append((u==high, float(utility[row[u],held[u]]), t-int(last[u]), u==chosen))
    return events

def evaluate(data, failure, policy, period, cases, episodes):
    events = []
    for pair,role,_ in cases:
        frames = []
        events.extend(replay(data,failure,pair,role,policy,period,frames))
        episodes.append(frames)
    e = np.asarray(events)
    high, low = e[e[:,0]==1],e[e[:,0]==0]
    return {"policy":policy,"probe_period_slots":period,"episodes":len(cases),
            "decisions":len(high),"probes":int(e[:,3].sum()*K),
            "priority_outage_pct":100*float((high[:,1]<FLOOR).mean()),
            "other_outage_pct":100*float((low[:,1]<FLOOR).mean()),
            "priority_utility":float(high[:,1].mean()),"other_utility":float(low[:,1].mean()),
            "priority_age_slots":float(high[:,2].mean()),"other_age_slots":float(low[:,2].mean()),
            "priority_update_share_pct":100*float(high[:,3].sum()/e[:,3].sum())}

def main():
    torch.set_num_threads(2)
    model,checkpoint = load_checkpoint(WEIGHTS)
    manifest=json.loads((DATA/"prepared_manifest.json").read_text())
    assert checkpoint["dataset_manifest"]["source_signature"]==manifest["source_signature"]
    assert hashlib.sha256(PARENT.read_bytes()).hexdigest()==manifest["mlp1_checkpoint_signature"]
    train=load_split("train",model,manifest["normalization"])
    test=load_split("test",model,manifest["normalization"])
    x=test["risk_features"]
    failure = {}
    for policy,columns in (("dispatch_forecast",slice(None)),("dispatch_rank_risk",slice(2))):
        risk_model = fit_risk(train, columns)
        failure[policy] = risk_model.predict_proba(x.reshape(-1,x.shape[-1])[:, columns])[:,1].reshape(x.shape[:2])
    cases=list(make_pairs(test))
    assert cases and all(test["run_id"][pair[0][0]]!=test["run_id"][pair[1][0]] for pair,_,_ in cases)
    for split in (train,test):
        assert len(np.unique(split["trp_indices"],axis=0))==1
        assert np.all(split["candidate_mask"])
    vehicle_norm = manifest["normalization"]["vehicle_sequence"]
    radio_norm = manifest["normalization"]["trp_features"]
    vehicle = test["vehicle_sequence"][:, -1] * vehicle_norm["std"] + vehicle_norm["mean"]
    radio = test["trp_features"][:, -1] * radio_norm["std"] + radio_norm["mean"]
    position = vehicle[:, 6:9]
    test["position"] = position.round(3)
    test["heading"] = vehicle[:, [5,4]].round(5)
    test["node_positions"] = (radio[:,:,:3] + position[:,None,:]).round(3)
    results, replays = [], {}
    policies = ("round_robin","dispatch_only","dispatch_rank_risk","dispatch_forecast")
    for period in (1,2):
        for policy in policies:
            episodes = []
            results.append(evaluate(test,failure.get(policy),policy,period,cases,episodes))
            replays[f"{policy}:{period}"] = episodes
    for period in (1,2):
        assert len({r["probes"] for r in results if r["probe_period_slots"]==period})==1
    out=Path(__file__).resolve().parent
    with (out/"comparison.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=results[0]);writer.writeheader();writer.writerows(results)
    meta=[{"runs":[str(test["run_id"][p[0]]) for p in pair],
           "frames":[[int(test["decision_frame"][p[0]]),int(test["decision_frame"][p[-1]])] for p in pair],
           "initial_priority":role,"alignment":align} for pair,role,align in cases]
    (out/"episode_manifest.json").write_text(json.dumps(meta,indent=2))
    package = {"summary":results,"episodes":meta,"replays":replays,"threshold":FLOOR,"shortlist":K}
    (ROOT/"ambulance-data.js").write_text("window.ambulanceData = "+json.dumps(package,separators=(",",":"))+";\n",encoding="utf-8")
    for row in results:print(row)

if __name__=="__main__":
    main()
