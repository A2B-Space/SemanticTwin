"""Independent MLP-2 job/state manager; never mutates the MLP-1 manager."""
from __future__ import annotations
import copy,json,threading,time
from pathlib import Path
from mlp2_data import ROOT,discover_mlp2_assets
from beam_pipeline import prepare_from_rt
from mlp2_training import EXPERIMENT_ROOT,train_mlp2,evaluate_checkpoint

class MLP2Manager:
    def __init__(self):
        self.lock=threading.RLock();self.assets=discover_mlp2_assets();self.prepared=None;self.dataset_dir=None
        self.results={};self.thread=None;self.pause_event=threading.Event();self.stop_event=threading.Event()
        self.state={"status":self.assets["status"],"message":"MLP-2 input inspection complete.","progress":None,
                    "progress_mode":"indeterminate","history":[],"error":None,"updated_at":time.time()}
        self._load_previous_results()
    def _load_previous_results(self):
        root=EXPERIMENT_ROOT
        dirs=sorted(root.glob("mlp2-*"),key=lambda p:p.stat().st_mtime,reverse=True) if root.exists() else []
        for d in dirs:
            s=d/"training_summary.json"
            if s.exists():
                try:summary=json.loads(s.read_text(encoding="utf-8"))
                except Exception:continue
                self.state.update({"status":summary.get("status","idle"),"training_summary":summary,"history":summary.get("history",[]),"completed_checkpoint":summary.get("best_checkpoint") if summary.get("status")=="completed" else None,"latest_checkpoint":summary.get("latest_checkpoint")})
                if summary.get("dataset_directory"):
                    candidate=Path(summary["dataset_directory"])
                    if (candidate/"prepared_manifest.json").is_file():self.dataset_dir=candidate;self.prepared={"status":"ready"}
                for split in ("validation","test"):
                    f=d/f"{split}_metrics.json"
                    if f.exists():
                        try:self.results[split]=json.loads(f.read_text(encoding="utf-8"))
                        except Exception:pass
                break
    def snapshot(self,refresh=False):
        if refresh:self.assets=discover_mlp2_assets()
        with self.lock:
            ready=bool(self.prepared and self.prepared.get("status")=="ready" and self.dataset_dir)
            checkpoint=self.state.get("completed_checkpoint")
            completed=bool(self.state.get("status")=="completed" and checkpoint and Path(checkpoint).is_file())
            return {**copy.deepcopy(self.state),"assets":copy.deepcopy(self.assets),"prepared":copy.deepcopy(self.prepared),
                    "prepared_directory":str(self.dataset_dir) if self.dataset_dir else None,
                    "results":copy.deepcopy(self.results),"can_train":ready and self.state.get("status") not in ("training","preparing"),
                    "can_evaluate":completed,
                    "can_infer":bool(self.assets.get("mlp1_checkpoint") and not self.assets.get("blockers"))}
    def _update(self,data):
        with self.lock:self.state.update(data);self.state["updated_at"]=time.time()
    def prepare(self,seed=41):
        with self.lock:
            if self.thread and self.thread.is_alive():raise RuntimeError("An MLP-2 operation is already running.")
            self._update({"status":"preparing","message":"Checking beam codebook, synchronized beam labels and MLP-1 provenance.","error":None})
            def job():
                try:
                    result=prepare_from_rt(seed)
                    with self.lock:
                        self.prepared=result;self.dataset_dir=Path(result["output_directory"]) if result.get("output_directory") else None
                        self.assets=discover_mlp2_assets()
                    self._update({"status":result["status"],"progress":1.0,"progress_mode":"determinate",
                                  "message":("MLP-2 dataset is ready." if result["status"]=="ready" else (result.get("issues") or result.get("blockers") or ["Dataset unavailable."])[0]),"error":None})
                except Exception as e:self._update({"status":"failed","message":f"MLP-2 preparation failed: {e}","error":str(e)})
            self.thread=threading.Thread(target=job,daemon=True);self.thread.start()
    def _progress(self,e):self._update({**e,"progress_mode":"determinate" if e.get("progress") is not None else "indeterminate"})
    def start(self,config):
        with self.lock:
            if self.thread and self.thread.is_alive():raise RuntimeError("An MLP-2 operation is already running.")
            if not self.prepared or self.prepared.get("status")!="ready" or not self.dataset_dir:
                raise RuntimeError((self.assets.get("blockers") or ["Prepare an MLP-2 scenario-level beam utility dataset first."])[0])
            self.pause_event.clear();self.stop_event.clear();self._update({"status":"training","message":"Starting MLP-2 training with future beam utility labels.","progress":0.0,"history":[],"error":None})
            def job():
                try:
                    summary=train_mlp2(self.dataset_dir,config,self._progress,self.pause_event,self.stop_event)
                    self._update({"status":summary["status"],"progress":1.0 if summary["status"]=="completed" else self.state.get("progress"),"message":f"MLP-2 training {summary['status']}: {summary['epochs_completed']} epochs.","training_summary":summary,"completed_checkpoint":summary.get("best_checkpoint") if summary["status"]=="completed" else None,"latest_checkpoint":summary.get("latest_checkpoint"),"history":summary.get("history",[])})
                except Exception as e:self._update({"status":"failed","error":str(e),"message":f"MLP-2 training failed: {e}"})
            self.thread=threading.Thread(target=job,daemon=True);self.thread.start()
    def pause(self):
        if self.state.get("status")!="training":raise RuntimeError("MLP-2 is not training.")
        self.pause_event.set();self._update({"status":"paused","message":"Paused at a minibatch boundary."})
    def resume(self):
        if self.state.get("status")!="paused":raise RuntimeError("MLP-2 is not paused.")
        self.pause_event.clear();self._update({"status":"training","message":"MLP-2 training resumed."})
    def stop(self):
        if self.state.get("status") not in ("training","paused"):raise RuntimeError("MLP-2 has no active training job.")
        self.stop_event.set();self.pause_event.clear();self._update({"status":"stopping","message":"Stopping at the next minibatch boundary."})
    def evaluate(self,split):
        if split not in ("validation","test"):raise ValueError("Split must be validation or test.")
        if not self.snapshot()["can_evaluate"]:raise RuntimeError("A completed MLP-2 best checkpoint is required before evaluation.")
        def job():
            try:
                result=evaluate_checkpoint(self.state["completed_checkpoint"],self.dataset_dir,split);self.results[split]=result
                self._update({"status":"completed","message":f"MLP-2 {split} evaluation completed.","error":None})
            except Exception as e:self._update({"status":"completed","message":f"MLP-2 {split} evaluation failed.","error":str(e)})
        with self.lock:
            if self.thread and self.thread.is_alive():raise RuntimeError("An MLP-2 operation is already running.")
            self.thread=threading.Thread(target=job,daemon=True);self.thread.start()
    def checkpoints(self):
        return [{"path":str(p),"name":p.name,"modified":p.stat().st_mtime,"bytes":p.stat().st_size} for p in sorted(EXPERIMENT_ROOT.glob("mlp2-*/*.pt"),key=lambda x:x.stat().st_mtime,reverse=True)] if EXPERIMENT_ROOT.exists() else []
