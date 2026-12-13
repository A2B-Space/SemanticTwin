"""Local HTTP/SSE API for the MLP-1 research workspace."""
from __future__ import annotations
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs
from mlp1_backend import MLP1Manager
from mlp2_backend import MLP2Manager
from mlp2_data import read_sionna_timeline

manager = MLP1Manager()
mlp2_manager = MLP2Manager()

class Handler(BaseHTTPRequestHandler):
    server_version = "SemanticTwinMLP1/1.0"
    def log_message(self, *_): pass
    def _json(self, data, code=200):
        body=json.dumps(data, default=str).encode()
        self.send_response(code); self.send_header("Content-Type","application/json")
        self.send_header("Access-Control-Allow-Origin","*"); self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_OPTIONS(self):
        self.send_response(204); self.send_header("Access-Control-Allow-Origin","*"); self.send_header("Access-Control-Allow-Methods","GET,POST,OPTIONS"); self.send_header("Access-Control-Allow-Headers","Content-Type"); self.end_headers()
    def do_GET(self):
        parsed=urlparse(self.path);route=parsed.path;query=parse_qs(parsed.query)
        if route == "/api/datasets":
            from mlp1_data import discover_raw_dataset
            self._json(discover_raw_dataset()["scenarios"]); return
        if route == "/api/mlp2/status": self._json(mlp2_manager.snapshot(refresh=True)); return
        if route == "/api/mlp2/checkpoints": self._json({"checkpoints":mlp2_manager.checkpoints()}); return
        if route == "/api/mlp2/timeline":
            try:self._json(read_sionna_timeline(query.get("run_id",[""])[0],int(query.get("frame",["1"])[0])))
            except Exception as exc:self._json({"error":str(exc)},400)
            return
        if route == "/api/mlp1/events":
            self.send_response(200); self.send_header("Content-Type","text/event-stream"); self.send_header("Cache-Control","no-cache"); self.send_header("Access-Control-Allow-Origin","*"); self.send_header("Connection","keep-alive"); self.end_headers()
            try:
                while True:
                    payload=manager.snapshot()
                    self.wfile.write(("data: "+json.dumps(payload,default=str)+"\n\n").encode()); self.wfile.flush(); time.sleep(1)
            except (BrokenPipeError,ConnectionResetError): pass
            return
        if route == "/api/mlp1/status": self._json(manager.snapshot(refresh=True)); return
        if route == "/api/mlp1/checkpoints": self._json({"checkpoints":manager.checkpoints()}); return
        self._json({"error":"Not found"},404)
    def do_POST(self):
        if self.headers.get("Origin") not in (None,"http://127.0.0.1:8881","http://localhost:8881"):
            return self._json({"error":"Open the local Model Studio to run this action."},403)
        try:
            route=urlparse(self.path).path
            n=int(self.headers.get("Content-Length",0)); data=json.loads(self.rfile.read(n) or b"{}")
            if route in ("/api/mlp1/infer","/api/mlp2/infer","/api/mlp2/deploy","/api/mlp2/experiment","/api/mlp2/live"):
                import twin_inference as inference
                weight=mlp2_manager.state.get("completed_checkpoint")
                if route.endswith("/live"): result=inference.live_prediction(str(data["run"]),int(data["frame"]))
                elif route.endswith("/deploy"): result=inference.deploy(weight)
                elif route.endswith("/experiment"): result=inference.experiment(weight)
                elif route.startswith("/api/mlp1"): result=inference.path_prediction(manager.state.get("completed_checkpoint"),int(data.get("index",0)))
                else: result=inference.replay(weight,int(data.get("index",0)))
                self._json(result);return
            if route == "/api/mlp2/prepare": mlp2_manager.prepare(int(data.get("seed",41))); self._json({"ok":True,"state":mlp2_manager.snapshot()}); return
            elif route == "/api/mlp2/start": mlp2_manager.start(data); self._json({"ok":True,"state":mlp2_manager.snapshot()}); return
            elif route == "/api/mlp2/pause": mlp2_manager.pause(); self._json({"ok":True,"state":mlp2_manager.snapshot()}); return
            elif route == "/api/mlp2/resume": mlp2_manager.resume(); self._json({"ok":True,"state":mlp2_manager.snapshot()}); return
            elif route == "/api/mlp2/stop": mlp2_manager.stop(); self._json({"ok":True,"state":mlp2_manager.snapshot()}); return
            elif route == "/api/mlp2/validate": mlp2_manager.evaluate("validation"); self._json({"ok":True,"state":mlp2_manager.snapshot()}); return
            elif route == "/api/mlp2/test": mlp2_manager.evaluate("test"); self._json({"ok":True,"state":mlp2_manager.snapshot()}); return
            elif route.endswith("/prepare"): manager.prepare(data)
            elif route.endswith("/start"): manager.start_training(data, resume=bool(data.get("resume", False)))
            elif route.endswith("/resume-checkpoint"): manager.start_training(data, resume=True)
            elif route.endswith("/resume"): manager.resume()
            elif route.endswith("/pause"): manager.pause()
            elif route.endswith("/stop"): manager.stop()
            elif route.endswith("/validate"): manager.evaluate("validation")
            elif route.endswith("/test"): manager.evaluate("test")
            else: self._json({"error":"Not found"},404); return
            self._json({"ok":True,"state":manager.snapshot()})
        except Exception as exc: self._json({"error":str(exc)},400)

if __name__ == "__main__":
    print("MLP-1 workspace API listening at http://127.0.0.1:8797")
    ThreadingHTTPServer(("127.0.0.1",8797),Handler).serve_forever()
