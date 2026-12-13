"""Loopback-only dashboard and on-demand SemanticTwin service launcher."""
import atexit
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from mimetypes import guess_type
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
PORT = 8881
SERVICES = {"capture": (8796, "acquisition_server.py"), "training": (8797, "mlp1_server.py")}
locks = {name: threading.Lock() for name in SERVICES}
children = {}
ASSET_EXTENSIONS = {".html", ".css", ".js", ".svg", ".ico"}
RESEARCH_FIGURES = {
    "fig1_prediction_performance.png",
    "fig2_node_selection.png",
    "fig3_feedback_overhead.png",
    "probe_outage_tradeoff.png",
}

def listening(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=.4):
            return True
    except OSError:
        return False

def ensure(name):
    port, script = SERVICES[name]
    with locks[name]:
        if listening(port):
            return
        child = children.get(name)
        if child is None or child.poll() is not None:
            env = os.environ.copy()
            if name == "capture":
                lib = Path("/usr/lib/wsl/lib")
                if (lib / "libnvoptix.so.1").exists():
                    env.setdefault("DRJIT_LIBOPTIX_PATH", str(lib / "libnvoptix.so.1"))
                    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(lib), env.get("LD_LIBRARY_PATH")]))
                # This WSL setup also has the extracted NVIDIA Linux runtime.
                # Keep WSL's CUDA driver first when resolving its dependencies.
                extracted = Path.home() / "optix_driver_extract" / "driver"
                runtimes = sorted(extracted.glob("libnvoptix.so.[0-9]*"))
                if runtimes:
                    env["DRJIT_LIBOPTIX_PATH"] = str(runtimes[-1])
                    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [
                        str(lib), str(extracted), env.get("LD_LIBRARY_PATH")]))
                probe = ("import sionna.rt, mitsuba as mi; "
                         "mi.load_dict({'type':'scene','shape':{'type':'cube'}})")
                try:
                    check = subprocess.run([sys.executable, "-c", probe], env=env,
                                           capture_output=True, timeout=25)
                    gpu_ready = check.returncode == 0
                except subprocess.TimeoutExpired:
                    gpu_ready = False
                if not gpu_ready:
                    env["SEMANTICTWIN_RT_VARIANT"] = "llvm_ad_mono_polarized"
            logs = ROOT / "data" / "service_logs"
            logs.mkdir(parents=True, exist_ok=True)
            with (logs / f"{name}.log").open("ab") as log:
                child = subprocess.Popen([sys.executable, "-u", script], cwd=ROOT, env=env,
                                         stdout=log, stderr=subprocess.STDOUT)
            children[name] = child
        for _ in range(180):
            if child.poll() is not None:
                raise RuntimeError(f"{name.title()} exited. See data/service_logs/{name}.log.")
            if listening(port):
                return
            time.sleep(.25)
        raise RuntimeError(f"{name.title()} is taking longer to start. Retry or inspect its service log.")

class Dashboard(BaseHTTPRequestHandler):
    def reply(self, status, data, mime="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/workspace/health":
            return self.reply(200, b"SemanticTwin 3D workspace")
        name = path[1:] or "twin.html"
        asset = ROOT / name
        if name.startswith("research-assets/"):
            allowed = name.removeprefix("research-assets/") in RESEARCH_FIGURES
        else:
            allowed = "/" not in name and "\\" not in name and asset.suffix in ASSET_EXTENSIONS
        if not allowed or not asset.is_file():
            return self.send_error(404)
        self.reply(200, asset.read_bytes(), guess_type(asset.name)[0] or "application/octet-stream")

    def do_POST(self):
        origin = f"http://127.0.0.1:{PORT}"
        if self.headers.get("Origin") != origin or self.headers.get("Host") != origin[7:]:
            return self.send_error(403)
        name = self.path.removeprefix("/workspace/start/")
        if name not in SERVICES or self.path != "/workspace/start/" + name:
            return self.send_error(404)
        try:
            ensure(name)
            self.reply(200, b"Ready")
        except (OSError, RuntimeError) as err:
            self.reply(503, str(err).encode())

if __name__ == "__main__":
    atexit.register(lambda: [p.terminate() for p in children.values() if p.poll() is None])
    ThreadingHTTPServer(("127.0.0.1", PORT), Dashboard).serve_forever()
