"""Memory of the server with experiments open in several views (views.py), on SCRATCH COPIES:

    python tests/browser/views_memory.py VIDEOS WORKDIR EXPERIMENT[:FRAME] ...

Starts a private server without experiment, then per experiment a view of its own loads it (RSS after), reads 60 frames
+ tracking + the frame range around FRAME (RSS after); then a second view loads the first experiment again (shared: no
growth). Prints RSS (MB) of the server process at each step."""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

VIDEOS, WORK = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
EXPS = [(a.split(":")[0], int(a.split(":")[1]) if ":" in a else None) for a in sys.argv[3:]]
if os.path.realpath(VIDEOS).startswith("/flyhostel_data"):
    sys.exit("refused: VIDEOS is under /flyhostel_data (use a scratch copy)")
os.makedirs(WORK, exist_ok=True)
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def rss(pid):
    with open(f"/proc/{pid}/status") as f:
        return next(int(l.split()[1]) // 1024 for l in f if l.startswith("VmRSS"))


def call(base, path, view, body=None):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"X-Validator-View": view, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read()
    try:
        return json.loads(data)
    except ValueError:
        return data


def main():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = {k: v for k, v in os.environ.items() if k not in ("VALIDATOR_USERNAME", "VALIDATOR_PASSWORD", "VALIDATOR_EXPERIMENT")}
    env.update(FLYHOSTEL_VIDEOS=VIDEOS, BACKEND_PORT=str(port), PYTHONPATH=REPO)
    code = f"from idtrackerai_validator_server.app import app; app.run(host='127.0.0.1', port={port}, threaded=True)"
    proc = subprocess.Popen([sys.executable, "-c", code], cwd=WORK, env=env, stdout=open(os.path.join(WORK, "server.log"), "wb"),
                            stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(base + "/api/health", timeout=5)
                break
            except OSError:
                time.sleep(0.5)
        print(f"started, no experiment: {rss(proc.pid)} MB", flush=True)
        for i, (exp, frame) in enumerate(EXPS):
            view = f"memview{i}"
            t0 = time.time()
            loaded = call(base, "/api/load", view, {"experiment": exp})
            print(f"view {view} loaded {exp} in {time.time() - t0:.1f} s: {rss(proc.pid)} MB", flush=True)
            frame = frame if frame is not None else loaded["first_frame"]
            call(base, "/api/frame_range", view)
            t0 = time.time()
            for fn in range(frame, frame + 60):
                call(base, f"/api/frame/{fn}", view)
                call(base, f"/api/tracking/{fn}?pose=0", view)
            print(f"  + 60 frames and their tracking ({time.time() - t0:.1f} s): {rss(proc.pid)} MB", flush=True)
        exp, frame = EXPS[0]
        call(base, "/api/load", "memshared", {"experiment": exp})
        for fn in range(frame or 0, (frame or 0) + 10):
            call(base, f"/api/tracking/{fn}?pose=0", "memshared")
        print(f"another view loads {exp} (shared): {rss(proc.pid)} MB", flush=True)
        print(json.dumps(call(base, "/api/views", "memshared")["open"]), flush=True)
    finally:
        proc.terminate()
        proc.wait(20)


if __name__ == "__main__":
    main()
