"""Local web app: status, long-running jobs, trying single plates, results."""
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .common import DATA, PLATESIM, ROOT, RUNS, SCENES, TEMPLATES, load_rgb, read_labels

app = FastAPI(title="Plate blur lab")
JOBS = RUNS / "jobs"
UPLOADS = RUNS / "uploads"
STATIC = Path(__file__).parent / "static"
_job = {"proc": None, "id": None, "cmd": None, "started": None}
_lock = threading.Lock()


def _count(folder):
    f = Path(folder) / "labels.csv"
    if not f.exists():
        return 0
    with open(f) as fh:
        return max(0, sum(1 for _ in fh) - 1)


def status():
    import torch
    gpu = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        gpu = {"name": p.name, "memory_gb": round(p.total_memory / 2**30, 1)}
    hist = RUNS / "nn" / "history.json"
    return {
        "gpu": gpu, "torch": torch.__version__,
        "platesim": PLATESIM.exists(), "templates": (TEMPLATES / "meta.json").exists(),
        "scenes": len(list(SCENES.glob("*.jpg"))) if SCENES.exists() else 0,
        "data": {"train": _count(DATA / "main" / "train"), "val": _count(DATA / "main" / "val")},
        "model": (RUNS / "nn" / "model.pt").exists(),
        "history": json.loads(hist.read_text()) if hist.exists() else [],
        "evals": sorted(p.stem for p in (RUNS / "eval").glob("*.json")) if (RUNS / "eval").exists() else [],
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text()


@app.get("/api/status")
def api_status():
    return status()


class JobReq(BaseModel):
    cmd: str
    args: dict = {}


ALLOWED = {
    "quicktest": [], "overnight": ["scenes", "train", "epochs"], "scenes": ["n"],
    "data": ["train", "val"], "train": ["epochs", "batch", "width"], "eval": ["mode"],
}


@app.post("/api/jobs")
def start_job(req: JobReq):
    if req.cmd not in ALLOWED:
        raise HTTPException(400, "unknown command")
    with _lock:
        if _job["proc"] is not None and _job["proc"].poll() is None:
            raise HTTPException(409, f"job '{_job['cmd']}' is still running")
        JOBS.mkdir(parents=True, exist_ok=True)
        jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        args = [sys.executable, "-u", "-m", "app", "--progress-file", str(JOBS / f"{jid}.json"), req.cmd]
        for k, v in req.args.items():
            if k not in ALLOWED[req.cmd]:
                raise HTTPException(400, f"unknown argument {k}")
            args += [f"--{k}", str(int(v)) if k != "mode" else str(v)]
        log = open(JOBS / f"{jid}.log", "w")
        proc = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        _job.update(proc=proc, id=jid, cmd=req.cmd, started=time.time())
    return {"id": jid}


def _tail(path, n=40):
    if not path.exists():
        return ""
    data = path.read_bytes()[-20000:].decode(errors="replace")
    # Progress lines rewrite themselves with \r; keep the last state of each line
    lines = [ln.split("\r")[-1] for ln in data.split("\n")]
    return "\n".join(lines[-n:])


@app.get("/api/jobs/current")
def current_job():
    if _job["id"] is None:
        return {"running": False}
    proc = _job["proc"]
    prog_file = JOBS / f"{_job['id']}.json"
    prog = json.loads(prog_file.read_text()) if prog_file.exists() else {}
    return {"id": _job["id"], "cmd": _job["cmd"], "running": proc.poll() is None, "exit": proc.poll(),
            "elapsed_s": round(time.time() - _job["started"]), "progress": prog,
            "log": _tail(JOBS / f"{_job['id']}.log")}


@app.post("/api/jobs/stop")
def stop_job():
    proc = _job["proc"]
    if proc is None or proc.poll() is not None:
        return {"stopped": False}
    os.killpg(proc.pid, signal.SIGTERM)
    return {"stopped": True}


@app.get("/api/eval/{mode}")
def get_eval(mode: str):
    f = RUNS / "eval" / f"{mode}.json"
    if not f.exists():
        raise HTTPException(404, "no results yet")
    return json.loads(f.read_text())


def _safe(path):
    p = Path(path).resolve()
    if not (p.is_relative_to(DATA.resolve()) or p.is_relative_to(RUNS.resolve())):
        raise HTTPException(403, "outside the data folders")
    if not p.exists():
        raise HTTPException(404, "not found")
    return p


@app.get("/api/image")
def image(path: str):
    return FileResponse(_safe(path))


@app.get("/api/sets")
def sets():
    out = []
    for mode in ("quick", "full"):
        d = DATA / "test" / mode
        if d.exists():
            out += [f"{mode}/{p.name}" for p in sorted(d.iterdir()) if (p / "labels.csv").exists()]
    return out


@app.get("/api/sample")
def sample(set: str):
    d = DATA / "test" / set
    rows = read_labels(_safe(d))
    r = random.choice(rows)
    return {"path": str(d / "blurred" / r["file"]), "plate": r["plate"], "level": r["level"],
            "sigma": r["sigma"], "corners": r["corners"].tolist()}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    UPLOADS.mkdir(parents=True, exist_ok=True)
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "not an image")
    p = UPLOADS / f"{uuid.uuid4().hex[:10]}.png"
    cv2.imwrite(str(p), img)
    return {"path": str(p)}


class RecoverReq(BaseModel):
    path: str
    methods: list = ["nn", "template"]
    quick: bool = True


@app.post("/api/recover")
def recover(req: RecoverReq):
    img = load_rgb(_safe(req.path))
    out = {}
    if "nn" in req.methods:
        from . import nn
        if (nn.MODEL_DIR / "model.pt").exists():
            t = time.time()
            r = nn.predict(img)
            r["seconds"] = round(time.time() - t, 2)
            out["nn"] = {k: r[k] for k in ("plates", "probs", "seconds", "char_probs")}
        else:
            out["nn"] = {"error": "no trained network yet"}
    if "template" in req.methods:
        from . import matcher
        t = time.time()
        r = matcher.recover(img, quick=req.quick)
        out["template"] = {"plates": r["plates"][:10], "probs": r["probs"][:10], "corners": r["corners"],
                           "sigma": r["sigma"], "seconds": round(time.time() - t, 1)}
    return out


@app.get("/api/plate.png")
def plate_png(number: str = "BMT-584"):
    import re
    if not re.fullmatch(r"[A-Z]{3}-\d{3}", number):
        raise HTTPException(400, "format ABC-123")
    out = RUNS / "plate_preview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(PLATESIM), "plate", "--number", number, "--out", str(out)], check=True)
    return FileResponse(out, headers={"Cache-Control": "no-store"})

