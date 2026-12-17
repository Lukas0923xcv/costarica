"""Command line. Every step can also be started from the web UI.

  python -m app serve                 web UI on http://localhost:8000
  python -m app quicktest             everything small, a few minutes
  python -m app overnight             scenes, big dataset, training, full evaluation
  python -m app scenes --n 2000       SDXL car scenes
  python -m app data --train 300000   training and validation data
  python -m app train --epochs 20
  python -m app eval --mode quick
  python -m app recover photo.jpg
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from .common import DATA, RUNS, SCENES, load_rgb, run_platesim, save_json


def progress_writer(path):
    if not path:
        return None
    path = Path(path)

    def write(d):
        d = dict(d)
        d["updated"] = time.time()
        save_json(path, d)
    return write


def cmd_data(train, val, scenes, seed, progress=None, tag="main"):
    use_scenes = scenes and SCENES.exists() and any(SCENES.glob("*.jpg"))
    extra = ["--scenes", SCENES] if use_scenes else []
    for name, count, s in (("train", train, seed), ("val", val, seed + 1)):
        d = DATA / tag / name
        if d.exists():
            shutil.rmtree(d)
        if progress:
            progress({"phase": f"generating {name} data", "total": count, "scenes": bool(use_scenes)})
        run_platesim("dataset", "--out", d, "--count", count, "--level", "mixed",
                     "--sigma-min", 8, "--sigma-max", 28, "--seed", s, *extra)


def cmd_train(epochs, batch, width, workers, tag="main", progress=None):
    from . import nn
    nn.train(DATA / tag / "train", DATA / tag / "val", epochs=epochs, batch=batch, width=width,
             workers=workers, progress=progress)


def cmd_eval(mode, progress=None, methods=("nn", "template")):
    from . import evaluate
    res = evaluate.run(mode, methods, progress)
    evaluate.print_results(res)


def cmd_recover(path, methods):
    img = load_rgb(path)
    out = {}
    if "nn" in methods:
        from . import nn
        if (nn.MODEL_DIR / "model.pt").exists():
            out["nn"] = nn.predict(img)
        else:
            print("No trained network yet (python -m app train); skipping it.")
    if "template" in methods:
        from . import matcher
        out["template"] = matcher.recover(img)
    for m, r in out.items():
        print(f"\n{m}:")
        for p, pr in list(zip(r["plates"], r["probs"]))[:10]:
            print(f"  {p}  {pr:7.2%}")
    return out


def cmd_quicktest(progress=None):
    """Small versions of every step, so a full pass takes a few minutes."""
    t0 = time.time()
    p = progress or (lambda d: None)
    p({"phase": "quicktest: data"})
    cmd_data(12000, 1000, scenes=True, seed=101, tag="quick")
    p({"phase": "quicktest: training"})
    from . import nn
    nn.train(DATA / "quick" / "train", DATA / "quick" / "val", epochs=4, batch=256, width=32, workers=8,
             out=RUNS / "nn_quick", progress=progress)
    # The quick model doesn't replace a real one
    if not (nn.MODEL_DIR / "model.pt").exists():
        nn.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        for f in ("model.pt", "history.json"):
            shutil.copy(RUNS / "nn_quick" / f, nn.MODEL_DIR / f)
    p({"phase": "quicktest: evaluation"})
    cmd_eval("quick", progress)
    print(f"quicktest done in {time.time() - t0:.0f}s")


def cmd_overnight(n_scenes, train, epochs, progress=None):
    p = progress or (lambda d: None)
    if n_scenes > 0:
        from . import scenes
        p({"phase": "overnight: scenes"})
        scenes.generate_scenes(n_scenes, progress=progress)
    p({"phase": "overnight: data"})
    cmd_data(train, 5000, scenes=True, seed=1)
    p({"phase": "overnight: training"})
    cmd_train(epochs, 256, 48, 8, progress=progress)
    p({"phase": "overnight: evaluation"})
    cmd_eval("full", progress)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m app", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--progress-file", help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--host", default="127.0.0.1")
    sub.add_parser("quicktest")
    s = sub.add_parser("overnight")
    s.add_argument("--scenes", type=int, default=2000, help="SDXL scenes to add (0 to skip)")
    s.add_argument("--train", type=int, default=300000)
    s.add_argument("--epochs", type=int, default=20)
    s = sub.add_parser("scenes")
    s.add_argument("--n", type=int, default=200)
    s = sub.add_parser("harmonize", help="blend plate edges in a --sharp-only folder")
    s.add_argument("dir")
    s = sub.add_parser("data")
    s.add_argument("--train", type=int, default=300000)
    s.add_argument("--val", type=int, default=5000)
    s.add_argument("--no-scenes", action="store_true")
    s.add_argument("--seed", type=int, default=1)
    s = sub.add_parser("train")
    s.add_argument("--epochs", type=int, default=20)
    s.add_argument("--batch", type=int, default=256)
    s.add_argument("--width", type=int, default=48)
    s.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("eval")
    s.add_argument("--mode", choices=["quick", "full"], default="quick")
    s.add_argument("--methods", default="nn,template")
    s = sub.add_parser("recover")
    s.add_argument("image")
    s.add_argument("--methods", default="nn,template")
    sub.add_parser("check", help="show GPU, model and data status")
    a = ap.parse_args(argv)
    prog = progress_writer(a.progress_file)

    if a.cmd == "serve":
        import uvicorn
        print(f"Open http://{a.host}:{a.port} in your browser")
        uvicorn.run("app.server:app", host=a.host, port=a.port, log_level="warning")
    elif a.cmd == "quicktest":
        cmd_quicktest(prog)
    elif a.cmd == "overnight":
        cmd_overnight(a.scenes, a.train, a.epochs, prog)
    elif a.cmd == "scenes":
        from . import scenes
        scenes.generate_scenes(a.n, progress=prog)
    elif a.cmd == "harmonize":
        from . import scenes
        scenes.harmonize(a.dir, progress=prog)
        run_platesim("blur", "--dir", a.dir)
    elif a.cmd == "data":
        cmd_data(a.train, a.val, not a.no_scenes, a.seed, prog)
    elif a.cmd == "train":
        cmd_train(a.epochs, a.batch, a.width, a.workers, progress=prog)
    elif a.cmd == "eval":
        cmd_eval(a.mode, prog, tuple(a.methods.split(",")))
    elif a.cmd == "recover":
        cmd_recover(a.image, a.methods.split(","))
    elif a.cmd == "check":
        from .server import status
        print(json.dumps(status(), indent=1))


if __name__ == "__main__":
    sys.exit(main())
