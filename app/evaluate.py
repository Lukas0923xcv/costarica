"""Test both methods on the same plates with known numbers.

Test sets are generated with fixed seeds, so every run (and both methods)
sees identical images. Quick mode uses few plates and finishes in minutes;
full mode is meant to run overnight.
"""
import json
import time
from pathlib import Path

import numpy as np

from . import matcher, nn
from .common import DATA, RUNS, SCENES, load_rgb, read_labels, run_platesim, save_json

TEST = DATA / "test"
EVAL = RUNS / "eval"
LEVELS = ["flat", "easy", "medium", "hard"]
SWEEP_SIGMAS = [6, 8, 12, 16, 20, 24, 28, 32]

SIZES = {
    # plates per level set, per sweep set, per set for the (slower) template
    # matcher, for its calibration, and which sweep sets the matcher runs on
    "quick": dict(level=200, sweep=100, template=5, calib=10, template_sweep=("sweep_s16", "sweep_s28")),
    "full": dict(level=1000, sweep=400, template=100, calib=120,
                 template_sweep=tuple(f"sweep_s{s}" for s in SWEEP_SIGMAS)),
}


def make_sets(mode="quick", scenes=None):
    """Generate the test sets that don't exist yet. Returns their names."""
    n = SIZES[mode]
    names = []
    specs = [(f"{lv}", ["--level", lv, "--count", n["level"], "--seed", 9000 + i]) for i, lv in enumerate(LEVELS)]
    specs += [(f"sweep_s{s}", ["--level", "flat", "--count", n["sweep"], "--sigma-min", s, "--sigma-max", s, "--seed", 9100 + s])
              for s in SWEEP_SIGMAS]
    specs += [("calib", ["--level", "mixed", "--count", n["calib"], "--seed", 9900])]
    scene_dir = Path(scenes) if scenes else SCENES
    if scene_dir.exists() and any(scene_dir.glob("*.jpg")):
        specs += [("scenes_medium", ["--level", "medium", "--count", n["level"], "--seed", 9500, "--scenes", scene_dir])]
    for name, args in specs:
        d = TEST / mode / name
        names.append(name)
        if (d / "labels.csv").exists() and len(read_labels(d)) >= int(args[args.index("--count") + 1]):
            continue
        run_platesim("dataset", "--out", d, *args)
    return names


def summarize(rows):
    """rows: dicts with plate, plates (ranked), probs."""
    n = len(rows)
    if n == 0:
        return {}
    exact = np.array([r["plates"][0] == r["plate"] for r in rows])
    top5 = np.array([r["plate"] in r["plates"][:5] for r in rows])
    chars = np.mean([sum(a == b for a, b in zip(r["plates"][0].replace("-", ""), r["plate"].replace("-", ""))) / 6
                     for r in rows])
    conf = np.array([r["probs"][0] for r in rows])
    bins = []
    for lo, hi in [(0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.01)]:
        sel = (conf >= lo) & (conf < hi)
        if sel.any():
            bins.append({"range": [lo, min(hi, 1.0)], "n": int(sel.sum()), "correct": float(exact[sel].mean())})
    return {"n": n, "exact": float(exact.mean()), "top5": float(top5.mean()), "chars": float(chars),
            "mean_conf": float(conf.mean()), "bins": bins,
            "misses": [[r["plate"], r["plates"][0]] for r in rows if r["plates"][0] != r["plate"]][:10]}


def run_template(folder, limit, quick, progress=None, label=""):
    rows = read_labels(folder)[:limit]
    out, t0 = [], time.time()
    for i, r in enumerate(rows):
        res = matcher.recover(load_rgb(Path(folder) / "blurred" / r["file"]), quick=quick, seed=i)
        corner_err = float(np.abs(np.array(res["corners"]) - r["corners"]).mean())
        out.append({"plate": r["plate"], "plates": res["plates"][:10], "probs": res["probs"][:10],
                    "sse": res["sse"][:400], "cands": res["plates"][:400], "n_values": res["n_values"],
                    "sigma": r["sigma"], "fit_sigma": res["sigma"], "corner_err": corner_err})
        if progress:
            el = time.time() - t0
            progress({"phase": f"template {label}", "done": i + 1, "total": len(rows), "eta_s": round(el / (i + 1) * (len(rows) - i - 1))})
    return out


def calibrate_template(rows):
    """Temperature whose top-1 probability best predicts a correct answer (Brier)."""
    best = (1e9, matcher.DEFAULT_TEMPERATURE)
    for t in np.exp(np.linspace(np.log(10), np.log(1e5), 80)):
        b = 0.0
        for r in rows:
            e = np.array(r["sse"])
            var = e[0] / r["n_values"]
            lp = -(e - e[0]) / (2 * t * var)
            p = np.exp(lp - lp.max())
            p /= p.sum()
            b += (p[0] - (r["cands"][0] == r["plate"])) ** 2
        if b / len(rows) < best[0]:
            best = (b / len(rows), float(t))
    return best[1]


def rescore(rows, t):
    for r in rows:
        e = np.array(r["sse"])
        var = e[0] / r["n_values"]
        lp = -(e - e[0]) / (2 * t * var)
        p = np.exp(lp - lp.max())
        p /= p.sum()
        r["probs"] = p[:10].tolist()
        r["plates"] = r["cands"][:10]
    return rows


def run(mode="quick", methods=("nn", "template"), progress=None, scenes=None):
    quick = mode == "quick"
    n = SIZES[mode]
    if progress:
        progress({"phase": "making test sets"})
    names = make_sets(mode, scenes)
    results = {"mode": mode, "time": time.strftime("%Y-%m-%d %H:%M"), "sets": {}}
    have_nn = "nn" in methods and (nn.MODEL_DIR / "model.pt").exists()

    t_template = None
    if "template" in methods:
        calib = run_template(TEST / mode / "calib", n["calib"], quick, progress, "calibration")
        t_template = calibrate_template(calib)
        save_json(RUNS / "calibration.json", {"template": t_template})

    for name in names:
        if name == "calib":
            continue
        folder = TEST / mode / name
        entry = {}
        if have_nn:
            if progress:
                progress({"phase": f"network {name}"})
            entry["nn"] = summarize(nn.predict_folder(folder))
        run_tpl = t_template is not None and (not name.startswith("sweep") or name in n["template_sweep"])
        if run_tpl:
            rows = rescore(run_template(folder, n["template"], quick, progress, name), t_template)
            s = summarize(rows)
            s["corner_err_median"] = float(np.median([r["corner_err"] for r in rows]))
            entry["template"] = s
        results["sets"][name] = entry
        save_json(EVAL / f"{mode}.json", results)
    results["template_temperature"] = t_template
    save_json(EVAL / f"{mode}.json", results)
    return results


def print_results(res):
    print(f"\nEvaluation ({res['mode']}, {res['time']})")
    print(f"{'set':16} {'method':9} {'plates':>6} {'exact':>6} {'top 5':>6} {'chars':>6} {'conf':>6}")
    for name, entry in res["sets"].items():
        for m, s in entry.items():
            print(f"{name:16} {m:9} {s['n']:>6} {s['exact']:6.0%} {s['top5']:6.0%} {s['chars']:6.0%} {s['mean_conf']:6.0%}")


if __name__ == "__main__":
    import sys
    r = run(sys.argv[1] if len(sys.argv) > 1 else "quick")
    print_results(r)
    print(json.dumps(r["sets"].get("flat", {}), indent=1)[:500])
