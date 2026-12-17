#!/usr/bin/env python3
"""Test recover_plate.py on blurred plates with known numbers.

Step 1 (run): generate test plates per scenario, run the recovery, store
the scored candidates in results/<scenario>.jsonl.
Step 2 (report): calibrate the probability temperature on the 'calib'
scenario and print accuracy and calibration for every other scenario.

  python3 eval_recover.py run --n 40
  python3 eval_recover.py run --n 20 photo_calib photo_easy_old photo_easy_new
  python3 eval_recover.py report
"""
import argparse
import json
import multiprocessing as mp
import os
import string

import cv2
import numpy as np

import gen_plates as gp
import recover_plate as rp

DEFAULT_FONTS = list(gp.FONT_CANDIDATES)

# Flat scenarios: (seed, sigma range, max offset in px at blur resolution, test font or None, fit layout?)
SCENARIOS = {
    "calib":        (100, (12, 20), 6, None, True),
    "known_layout": (200, (16, 16), 0, None, False),
    "unknown_layout": (300, (12, 20), 6, None, True),
    "other_font":   (400, (14, 18), 4, "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", True),
    "heavy_blur":   (500, (24, 24), 0, None, False),
}

# Photo scenarios (sim_photos.py): (seed, level, method). The same seed gives
# the same photos, so 'old' and 'new' are compared on identical images.
PHOTO_SCENARIOS = {
    "photo_calib":      (600, "mixed", "new"),
    "photo_easy_old":   (700, "easy", "old"),
    "photo_easy_new":   (700, "easy", "new"),
    "photo_medium_old": (800, "medium", "old"),
    "photo_medium_new": (800, "medium", "new"),
    "photo_hard_old":   (900, "hard", "old"),
    "photo_hard_new":   (900, "hard", "new"),
}


def set_font(path):
    gp.FONT_CANDIDATES[:] = [path] if path else DEFAULT_FONTS
    gp.load_font.cache_clear()
    gp.plate_background.cache_clear()


def make_case(scenario, i):
    seed, (s_lo, s_hi), max_off, font, _ = SCENARIOS[scenario]
    r = np.random.default_rng(seed * 1000 + i)
    plate = "".join(r.choice(list(string.ascii_uppercase), 3)) + "-" + "".join(r.choice(list(string.digits), 3))
    sigma = int(r.integers(s_lo, s_hi + 1))
    dx, dy = (int(v) for v in r.integers(-max_off, max_off + 1, 2)) if max_off else (0, 0)
    set_font(font)
    sharp = gp.render_plate(plate)
    set_font(None)
    if dx or dy:
        # Offset the plate inside the crop; factor 2 because sharp is at 2x the blur resolution
        m = np.float32([[1, 0, 2 * dx], [0, 1, 2 * dy]])
        sharp = cv2.warpAffine(sharp, m, (sharp.shape[1], sharp.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    old = gp.BLUR_SIGMA
    gp.BLUR_SIGMA = sigma
    img = gp.blur_plate(sharp, r)
    gp.BLUR_SIGMA = old
    return plate, sigma, dx, dy, img


def make_photo_case(scenario, i):
    import sim_photos as sp
    seed, level, _ = PHOTO_SCENARIOS[scenario]
    r = np.random.default_rng(seed * 1000 + i)
    plate = "".join(r.choice(list(string.ascii_uppercase), 3)) + "-" + "".join(r.choice(list(string.digits), 3))
    if level == "mixed":
        level = ("easy", "medium")[i % 2]
    photo, corners = sp.simulate(gp.render_plate(plate), r, level)
    sigma = int(r.integers(12, 21))
    old = gp.BLUR_SIGMA
    gp.BLUR_SIGMA = sigma
    img = gp.blur_plate(cv2.resize(photo, (gp.W, gp.H), interpolation=cv2.INTER_AREA), r)
    gp.BLUR_SIGMA = old
    true_c = corners * np.float32([rp.OUT_W / photo.shape[1], rp.OUT_H / photo.shape[0]])
    return plate, sigma, level, true_c, img


def run_photo_case(scenario, i):
    plate, sigma, level, true_c, img = make_photo_case(scenario, i)
    method = PHOTO_SCENARIOS[scenario][2]
    if method == "new":
        res = rp.recover_photo(img, seed=i)
        corner_err = float(np.abs(res["corners"] - true_c).mean())
    else:
        res = rp.recover(img, seed=i)
        corner_err = None
    true_sse = res["target"].sse(res["model"].compose(plate))
    return {
        "plate": plate, "sigma": sigma, "level": level, "method": method,
        "fit_sigma": int(res["sigma"]), "corner_err": corner_err,
        "cands": res["plates"][:400], "sse": [float(x) for x in res["sse"][:400]],
        "true_sse": float(true_sse), "n_values": int(res["target"].n * 3),
        "evaluated": res["evaluated"],
    }


def run_case(args):
    scenario, i = args
    if scenario in PHOTO_SCENARIOS:
        return run_photo_case(scenario, i)
    plate, sigma, dx, dy, img = make_case(scenario, i)
    fit = SCENARIOS[scenario][4]
    res = rp.recover(img, fit=fit, seed=i, sigma=None if fit else sigma)
    true_sse = res["target"].sse(res["model"].compose(plate))
    keep = 400
    return {
        "plate": plate, "sigma": sigma, "dx": dx, "dy": dy,
        "fit_sigma": int(res["sigma"]), "fit_dx": int(res["dx"]), "fit_dy": int(res["dy"]),
        "cands": res["plates"][:keep], "sse": [float(e) for e in res["sse"][:keep]],
        "true_sse": float(true_sse), "n_values": int(res["target"].n * 3),
        "evaluated": res["evaluated"],
    }


def cmd_run(a):
    os.makedirs("results", exist_ok=True)
    names = a.scenarios or list(SCENARIOS)
    with mp.Pool(a.workers) as pool:
        for name in names:
            font = SCENARIOS[name][3] if name in SCENARIOS else None
            if font and not os.path.exists(font):
                print(f"{name}: skipped, font {font} not found (edit SCENARIOS to point at another font)")
                continue
            out = f"results/{name}.jsonl"
            with open(out, "w") as f:
                for k, row in enumerate(pool.imap(run_case, [(name, i) for i in range(a.n)]), 1):
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(f"\r{name}: {k}/{a.n}", end="", flush=True)
            print()


def load(name):
    with open(f"results/{name}.jsonl") as f:
        return [json.loads(line) for line in f]


def post(row, temperature, include_true=False):
    """Posterior over the candidates the search evaluated. include_true adds the
    true plate (scored separately) so its rank can be reported; confidence and
    calibration must not use it, since a real run never sees the answer."""
    cands = list(row["cands"])
    sse = list(row["sse"])
    if include_true and row["plate"] not in cands:
        cands.append(row["plate"])
        sse.append(row["true_sse"])
    sse = np.array(sse)
    var = sse.min() / row["n_values"]
    logp = -(sse - sse.min()) / (2 * temperature * var)
    p = np.exp(logp - logp.max())
    p /= p.sum()
    order = np.argsort(-p)
    return [cands[j] for j in order], p[order]


def calibrate(rows):
    """Pick the temperature whose top-1 confidence best predicts whether the
    top answer is right (Brier score). Log-likelihood calibration gets pulled
    to extreme values by a few gross misses."""
    temps = np.exp(np.linspace(np.log(0.1), np.log(1e5), 121))
    best = None
    for t in temps:
        brier = 0.0
        for row in rows:
            cands, p = post(row, t)
            brier += (p[0] - (cands[0] == row["plate"])) ** 2
        brier /= len(rows)
        if best is None or brier < best[0]:
            best = (brier, t)
    return best[1], best[0]


def summarize(name, rows, t):
    n = len(rows)
    top1 = top5 = found = search_fail = 0
    char_ok = 0
    conf, hit = [], []
    ranks = []
    for row in rows:
        cands_t, _ = post(row, t, include_true=True)
        rank = cands_t.index(row["plate"]) + 1
        cands, p = post(row, t)
        ranks.append(rank)
        best = row["cands"][0]
        top1 += best == row["plate"]
        top5 += rank <= 5
        found += row["plate"] in row["cands"]
        search_fail += row["true_sse"] < row["sse"][0] - 1e-6
        char_ok += sum(a == b for a, b in zip(best.replace("-", ""), row["plate"].replace("-", "")))
        conf.append(p[0])
        hit.append(cands[0] == row["plate"])
    conf, hit = np.array(conf), np.array(hit)
    print(f"\n{name} ({n} plates)")
    print(f"  exact plate correct (top 1): {top1}/{n} = {top1 / n:.0%}")
    print(f"  true plate in top 5:         {top5}/{n} = {top5 / n:.0%}")
    print(f"  characters correct:          {char_ok}/{6 * n} = {char_ok / (6 * n):.0%}")
    print(f"  median rank of true plate:   {int(np.median(ranks))}")
    print(f"  search failures (true plate fits better than the answer): {search_fail}")
    print(f"  mean confidence of top answer: {conf.mean():.0%}  vs accuracy {hit.mean():.0%}")
    for lo, hi in [(0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.01)]:
        sel = (conf >= lo) & (conf < hi)
        if sel.any():
            print(f"    confidence {lo:.0%}-{min(hi, 1):.0%}: {sel.sum():3d} plates, {hit[sel].mean():.0%} correct")
    if rows[0].get("corner_err") is not None:
        ce = np.array([r["corner_err"] for r in rows])
        print(f"  plate corner error: median {np.median(ce):.1f} px, mean {ce.mean():.1f} px (frame 366x183)")
    if "fit_dx" in rows[0] and any(r["fit_sigma"] != r["sigma"] or r["fit_dx"] != r["dx"] or r["fit_dy"] != r["dy"] for r in rows):
        ds = np.array([r["fit_sigma"] - r["sigma"] for r in rows])
        ddx = np.array([r["fit_dx"] - r["dx"] for r in rows])
        ddy = np.array([r["fit_dy"] - r["dy"] for r in rows])
        print(f"  layout fit error: sigma {np.abs(ds).mean():.1f}, dx {np.abs(ddx).mean():.1f}, "
              f"dy {np.abs(ddy).mean():.1f} px (mean absolute)")
    misses = [(r["plate"], r["cands"][0]) for r in rows if r["cands"][0] != r["plate"]][:8]
    if misses:
        print("  examples of misses (true -> answer): " + ", ".join(f"{a}->{b}" for a, b in misses))


def cmd_report(a):
    if os.path.exists("results/calib.jsonl"):
        t, score = calibrate(load("calib"))
        print(f"Calibrated temperature on 'calib': {t:.1f} (Brier score {score:.3f})")
        for name in SCENARIOS:
            if name != "calib" and os.path.exists(f"results/{name}.jsonl"):
                summarize(name, load(name), t)
    else:
        t = rp.DEFAULT_TEMPERATURE
    if os.path.exists("results/photo_calib.jsonl"):
        tp, score = calibrate(load("photo_calib"))
        print(f"\nPhoto mode: calibrated temperature on 'photo_calib': {tp:.1f} (Brier score {score:.3f})")
    else:
        tp = rp.PHOTO_TEMPERATURE
    for name, (_, _, method) in PHOTO_SCENARIOS.items():
        if name != "photo_calib" and os.path.exists(f"results/{name}.jsonl"):
            # The old method's probabilities use the flat-mode temperature
            summarize(name, load(name), tp if method == "new" else t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, default=40)
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("scenarios", nargs="*")
    sub.add_parser("report")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
