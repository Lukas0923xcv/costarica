#!/usr/bin/env python3
"""Turn dummy plates from gen_plates.py into realistic-looking photos of a
plate on a car, then apply the GeoGuessr-style blur.

Each photo gets: a tilted, perspective-distorted plate on a car body and
bumper, screws in the top slots, dirt and stains, uneven lighting with an
optional shadow band, and a crop box that doesn't fit the plate exactly.

Output layout:
  <out>/photo/ABC-123.jpg      unblurred photo crop
  <out>/blurred/ABC-123.jpg    blurred photo crop
  <out>/labels.csv             plate, sigma, level, plate corners in the crop

Usage:
  python3 sim_photos.py --count 200 --level medium --out photos
Levels: easy, medium, hard.
"""
import argparse
import csv
import os
import random
import string

import cv2
import numpy as np

import gen_plates as gp

# Ranges per difficulty level
LEVELS = {
    # rotation deg, keystone, shear, dirt amount, light range, shadow probability, crop margin
    "easy": dict(rot=3, key=0.05, shear=0.02, dirt=0.25, light=(0.85, 1.05), shadow=0.0, margin=0.03),
    "medium": dict(rot=5, key=0.09, shear=0.03, dirt=0.4, light=(0.7, 1.1), shadow=0.0, margin=0.05),
    "hard": dict(rot=8, key=0.14, shear=0.04, dirt=0.6, light=(0.55, 1.15), shadow=0.5, margin=0.08),
}

CAR_COLOURS = [(225, 225, 225), (190, 190, 195), (120, 120, 125), (40, 40, 45),
               (40, 40, 170), (150, 60, 30), (200, 205, 210)]


def smooth_noise(h, w, scale, rng):
    """Low-frequency noise in [0, 1], made by blurring white noise."""
    n = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    n = cv2.GaussianBlur(n, (0, 0), scale / 2)
    n -= n.min()
    return n / max(n.max(), 1e-6)


def add_dirt(img, amount, rng):
    """Brownish stains plus fine speckles, stronger toward the plate edges."""
    h, w = img.shape[:2]
    stain = smooth_noise(h, w, 40, rng) * 0.6 + smooth_noise(h, w, 12, rng) * 0.4
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge = np.minimum.reduce([xx / w, 1 - xx / w, yy / h, 1 - yy / h])
    stain *= 1.2 - np.clip(edge * 4, 0, 0.6)
    alpha = np.clip((stain - (1 - amount)) * 2.5, 0, 0.55)[..., None]
    colour = np.array(rng.choice([(95, 115, 130), (120, 130, 140), (80, 90, 100)]), np.float32)
    out = img.astype(np.float32) * (1 - alpha) + colour * alpha
    speck = rng.random((h, w)) < 0.004 * amount
    out[speck] *= rng.uniform(0.5, 0.8)
    return np.clip(out, 0, 255).astype(np.uint8)


def simulate(sharp, rng, level="hard"):
    """sharp: plate from gen_plates.render_plate (H x W BGR).
    Returns (photo crop, plate corners in crop px as 4x2 array TL, TR, BR, BL)."""
    p = LEVELS[level]
    plate = add_dirt(sharp, p["dirt"] * rng.uniform(0.3, 1.0), rng)

    cw, ch = 1100, 650
    car = np.array(CAR_COLOURS[rng.integers(len(CAR_COLOURS))], np.float32)
    canvas = np.empty((ch, cw, 3), np.float32)
    canvas[:] = car * rng.uniform(0.85, 1.05)
    # Bumper and the gap under the plate
    by = int(ch * rng.uniform(0.72, 0.85))
    canvas[by:] = car * 0.55
    canvas[by:by + 25] = (30, 30, 32)
    canvas = add_dirt(canvas.astype(np.uint8), p["dirt"] * 0.7, rng).astype(np.float32)

    # Plate quad: scale, keystone (one edge shorter), rotation, offset
    w0 = rng.uniform(560, 680)
    h0 = w0 / 2
    k = rng.uniform(-p["key"], p["key"])
    top_w, bot_w = w0 * (1 - max(k, 0)), w0 * (1 + min(k, 0))
    quad = np.float32([[-top_w / 2, -h0 / 2], [top_w / 2, -h0 / 2],
                       [bot_w / 2, h0 / 2], [-bot_w / 2, h0 / 2]])
    quad[:, 0] += rng.uniform(-p["shear"], p["shear"]) * w0 * np.float32([1, 1, -1, -1])
    a = np.deg2rad(rng.uniform(-p["rot"], p["rot"]))
    rot = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    quad = quad @ rot.T + np.float32([cw / 2, ch * 0.42])

    src = np.float32([[0, 0], [gp.W, 0], [gp.W, gp.H], [0, gp.H]])
    hmat = cv2.getPerspectiveTransform(src, quad)
    warped = cv2.warpPerspective(plate, hmat, (cw, ch), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((gp.H, gp.W), 255, np.uint8), hmat, (cw, ch))
    m = (mask.astype(np.float32) / 255)[..., None]
    canvas = canvas * (1 - m) + warped.astype(np.float32) * m

    # Screws in the two top slots
    for sx in (104, gp.W - 173):
        c = cv2.perspectiveTransform(np.float32([[[sx, 40]]]), hmat)[0, 0]
        r = int(w0 * 0.022)
        cv2.circle(canvas, (int(c[0]), int(c[1])), r, (35, 38, 40), -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(c[0]) - r // 3, int(c[1]) - r // 3), max(1, r // 3), (90, 95, 100), -1, cv2.LINE_AA)

    # Lighting: smooth gain field, colour cast, optional soft shadow band
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    lo, hi = p["light"]
    gx, gy = rng.uniform(-1, 1, 2)
    field = 0.5 + 0.5 * (gx * (xx / cw - 0.5) + gy * (yy / ch - 0.5))
    gain = lo + (hi - lo) * np.clip(field + 0.3 * smooth_noise(ch, cw, 150, rng), 0, 1)
    if rng.random() < p["shadow"]:
        ang = rng.uniform(0, np.pi)
        d = (xx - cw / 2) * np.cos(ang) + (yy - ch / 2) * np.sin(ang)
        edge = rng.uniform(-150, 150)
        gain *= 1 - rng.uniform(0.25, 0.45) / (1 + np.exp(-(d - edge) / 25))
    cast = np.float32(rng.uniform(0.92, 1.08, 3))
    canvas = canvas * gain[..., None] * cast

    # Crop box around the plate, deliberately a bit off
    x0, y0 = quad.min(0)
    x1, y1 = quad.max(0)
    mw, mh = (x1 - x0) * p["margin"], (y1 - y0) * p["margin"]
    bx0 = int(x0 + rng.uniform(-mw, mw * 0.3))
    by0 = int(y0 + rng.uniform(-mh, mh * 0.3))
    bx1 = int(x1 + rng.uniform(-mw * 0.3, mw))
    by1 = int(y1 + rng.uniform(-mh * 0.3, mh))
    crop = np.clip(canvas[by0:by1, bx0:bx1], 0, 255).astype(np.uint8)
    corners = quad - np.float32([bx0, by0])
    return crop, corners


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--level", choices=LEVELS, default="hard")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="photos")
    a = ap.parse_args()

    for sub in ("photo", "blurred"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    r = random.Random(a.seed)
    rng = np.random.default_rng(a.seed)
    with open(os.path.join(a.out, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["plate", "sigma", "level", "corners_x", "corners_y", "photo_file", "blurred_file"])
        for i in range(a.count):
            plate = "".join(r.choice(string.ascii_uppercase) for _ in range(3)) + f"-{r.randint(0, 999):03d}"
            photo, corners = simulate(gp.render_plate(plate), rng, a.level)
            sigma = int(rng.integers(12, 21))
            old, gp.BLUR_SIGMA = gp.BLUR_SIGMA, sigma
            blurred = gp.blur_plate(cv2.resize(photo, (gp.W, gp.H), interpolation=cv2.INTER_AREA), rng)
            gp.BLUR_SIGMA = old
            cv2.imwrite(os.path.join(a.out, "photo", f"{plate}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(os.path.join(a.out, "blurred", f"{plate}.jpg"), blurred, [cv2.IMWRITE_JPEG_QUALITY, 92])
            w.writerow([plate, sigma, a.level, " ".join(f"{v:.1f}" for v in corners[:, 0]),
                        " ".join(f"{v:.1f}" for v in corners[:, 1]),
                        f"photo/{plate}.jpg", f"blurred/{plate}.jpg"])
            print(f"\r{i + 1}/{a.count}", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
