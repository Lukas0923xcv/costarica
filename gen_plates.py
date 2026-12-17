#!/usr/bin/env python3
"""Generate dummy Costa Rica license plates (format ABC-123) plus a
GeoGuessr-style blurred version of each.

Output layout:
  <out>/sharp/ABC-123.jpg
  <out>/blurred/ABC-123.jpg
  <out>/labels.csv          plate,sharp_file,blurred_file

Usage:
  python3 gen_plates.py --count 1000 --out plates
  python3 gen_plates.py --count 500 --seed 7 --no-sharp

Requires: pip install pillow opencv-python numpy
Works on Windows and Linux (uses Arial on Windows, DejaVu Sans on Linux).
"""
import argparse
import csv
import functools
import os
import random
import string
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 732, 366                     # 2:1, North American plate size
BLUE = (0.16, 0.25, 0.72)
BLUR_SIZE = (366, 183)              # size of the plate in the reference screenshot
BLUR_SIGMA = 16                     # matched by eye to the GeoGuessr blur


FONT_CANDIDATES = [
    "arial.ttf",                                            # Windows
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",      # Linux
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "DejaVuSans.ttf",
]
SS = 2                              # draw at 2x and downscale for smooth edges


@functools.lru_cache(maxsize=None)
def load_font(size):
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise SystemExit("No usable TrueType font found, add one to FONT_CANDIDATES")


def rgb(c):
    return tuple(int(v * 255) for v in c)


def draw_text(img, t, cx, top, h, wscale, shadow=True):
    """Draw t centred on cx with cap height h, squeezed horizontally by wscale."""
    font = load_font(200)
    # Measure against a fixed reference so every plate number gets the same size
    ref = font.getbbox("BMT - 584")
    bbox = font.getbbox(t)
    tw, th = bbox[2] - bbox[0], ref[3] - ref[1]
    layer = Image.new("L", (tw + 4, th + 4), 0)
    ImageDraw.Draw(layer).text((-bbox[0] + 2, -ref[1] + 2), t, font=font, fill=255)
    sy = h * SS / th
    sx = sy * wscale
    layer = layer.resize((max(1, int(layer.width * sx)), max(1, int(layer.height * sy))), Image.LANCZOS)
    x = int(cx * SS - layer.width / 2)
    y = int(top * SS)
    if shadow:
        img.paste(rgb((0.72, 0.72, 0.74)), (x + 3 * SS, y + 3 * SS), layer)
    img.paste(rgb(BLUE), (x, y), layer)


@functools.lru_cache(maxsize=1)
def plate_background():
    """Everything except the number, drawn once and reused for every plate."""
    img = Image.new("RGB", (W * SS, H * SS), (255, 255, 255))
    d = ImageDraw.Draw(img)
    S = lambda *v: [int(a * SS) for a in v]

    d.rounded_rectangle(S(4, 4, W - 4, H - 4), radius=26 * SS,
                        fill=rgb((0.965, 0.965, 0.955)), outline=rgb((0.75,) * 3), width=2 * SS)
    d.rounded_rectangle(S(12, 12, W - 12, H - 12), radius=20 * SS,
                        outline=rgb(BLUE), width=9 * SS)

    for x, y in [(72, 32), (W - 205, 32), (72, H - 48), (W - 136, H - 48)]:
        d.rounded_rectangle(S(x, y, x + 64, y + 16), radius=8 * SS,
                            fill=rgb((0.80,) * 3), outline=rgb((0.62,) * 3), width=SS)

    draw_text(img, "COSTA RICA", W / 2 - 30, 48, 36, 1.0, shadow=False)
    draw_text(img, "CENTROAMERICA", W / 2, 292, 34, 1.0, shadow=False)

    # Flag stripes are 1:1:2:1:1 (blue, white, red, white, blue)
    fx, fy, fw, fh = W - 128, 42, 72, 42
    y = fy
    for col, u in [((0.0, 0.17, 0.50), 1), ((1, 1, 1), 1), ((0.81, 0.07, 0.15), 2),
                   ((1, 1, 1), 1), ((0.0, 0.17, 0.50), 1)]:
        hh = fh * u / 6
        d.rectangle(S(fx, y, fx + fw, y + hh), fill=rgb(col))
        y += hh
    d.rectangle(S(fx, fy, fx + fw, fy + fh), outline=rgb((0.6,) * 3), width=SS)

    return img


def render_plate(number):
    """Return the sharp plate as a BGR uint8 array."""
    img = plate_background().copy()
    draw_text(img, number.replace("-", " - "), W / 2, 110, 150, 0.58)
    img = img.resize((W, H), Image.LANCZOS)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def blur_plate(bgr, rng):
    plate = cv2.resize(bgr, BLUR_SIZE, interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(plate, (0, 0), BLUR_SIGMA, borderType=cv2.BORDER_REFLECT)
    # The game blur looks slightly washed out toward light grey
    b = cv2.addWeighted(b, 0.85, np.full_like(b, (205, 195, 195)), 0.15, 0)
    noise = rng.normal(0, 2.0, b.shape).astype(np.float32)
    b = np.clip(b.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    # Street View imagery is JPEG; low quality adds the same blockiness
    _, enc = cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, 55])
    return cv2.imdecode(enc, 1)


def random_numbers(count, seed):
    total = 26 ** 3 * 1000
    if count > total:
        raise SystemExit(f"Only {total} combinations exist")
    r = random.Random(seed)
    seen = set()
    while len(seen) < count:
        letters = "".join(r.choice(string.ascii_uppercase) for _ in range(3))
        seen.add(f"{letters}-{r.randint(0, 999):03d}")
    return sorted(seen)


def progress(done, total, start, width=30):
    # Redraw the same line with \r; only every 1% so printing doesn't slow the run
    if done != total and done % max(1, total // 100):
        return
    frac = done / total
    elapsed = time.time() - start
    eta = elapsed / done * (total - done) if done else 0
    bar = "#" * int(width * frac) + "-" * (width - int(width * frac))
    sys.stdout.write(f"\r[{bar}] {frac:6.1%}  {done}/{total}  "
                     f"{elapsed:5.0f}s elapsed, {eta:5.0f}s left ")
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="plates")
    ap.add_argument("--no-sharp", action="store_true", help="only write the blurred images")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "blurred"), exist_ok=True)
    if not args.no_sharp:
        os.makedirs(os.path.join(args.out, "sharp"), exist_ok=True)

    rng = np.random.default_rng(args.seed)
    start = time.time()
    with open(os.path.join(args.out, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["plate", "sharp_file", "blurred_file"])
        for i, num in enumerate(random_numbers(args.count, args.seed), 1):
            sharp = render_plate(num)
            blurred_path = f"blurred/{num}.jpg"
            cv2.imwrite(os.path.join(args.out, blurred_path), blur_plate(sharp, rng),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            sharp_path = ""
            if not args.no_sharp:
                sharp_path = f"sharp/{num}.jpg"
                cv2.imwrite(os.path.join(args.out, sharp_path), sharp, [cv2.IMWRITE_JPEG_QUALITY, 90])
            w.writerow([num, sharp_path, blurred_path])
            progress(i, args.count, start)
    print()


if __name__ == "__main__":
    main()
