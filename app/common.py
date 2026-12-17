"""Shared paths, device choice, plate layout and dataset helpers."""
import csv
import functools
import json
import os
import string
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TEMPLATES = DATA / "templates"
SCENES = DATA / "scenes"
RUNS = ROOT / "runs"
PLATESIM = ROOT / "platesim" / "target" / "release" / "platesim"

LETTERS = string.ascii_uppercase
DIGITS = string.digits
SLOT_ALPHABET = [LETTERS] * 3 + [DIGITS] * 3
OUT_W, OUT_H = 366, 183


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def display_text(plate):
    """'ABC-123' -> 'ABC - 123', the form drawn on the plate."""
    return plate[:3] + " - " + plate[4:]


def run_platesim(*args):
    """Run the Rust generator; builds must exist (setup.sh)."""
    if not PLATESIM.exists():
        raise SystemExit(f"{PLATESIM} missing, run ./setup.sh first")
    subprocess.run([str(PLATESIM), *map(str, args)], check=True)


def ensure_templates():
    if not (TEMPLATES / "meta.json").exists():
        run_platesim("templates", "--out", TEMPLATES)


@functools.lru_cache(maxsize=1)
def glyph_meta():
    ensure_templates()
    meta = json.loads((TEMPLATES / "meta.json").read_text())
    meta["by_char"] = {m["ch"]: m for m in meta["glyphs"]}
    return meta


@functools.lru_cache(maxsize=8192)
def char_origins(text):
    """Pen x of each character of `text` on the number line, in output pixels.
    Mirrors plate::layout in the Rust renderer."""
    meta = glyph_meta()
    g = meta["by_char"]
    ss = meta["ss"]
    to_out = meta["out_w"] / (meta["plate_w"] * ss)
    pens, p = [], 0.0
    for c in text:
        pens.append(p)
        p += g[c]["advance"]
    ink = [(pp + g[c]["ink_min_x"], pp + g[c]["ink_max_x"]) for pp, c in zip(pens, text) if c != " "]
    off = meta["number_cx"] * ss - (min(a for a, _ in ink) + max(b for _, b in ink)) / 2
    return tuple((pp + off) * to_out for pp in pens)


def read_labels(folder):
    with open(Path(folder) / "labels.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["sigma"] = float(r["sigma"])
        r["corners"] = np.array([[float(r[f"c{i}x"]), float(r[f"c{i}y"])] for i in range(4)], np.float32)
    return rows


def load_rgb(path):
    """Image as float32 RGB, H x W x 3, 0..255."""
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32)


def to_frame(img):
    """Resize any crop to the 366 x 183 frame the methods work in."""
    if img.shape[1] != OUT_W or img.shape[0] != OUT_H:
        img = cv2.resize(img, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
    return img


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
