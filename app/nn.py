"""Neural network that reads the six characters from a blurred crop.

A small ResNet turns the 192 x 96 input into a 2 x 12 grid of features;
six classifier heads (3 letters, 3 digits) read the flattened grid, so each
head can look at the part of the plate where its character sits. Trained on
data from the Rust generator; probabilities are calibrated with one
temperature fitted on held-out plates.
"""
import itertools
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .common import LETTERS, DIGITS, RUNS, device, read_labels, save_json, to_frame

IN_W, IN_H = 192, 96
ALPHABETS = [LETTERS] * 3 + [DIGITS] * 3
MODEL_DIR = RUNS / "nn"


def preprocess(img_rgb):
    """RGB float H x W x 3 (any size) -> 3 x 96 x 192 tensor, roughly zero-centred."""
    img = cv2.resize(to_frame(img_rgb), (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float() / 127.5 - 1.0


class PlateData(Dataset):
    def __init__(self, folder, augment=False):
        self.folder = Path(folder)
        self.rows = read_labels(folder)
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = cv2.imread(str(self.folder / "blurred" / r["file"]), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        if self.augment:
            # Small shifts and contrast changes, so the net doesn't rely on exact
            # crop placement or brightness
            rng = np.random.default_rng()
            dx, dy = rng.integers(-6, 7), rng.integers(-3, 4)
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            img = cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            img = img * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
        x = preprocess(img)
        p = r["plate"].replace("-", "")
        y = torch.tensor([ALPHABETS[k].index(p[k]) for k in range(6)])
        return x, y


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = None
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.skip is None else self.skip(x)))


class PlateNet(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        chans = [w, 2 * w, 4 * w, 8 * w]
        layers, cin = [], w
        for c in chans:
            layers += [Block(cin, c, 2), Block(c, c, 1)]
            cin = c
        self.body = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((2, 12))
        self.drop = nn.Dropout(0.2)
        feat = chans[-1] * 24
        self.heads = nn.ModuleList([nn.Linear(feat, len(a)) for a in ALPHABETS])
        self.width = width

    def forward(self, x):
        f = self.drop(self.pool(self.body(self.stem(x))).flatten(1))
        return [h(f) for h in self.heads]


def _loader(ds, batch, shuffle, workers):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0, drop_last=shuffle)


@torch.no_grad()
def collect_logits(model, loader, dev):
    model.eval()
    outs, ys = [[] for _ in range(6)], []
    for x, y in loader:
        x = x.to(dev, non_blocking=True)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg = model(x)
        for k in range(6):
            outs[k].append(lg[k].float().cpu())
        ys.append(y)
    return [torch.cat(o) for o in outs], torch.cat(ys)


def fit_temperature(logits, y):
    """One temperature for all six heads, minimising the log loss."""
    best = (math.inf, 1.0)
    for t in np.exp(np.linspace(np.log(0.3), np.log(5), 60)):
        nll = sum(F.cross_entropy(logits[k] / t, y[:, k]).item() for k in range(6))
        if nll < best[0]:
            best = (nll, float(t))
    return best[1]


def accuracy(logits, y):
    pred = torch.stack([lg.argmax(1) for lg in logits], 1)
    return float((pred == y).all(1).float().mean()), float((pred == y).float().mean())


def train(train_dir, val_dir, epochs=20, batch=256, lr=2e-3, width=48, workers=8, out=MODEL_DIR, progress=None):
    """Train and save the best model by exact-plate accuracy on val_dir.
    progress: optional callable(dict) for the UI."""
    dev = device()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    workers = min(workers, os.cpu_count() or 1)
    tr = _loader(PlateData(train_dir, augment=True), batch, True, workers)
    va = _loader(PlateData(val_dir), batch, False, workers)
    # channels_last speeds up convolutions on the GPU; the CPU path gains nothing
    # and crashed in backward in testing (PyTorch 2.16, small widths)
    fmt = torch.channels_last if dev.type == "cuda" else torch.contiguous_format
    model = PlateNet(width).to(dev).to(memory_format=fmt)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * len(tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    best, history, t0, step = -1.0, [], time.time(), 0
    for ep in range(epochs):
        model.train()
        run_loss = 0.0
        for i, (x, y) in enumerate(tr):
            x = x.to(dev, non_blocking=True).to(memory_format=fmt)
            y = y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = model(x)
                loss = sum(F.cross_entropy(lg[k].float(), y[:, k], label_smoothing=0.05) for k in range(6))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            run_loss = 0.98 * run_loss + 0.02 * loss.item() if i else loss.item()
            if progress and step % 20 == 0:
                el = time.time() - t0
                progress({"phase": "train", "epoch": ep + 1, "epochs": epochs, "step": step, "steps": steps,
                          "loss": round(run_loss, 4), "eta_s": round(el / step * (steps - step)), "history": history})
        logits, yv = collect_logits(model, va, dev)
        exact, chars = accuracy(logits, yv)
        history.append({"epoch": ep + 1, "loss": round(run_loss, 4), "val_exact": round(exact, 4), "val_chars": round(chars, 4)})
        print(f"epoch {ep + 1}/{epochs}  loss {run_loss:.3f}  val exact {exact:.1%}  chars {chars:.1%}", flush=True)
        if exact > best:
            best = exact
            t = fit_temperature(logits, yv)
            torch.save({"state": model.state_dict(), "width": width, "temperature": t}, out / "model.pt")
        save_json(out / "history.json", history)
        if progress:
            progress({"phase": "train", "epoch": ep + 1, "epochs": epochs, "step": step, "steps": steps,
                      "loss": round(run_loss, 4), "eta_s": round((time.time() - t0) / step * (steps - step)), "history": history})
    return history


_cache = {}


def load_model(path=MODEL_DIR / "model.pt"):
    path = Path(path)
    key = (str(path), path.stat().st_mtime)
    if key not in _cache:
        dev = device()
        ck = torch.load(path, map_location=dev)
        m = PlateNet(ck["width"]).to(dev)
        m.load_state_dict(ck["state"])
        m.eval()
        _cache.clear()
        _cache[key] = (m, ck["temperature"])
    return _cache[key]


def topk_plates(probs, k=10, per_slot=5):
    """probs: 6 arrays of per-slot probabilities -> k best plates with joint
    probability (slots treated as independent)."""
    best = [np.argsort(-p)[:per_slot] for p in probs]
    combos = np.array(list(itertools.product(*[range(per_slot)] * 6)))
    logp = np.zeros(len(combos))
    for s in range(6):
        logp += np.log(np.maximum(probs[s][best[s][combos[:, s]]], 1e-12))
    order = np.argsort(-logp)[:k]
    plates = []
    for o in order:
        ch = [ALPHABETS[s][best[s][combos[o, s]]] for s in range(6)]
        plates.append("".join(ch[:3]) + "-" + "".join(ch[3:]))
    return plates, np.exp(logp[order])


@torch.no_grad()
def predict(img_rgb, k=10, path=MODEL_DIR / "model.pt"):
    model, t = load_model(path)
    dev = next(model.parameters()).device
    x = preprocess(img_rgb)[None].to(dev)
    lg = model(x)
    probs = [F.softmax(l[0].float() / t, 0).cpu().numpy() for l in lg]
    plates, p = topk_plates(probs, k)
    return {"method": "nn", "plates": plates, "probs": p.tolist(),
            "char_probs": [float(pr.max()) for pr in probs]}


@torch.no_grad()
def predict_folder(folder, path=MODEL_DIR / "model.pt", batch=256, workers=None):
    """Batch predictions for a labelled folder: list of (true, top plates, probs)."""
    model, t = load_model(path)
    dev = next(model.parameters()).device
    workers = min(4, os.cpu_count() or 1) if workers is None else workers
    ds = PlateData(folder)
    logits, y = collect_logits(model, _loader(ds, batch, False, workers), dev)
    out = []
    for i, r in enumerate(ds.rows):
        probs = [F.softmax(logits[s][i] / t, 0).numpy() for s in range(6)]
        plates, p = topk_plates(probs, 10)
        out.append({"plate": r["plate"], "plates": plates, "probs": p.tolist(), "level": r["level"], "sigma": r["sigma"]})
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    train(a.train, a.val, a.epochs, a.batch, width=a.width, workers=a.workers)
