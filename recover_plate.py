#!/usr/bin/env python3
"""Recover the number on a heavily blurred Costa Rica plate (ABC-123) by
template matching against a forward model of the plate.

The forward model is built from gen_plates.py: plate background (border,
slots, flag, "COSTA RICA", "CENTROAMERICA") plus one template per glyph.
Every template is blurred once with the same Gaussian as the image, so a
candidate number is scored by adding seven blurred glyph templates at the
positions the layout gives them, fitting brightness/contrast per colour
channel, and measuring the remaining squared error.

Photo mode (--photo) handles a plate photographed at an angle, with dirt,
uneven light and a crop box that doesn't fit the plate: it estimates the
plate's pose (position, size, rotation, keystone, shear) from the blurred
image, straightens it, and fits a lighting model that lets brightness and
contrast vary smoothly across the plate. Car colour bleeding into the plate
edges and the screws in the top slots are modelled as well.

Usage:
  python3 recover_plate.py blurred.jpg            # flat plate, crop fits the plate
  python3 recover_plate.py blurred.jpg --top 15
  python3 recover_plate.py blurred.jpg --photo    # photographed plate (slower)

Needs gen_plates.py in the same folder.
"""
import argparse
import functools
import string

import cv2
import numpy as np
from PIL import Image

import gen_plates as gp

LETTERS = string.ascii_uppercase
DIGITS = string.digits
SLOT_ALPHABET = [LETTERS] * 3 + [DIGITS] * 3
REF_TEXT = "BMT - 584"           # gen_plates sizes every number against this string
GLYPH_INDEX = [0, 1, 2, 4, 6, 7, 8]  # positions of A,B,C,-,1,2,3 in "ABC - 123"
OUT_W, OUT_H = gp.BLUR_SIZE
MARGIN = 12    # px left out at every edge so all tested offsets are scored on the same pixels
ROW_STEP = 2   # score every 2nd row; at sigma >= 8 adjacent rows carry almost the same information

# Temperature for turning squared errors into probabilities. JPEG and font
# mismatch make residuals correlated, so the raw Gaussian likelihood is far
# too sharp. Calibrated with eval_recover.py; override with --temperature.
DEFAULT_TEMPERATURE = 1800.0   # from eval_recover.py report, 'calib' scenario


def display_text(plate):
    return plate[:3] + " - " + plate[4:]


def to_model_res(pil_img):
    """SS-resolution PIL plate -> float32 BGR at the blur resolution, unblurred.
    Same resampling chain as gen_plates (LANCZOS to W x H, then INTER_AREA)."""
    a = np.asarray(pil_img.resize((gp.W, gp.H), Image.LANCZOS))[:, :, ::-1].astype(np.float32)
    return cv2.resize(a, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)


@functools.lru_cache(maxsize=4096)
def char_origins(text):
    """Pen x position of every character of `text` in blur-resolution pixels,
    replicating gen_plates.draw_text for the number line."""
    font = gp.load_font(200)
    ref = font.getbbox(REF_TEXT)
    bbox = font.getbbox(text)
    tw, th = bbox[2] - bbox[0], ref[3] - ref[1]
    lw = tw + 4
    sy = 150 * gp.SS / th
    sx = sy * 0.58
    nw = max(1, int(lw * sx))
    sxe = nw / lw
    x0 = int(gp.W / 2 * gp.SS - nw / 2)
    to_out = OUT_W / (gp.W * gp.SS)
    return tuple((x0 + (-bbox[0] + 2 + font.getlength(text[:k])) * sxe) * to_out
                 for k in range(len(text)))


class PlateModel:
    """Blurred background plus blurred, cropped glyph templates for one sigma.

    photo=True blurs as if the plate sat on a black surround instead of
    mirroring its edges, and adds two extra single-channel layers: the
    blurred area outside the plate (times the unknown car colour) and the
    blurred screw spots (times their unknown darkness). Blur is linear, so
    blurred photo = blurred plate + colour * outside + darkness * screws."""

    def __init__(self, sigma, photo=False):
        self.sigma = sigma
        self.photo = photo
        bg_pil = gp.plate_background()
        bg = to_model_res(bg_pil)
        self.bg = np.ascontiguousarray(self._blur(bg)[::ROW_STEP])
        self.glyphs = {}
        for g in LETTERS + DIGITS + "-":
            img = bg_pil.copy()
            gp.draw_text(img, g, gp.W / 2, 110, 150, 0.58)
            d = self._blur(to_model_res(img) - bg)[::ROW_STEP]
            cols = np.where(np.abs(d).max(axis=(0, 2)) > 1e-3)[0]
            c0, c1 = cols[0], cols[-1] + 1
            self.glyphs[g] = (np.ascontiguousarray(d[:, c0:c1]), c0, char_origins(g)[0])
        if photo:
            self.outside = np.ascontiguousarray(self._blur(np.zeros((OUT_H, OUT_W), np.float32), pad_value=1.0)[::ROW_STEP])
            spots = np.zeros((OUT_H, OUT_W), np.float32)
            for sx in (104, gp.W - 173):  # slot centres in gen_plates, at the model's half resolution
                cv2.circle(spots, (sx // 2, 20), 7, 1.0, -1, cv2.LINE_AA)
            self.screws = np.ascontiguousarray(self._blur(spots)[::ROW_STEP])

    def _blur(self, a, pad_value=0.0):
        if not self.photo:
            return cv2.GaussianBlur(a, (0, 0), self.sigma, borderType=cv2.BORDER_REFLECT)
        pad = int(4 * self.sigma) + 2
        big = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[pad_value] * 4)
        big = cv2.GaussianBlur(big, (0, 0), self.sigma, borderType=cv2.BORDER_CONSTANT)
        return big[pad:-pad, pad:-pad]

    def compose(self, plate):
        """Predicted blurred image (before brightness fit) for a plate number."""
        text = display_text(plate)
        origins = char_origins(text)
        m = self.bg.copy()
        for idx in GLYPH_INDEX:
            t, c0, oc = self.glyphs[text[idx]]
            x = c0 + int(round(origins[idx] - oc))
            a, b = max(0, x), min(OUT_W, x + t.shape[1])
            if b > a:
                m[:, a:b] += t[:, a - x:b - x]
        return m

    def compose_average(self):
        """Model with every slot set to the mean glyph of its alphabet; used to
        find layout and blur strength before the characters are known."""
        origins = char_origins(REF_TEXT)
        m = self.bg.copy()
        for slot, idx in enumerate(GLYPH_INDEX):
            alphabet = "-" if idx == 4 else SLOT_ALPHABET[slot if slot < 3 else slot - 1]
            for g in alphabet:
                t, c0, oc = self.glyphs[g]
                x = c0 + int(round(origins[idx] - oc))
                a, b = max(0, x), min(OUT_W, x + t.shape[1])
                m[:, a:b] += t[:, a - x:b - x] / len(alphabet)
        return m


@functools.lru_cache(maxsize=None)
def get_model(sigma, photo=False):
    return PlateModel(sigma, photo)


@functools.lru_cache(maxsize=1)
def _ramps():
    """Smooth position terms over the scored window: 1, x, y, x^2, xy, y^2.
    Brightness and contrast may vary across the plate along these, which
    absorbs uneven light and soft shadows."""
    h = len(range(0, OUT_H, ROW_STEP)) - 2 * (MARGIN // ROW_STEP)
    w = OUT_W - 2 * MARGIN
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    x = (xx / (w - 1) * 2 - 1).ravel()
    y = (yy / (h - 1) * 2 - 1).ravel()
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)


@functools.lru_cache(maxsize=1)
def _ramp_products():
    r = _ramps()
    k = r.shape[1]
    return np.einsum("nk,nl->nkl", r, r).reshape(-1, k * k)


class Target:
    """Observed image with statistics precomputed for fast scoring.

    illum=False: per channel  Y = a*M + b
    illum=True:  per channel  Y = gain(x, y)*M + offset(x, y), gain and offset smooth
    with x^2, xy, y^2 terms as well. This absorbs uneven light and soft
    shadows across the plate."""

    def __init__(self, img, illum=False, extra=()):
        """extra: single-channel layers (row-subsampled, full frame) with a free
        coefficient per channel, e.g. car colour bleeding in, screw spots."""
        y = _crop(img[::ROW_STEP]).reshape(-1, 3).astype(np.float64)
        self.n = y.shape[0]
        self.illum = illum
        if illum:
            r = _ramps()
            cols = [r] + [_crop(e).reshape(-1, 1).astype(np.float64) for e in extra]
            q, _ = np.linalg.qr(np.concatenate(cols, 1))
            self.nq = q.shape[1]
            self.qr = np.einsum("nq,nk->nqk", q, r).reshape(self.n, -1)
            yp = y - q @ (q.T @ y)
            self.yp = yp
            self.syy = (yp ** 2).sum(0)
        else:
            self.yc = (y - y.mean(0)).astype(np.float32)
            self.syy = (self.yc.astype(np.float64) ** 2).sum(0)

    def sse(self, m):
        """Squared error after the best brightness fit (closed form)."""
        mc = _crop(m).reshape(-1, 3)
        if not self.illum:
            mc = mc - mc.mean(0)
            smm = np.einsum("ij,ij->j", mc, mc, dtype=np.float64)
            smy = np.einsum("ij,ij->j", mc, self.yc, dtype=np.float64)
            return float((self.syy - smy ** 2 / np.maximum(smm, 1e-9)).sum())
        r = _ramps()
        rr = _ramp_products()
        k = r.shape[1]
        # Columns per channel are m times each ramp; all sums come from three products.
        # float64 throughout: g is a difference of large, nearly equal sums
        m64 = mc.astype(np.float64)
        g = ((m64 * m64).T @ rr).reshape(3, k, k)
        qa = (m64.T @ self.qr).reshape(3, self.nq, k)
        g = g - np.einsum("cqk,cql->ckl", qa, qa)
        b = (m64 * self.yp).T @ r
        g += np.eye(k) * (1e-9 * np.trace(g, axis1=1, axis2=2))[:, None, None]
        sol = np.linalg.solve(g, b[..., None])[..., 0]
        return float((self.syy - (b * sol).sum(1)).sum())

    def total(self):
        return float(self.syy.sum())


def shift_image(img, dx, dy):
    mat = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(img, mat, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _crop(a):
    return a[MARGIN // ROW_STEP:-(MARGIN // ROW_STEP), MARGIN:-MARGIN]


@functools.lru_cache(maxsize=None)
def layout_basis(sigma, n_pc=3, illum=False, photo=False):
    """Number-independent design matrix for layout fitting (grey values).
    Columns: constant, background with hyphen, and for each of the six slots
    the mean glyph plus its first n_pc principal components. Any plate number
    is close to a linear combination of these, so the layout fit no longer
    depends on which characters are on the plate."""
    model = get_model(sigma, photo)
    origins = char_origins(REF_TEXT)
    cols = [np.ones(_crop(model.bg).shape[:2], np.float32)]
    bg = model.bg.copy()
    t, c0, oc = model.glyphs["-"]
    x = c0 + int(round(origins[4] - oc))
    bg[:, x:x + t.shape[1]] += t
    cols.append(_crop(bg).mean(2))
    for slot, idx in enumerate([0, 1, 2, 6, 7, 8]):
        stack = []
        for g in SLOT_ALPHABET[slot]:
            m = np.zeros_like(model.bg)
            t, c0, oc = model.glyphs[g]
            x = c0 + int(round(origins[idx] - oc))
            a, b = max(0, x), min(OUT_W, x + t.shape[1])
            m[:, a:b] += t[:, a - x:b - x]
            stack.append(_crop(m).mean(2).ravel())
        stack = np.array(stack)
        mean = stack.mean(0)
        _, _, vt = np.linalg.svd(stack - mean, full_matrices=False)
        cols.append(mean.reshape(cols[0].shape))
        cols.extend(v.reshape(cols[0].shape) for v in vt[:n_pc])
    if illum:
        shape = cols[0].shape
        bgc = cols[1].ravel()
        for term in _ramps().T[1:]:
            cols += [term.reshape(shape), (bgc * term).reshape(shape)]
    if photo:
        cols += [_crop(model.outside), _crop(model.screws)]
    x = np.stack([c.ravel() for c in cols], 1).astype(np.float64)
    q, _ = np.linalg.qr(x)
    return q


def layout_error(img, sigma, dx, dy):
    y = _crop(shift_image(img, dx, dy)[::ROW_STEP]).mean(2).ravel().astype(np.float64)
    q = layout_basis(sigma)
    r = y - q @ (q.T @ y)
    return float(r @ r)


def fit_layout(img, sigmas=range(8, 27, 2), shifts=range(-10, 11, 2), keep=3):
    """Search for blur strength and plate offset: 2 px grid, then 1 px around
    the best point of each sigma. Returns the `keep` best (sigma, dx, dy),
    at most one per sigma."""
    per_sigma = {}
    for s in sigmas:
        best = min((layout_error(img, s, dx, dy), dx, dy) for dx in shifts for dy in shifts)
        _, bx, by = best
        best = min([best] + [(layout_error(img, s, bx + i, by + j), bx + i, by + j)
                             for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j])
        per_sigma[s] = (best[0], s, best[1], best[2])
    ranked = sorted(per_sigma.values())
    return [r[1:] for r in ranked[:keep]]


def refine_layout(img, plate, sigma, dx, dy):
    """Fine search around the coarse fit, using the decoded plate."""
    best = None
    for s in (sigma - 1, sigma, sigma + 1):
        if s < 4:
            continue
        m = get_model(s).compose(plate)
        for ddx in (-1, 0, 1):
            for ddy in (-1, 0, 1):
                e = Target(shift_image(img, dx + ddx, dy + ddy)).sse(m)
                if best is None or e < best[0]:
                    best = (e, s, dx + ddx, dy + ddy)
    return best[1:]


def fmt(chars):
    return "".join(chars[:3]) + "-" + "".join(chars[3:])


def search(target, model, rng, restarts=6, start=None):
    """Coordinate descent over the six characters with random restarts,
    then all pairwise swaps among each slot's best alternatives.
    Returns {plate: sse} for every plate evaluated."""
    cache = {}

    def sse(p):
        if p not in cache:
            cache[p] = target.sse(model.compose(p))
        return cache[p]

    def descend(chars):
        chars = list(chars)
        changed = True
        while changed:
            changed = False
            for k in rng.permutation(6):
                trial = {}
                for ch in SLOT_ALPHABET[k]:
                    c2 = chars.copy()
                    c2[k] = ch
                    trial[ch] = sse(fmt(c2))
                best_ch = min(trial, key=trial.get)
                if best_ch != chars[k]:
                    chars[k] = best_ch
                    changed = True
        return chars

    starts = [list(start.replace("-", ""))] if start else []
    while len(starts) < restarts:
        starts.append([rng.choice(list(a)) for a in SLOT_ALPHABET])
    for s0 in starts:
        descend(s0)

    # Joint changes of two characters, which single-slot descent can't make
    best = min(cache, key=cache.get)
    bchars = list(best.replace("-", ""))
    top = []
    for k in range(6):
        scores = {}
        for ch in SLOT_ALPHABET[k]:
            c2 = bchars.copy()
            c2[k] = ch
            scores[ch] = sse(fmt(c2))
        top.append(sorted(scores, key=scores.get)[:5])
    for i in range(6):
        for j in range(i + 1, 6):
            for a in top[i]:
                for b in top[j]:
                    c2 = bchars.copy()
                    c2[i], c2[j] = a, b
                    sse(fmt(c2))
    return cache


def posterior(cache, n_values, temperature):
    """Softmax over evaluated plates. Noise variance is estimated from the best
    fit's residual; temperature widens it to account for correlated errors."""
    plates = sorted(cache, key=cache.get)
    e = np.array([cache[p] for p in plates])
    var = e[0] / n_values
    logp = -(e - e[0]) / (2 * temperature * var)
    p = np.exp(logp - logp.max())
    p /= p.sum()
    return plates, p, e


def char_confidence(plates, probs):
    """Marginal probability of the top plate's character in each slot."""
    best = plates[0].replace("-", "")
    conf = []
    for k in range(6):
        conf.append(float(sum(pr for pl, pr in zip(plates, probs) if pl.replace("-", "")[k] == best[k])))
    return conf


def recover(img, temperature=DEFAULT_TEMPERATURE, seed=0, restarts=10, fit=True, sigma=None):
    """img: BGR plate crop of any size. Returns a result dict."""
    img = cv2.resize(img, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    rng = np.random.default_rng(seed)
    layouts = fit_layout(img) if fit else [(sigma or gp.BLUR_SIGMA, 0, 0)]
    runs = []
    for sigma, dx, dy in layouts:
        target = Target(shift_image(img, dx, dy))
        cache = search(target, get_model(sigma), rng, restarts if not fit else max(4, restarts // 2))
        if fit:
            # Alternate layout refinement and decoding until the layout settles
            for _ in range(4):
                best = min(cache, key=cache.get)
                new = refine_layout(img, best, sigma, dx, dy)
                if new == (sigma, dx, dy):
                    break
                sigma, dx, dy = new
                target = Target(shift_image(img, dx, dy))
                cache = search(target, get_model(sigma), rng, 2, start=best)
        runs.append((min(cache.values()), sigma, dx, dy, target, cache))
    _, sigma, dx, dy, target, cache = min(runs, key=lambda r: r[0])
    plates, probs, errs = posterior(cache, target.n * 3, temperature)
    return {
        "plates": plates, "probs": probs, "sse": errs, "sigma": sigma, "dx": dx, "dy": dy,
        "char_conf": char_confidence(plates, probs), "target": target, "model": get_model(sigma),
        "evaluated": sum(len(r[5]) for r in runs),
    }


# ---------------------------------------------------------------------------
# Photo mode: plate tilted in perspective, uneven light, loose crop box
# ---------------------------------------------------------------------------

PHOTO_TEMPERATURE = 2000.0   # from eval_recover.py report, 'photo_calib' scenario
PLATE_RECT = np.float32([[0, 0], [OUT_W, 0], [OUT_W, OUT_H], [0, OUT_H]])
OUTSIDE_OK = 0.04            # corners may sit this far outside the crop (fraction of size)


def rectify(img, corners):
    """Warp the crop so the plate quad (TL, TR, BR, BL) fills the model frame."""
    h = cv2.getPerspectiveTransform(np.float32(corners), PLATE_RECT)
    return cv2.warpPerspective(img, h, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def corner_penalty(corners):
    """Large cost for quads that leave the crop or fold over, so the fit can't
    stretch replicated border pixels into a fake good match."""
    c = np.asarray(corners, np.float64)
    lim_x, lim_y = OUT_W * OUTSIDE_OK, OUT_H * OUTSIDE_OK
    out = (np.clip(-lim_x - c[:, 0], 0, None) + np.clip(c[:, 0] - OUT_W - lim_x, 0, None)
           + np.clip(-lim_y - c[:, 1], 0, None) + np.clip(c[:, 1] - OUT_H - lim_y, 0, None)).sum()
    w_top, w_bot = c[1, 0] - c[0, 0], c[2, 0] - c[3, 0]
    h_l, h_r = c[3, 1] - c[0, 1], c[2, 1] - c[1, 1]
    small = sum(max(0.0, 0.5 * ref - v) for v, ref in
                [(w_top, OUT_W), (w_bot, OUT_W), (h_l, OUT_H), (h_r, OUT_H)])
    return 0.02 * (out + small)


def photo_layout_error(img, corners, sigma):
    """Fraction of the variance the number-independent basis can't explain."""
    y = _crop(rectify(img, corners)[::ROW_STEP]).mean(2).ravel().astype(np.float64)
    q = layout_basis(sigma, illum=True, photo=True)
    yc = y - y.mean()
    r = y - q @ (q.T @ y)
    return float(r @ r) / max(float(yc @ yc), 1e-9) + corner_penalty(corners)


def nelder_mead(f, x0, step, iters=200, tol=1e-7):
    """Plain Nelder-Mead, so the scripts need no scipy."""
    n = len(x0)
    pts = [np.array(x0, np.float64)]
    for i in range(n):
        p = pts[0].copy()
        p[i] += step
        pts.append(p)
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol:
            break
        cen = np.mean(pts[:-1], axis=0)
        xr = cen + (cen - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = cen + 2 * (cen - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = cen + 0.5 * (pts[-1] - cen)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, len(pts)):
                    pts[i] = pts[0] + 0.5 * (pts[i] - pts[0])
                    vals[i] = f(pts[i])
    i = int(np.argmin(vals))
    return pts[i], vals[i]


SIGMA_RANGE = (8, 26)

# Plate pose: centre x/y (frame px), size x/y (fraction of frame), rotation (deg),
# keystone (top vs bottom width), shear (top vs bottom offset). Limits keep the
# fit to shapes a real plate can take; outside them a penalty applies.
POSE_LIMITS = np.array([[-0.2 * OUT_W, 0.2 * OUT_W], [-0.2 * OUT_H, 0.2 * OUT_H],
                        [0.7, 1.2], [0.7, 1.25], [-12, 12], [-0.2, 0.2], [-0.08, 0.08]])
POSE_STEP = np.array([4.0, 3.0, 0.03, 0.04, 2.0, 0.03, 0.015])


def quad_from_pose(pose):
    """Corners TL, TR, BR, BL in frame px. Built on a 2:1 plate in metric units,
    then keystone, shear and rotation, then separate x/y scale, matching how a
    rotated plate looks after its crop box is resized to the frame."""
    dx, dy, sx, sy, ang, key, shear = pose
    top, bot = 1 - max(key, 0), 1 + min(key, 0)
    q = np.array([[-top, -0.5], [top, -0.5], [bot, 0.5], [-bot, 0.5]], np.float64)
    q[:, 0] += shear * np.array([1, 1, -1, -1])
    a = np.deg2rad(ang)
    q = q @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T
    q[:, 0] *= OUT_W / 2 * sx
    q[:, 1] *= OUT_H * sy
    return (q + [OUT_W / 2 + dx, OUT_H / 2 + dy]).astype(np.float32)


def pose_penalty(pose):
    lo, hi = POSE_LIMITS[:, 0], POSE_LIMITS[:, 1]
    over = np.clip(lo - pose, 0, None) + np.clip(pose - hi, 0, None)
    return float((over / (hi - lo)).sum()) * 5.0


def fit_quad(img, sigmas=range(10, 27, 2)):
    """Find plate pose and blur strength from the blurred crop alone. Short
    runs from several sizes and rotations, then the best three are polished."""
    def f(pose, s):
        return photo_layout_error(img, quad_from_pose(pose), s) + pose_penalty(pose)

    starts = []
    for size in (1.0, 0.9):
        for ang in (-6, 0, 6):
            p0 = np.array([0, 0, size, size, ang, 0, 0], np.float64)
            x, v = nelder_mead(lambda d: f(p0 + d * POSE_STEP, 16), np.zeros(7), step=1.0, iters=80)
            starts.append((v, p0 + x * POSE_STEP))
    starts.sort(key=lambda s: s[0])
    best = None
    for _, p0 in starts[:3]:
        x, v = nelder_mead(lambda d: f(p0 + d * POSE_STEP, 16), np.zeros(7), step=0.7, iters=200)
        if best is None or v < best[0]:
            best = (v, p0 + x * POSE_STEP)
    pose = best[1]
    sigma = min(sigmas, key=lambda s: f(pose, s))
    x, _ = nelder_mead(lambda d: f(pose + d * POSE_STEP, sigma), np.zeros(7), step=0.5, iters=200)
    return pose + x * POSE_STEP, sigma


def refine_quad(img, plate, pose, sigma):
    """Re-fit pose and blur strength with the decoded plate in the model."""
    def err(ps, s):
        t = photo_target(img, quad_from_pose(ps), s)
        return t.sse(get_model(s, True).compose(plate)) / max(t.total(), 1e-9) + pose_penalty(ps)

    best_s = min((s for s in (sigma - 2, sigma - 1, sigma, sigma + 1, sigma + 2)
                  if SIGMA_RANGE[0] <= s <= SIGMA_RANGE[1]),
                 key=lambda s: err(pose, s))
    x, _ = nelder_mead(lambda d: err(pose + d * POSE_STEP, best_s), np.zeros(7), step=0.3, iters=160)
    return pose + x * POSE_STEP, best_s


def photo_target(img, corners, sigma):
    m = get_model(sigma, True)
    return Target(rectify(img, corners), illum=True, extra=(m.outside, m.screws))


def recover_photo(img, temperature=PHOTO_TEMPERATURE, seed=0, restarts=8, rounds=2, rerank_top=6):
    """Like recover(), for a plate photographed at an angle, with dirt and
    uneven light. Estimates the plate corners, straightens the image and
    decodes with the lighting-aware fit."""
    img = cv2.resize(img, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    rng = np.random.default_rng(seed)
    pose, sigma = fit_quad(img)
    target = photo_target(img, quad_from_pose(pose), sigma)
    cache = search(target, get_model(sigma, True), rng, restarts)
    for _ in range(rounds):
        best = min(cache, key=cache.get)
        pose, sigma = refine_quad(img, best, pose, sigma)
        target = photo_target(img, quad_from_pose(pose), sigma)
        cache = search(target, get_model(sigma, True), rng, 3, start=best)

    # Each of the leading candidates gets its own pose fit, so a candidate
    # isn't judged with a pose tuned to a different number
    rerank = []
    for cand in sorted(cache, key=cache.get)[:rerank_top]:
        p2, s2 = refine_quad(img, cand, pose, sigma)
        t2 = photo_target(img, quad_from_pose(p2), s2)
        rerank.append((t2.sse(get_model(s2, True).compose(cand)) / max(t2.total(), 1e-9), cand, tuple(p2), s2))
    _, best, pose, sigma = min(rerank)
    pose = np.array(pose)
    corners = quad_from_pose(pose)
    target = photo_target(img, corners, sigma)
    cache = search(target, get_model(sigma, True), rng, 3, start=best)
    plates, probs, errs = posterior(cache, target.n * 3, temperature)
    return {
        "plates": plates, "probs": probs, "sse": errs, "sigma": sigma, "corners": corners, "pose": pose,
        "char_conf": char_confidence(plates, probs), "target": target, "model": get_model(sigma, True),
        "evaluated": len(cache),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--no-fit", action="store_true", help="assume sigma 16 and no offset")
    ap.add_argument("--photo", action="store_true",
                    help="plate photographed at an angle, with dirt or uneven light (slower)")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Cannot read {args.image}")
    if args.photo:
        r = recover_photo(img, args.temperature if args.temperature != DEFAULT_TEMPERATURE else PHOTO_TEMPERATURE)
        c = r["corners"]
        print(f"Plate fit: blur sigma {r['sigma']}, corners TL ({c[0][0]:.0f},{c[0][1]:.0f}) "
              f"BR ({c[2][0]:.0f},{c[2][1]:.0f}) in a {OUT_W}x{OUT_H} frame, {r['evaluated']} plates scored")
    else:
        r = recover(img, args.temperature, fit=not args.no_fit)
        print(f"Layout fit: blur sigma {r['sigma']}, offset dx {r['dx']} dy {r['dy']}, "
              f"{r['evaluated']} plates scored")
    print(f"Per-character confidence for {r['plates'][0]}: "
          + " ".join(f"{c}:{p:.0%}" for c, p in zip(r["plates"][0].replace("-", ""), r["char_conf"])))
    print(f"{'rank':>4}  {'plate':8}  {'prob':>7}  {'rel. error':>10}")
    for i in range(min(args.top, len(r["plates"]))):
        print(f"{i + 1:>4}  {r['plates'][i]:8}  {r['probs'][i]:7.2%}  {r['sse'][i] / r['sse'][0]:10.4f}")


if __name__ == "__main__":
    main()
