"""Template matcher on the GPU (falls back to the CPU).

Forward model: the blurred crop is the plate seen through a perspective
(7 pose parameters), blurred with a Gaussian of unknown strength. Because the
blur is linear, the blurred plate is the blurred background plus one blurred
template per character, shifted to where the layout puts it. Unknown lighting
is a smooth gain and offset across the plate, fitted in closed form per
candidate; the car colour bleeding in at the edges and the screws are extra
layers with free coefficients.

Recovery: find pose and blur strength with a number-independent model, then
search the characters (coordinate descent with restarts and pairwise swaps,
each step scoring a whole batch of candidates at once), re-fit the pose with
the decoded number, and give each leading candidate its own pose fit.
"""
import functools
import math

import numpy as np
import torch
import torch.nn.functional as F

import json

from .common import (OUT_H, OUT_W, RUNS, SLOT_ALPHABET, TEMPLATES, char_origins, device, display_text,
                     ensure_templates, glyph_meta, to_frame)

ROW_STEP = 2          # every 2nd row; at sigma >= 8 neighbouring rows are nearly identical
MARGIN = 12           # px left out at the frame edges so every pose is scored on the same pixels
GLYPHS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
GIDX = {c: i for i, c in enumerate(GLYPHS)}
SLOT_POS = [0, 1, 2, 4, 6, 7, 8]  # positions of A, B, C, -, 1, 2, 3 in "ABC - 123"
REF_TEXT = "BMT - 584"
SIGMA_GRID = list(range(8, 29, 2))

# Pose: dx, dy (frame px), size x/y, rotation deg, keystone, shear
POSE_LIMITS = torch.tensor([[-0.2 * OUT_W, 0.2 * OUT_W], [-0.2 * OUT_H, 0.2 * OUT_H],
                            [0.7, 1.2], [0.7, 1.25], [-12, 12], [-0.2, 0.2], [-0.08, 0.08]], dtype=torch.float64)
POSE_START = torch.tensor([0, 0, 1, 1, 0, 0, 0], dtype=torch.float64)
POSE_STD = torch.tensor([12, 8, 0.08, 0.1, 5, 0.08, 0.03], dtype=torch.float64)

WIN_ROWS = torch.arange(0, OUT_H, ROW_STEP)[MARGIN // ROW_STEP: -(MARGIN // ROW_STEP)]
WIN_COLS = torch.arange(MARGIN, OUT_W - MARGIN)


def _np_to_chw(a):
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).float()


@functools.lru_cache(maxsize=1)
def _sharp_templates():
    """Unblurred background, glyph differences and screw spots, CHW float32."""
    ensure_templates()
    bg = _np_to_chw(np.load(TEMPLATES / "bg.npy"))
    glyphs = torch.stack([_np_to_chw(np.load(TEMPLATES / f"glyph_{'dash' if c == '-' else c}.npy")) for c in GLYPHS])
    meta = glyph_meta()
    yy, xx = torch.meshgrid(torch.arange(OUT_H) + 0.5, torch.arange(OUT_W) + 0.5, indexing="ij")
    scale = OUT_W / meta["plate_w"]
    screws = torch.zeros(OUT_H, OUT_W)
    for sx, sy in meta["slots"][:2]:
        cx, cy = (sx + 32) * scale, (sy + 8) * scale
        d = ((xx - cx) ** 2 + (yy - cy) ** 2).sqrt()
        screws += (7.5 + 0.5 - d).clamp(0, 1)
    return bg, glyphs, screws


def _gauss_kernel(sigma):
    r = int(math.ceil(4 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum(), r


def _blur_padded(x, sigma, pad, pad_value=0.0):
    """Blur CHW (or NCHW) after padding with a constant on all sides.
    Returns the padded result, so content shifted out of the frame survives."""
    single = x.dim() == 3
    if single:
        x = x[None]
    k, r = _gauss_kernel(sigma)
    k = k.to(x.device)
    c = x.shape[1]
    x = F.pad(x, (pad, pad, pad, pad), value=pad_value)
    x = F.pad(x, (r, r, r, r), value=pad_value)
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return x[0] if single else x


class SigmaModel:
    """Blurred background, layers and glyph templates for one blur strength,
    restricted to the scored rows; glyphs keep a wide horizontal margin."""

    def __init__(self, sigma, dev):
        self.sigma = sigma
        bg, glyphs, screws = _sharp_templates()
        self.pad = pad = int(math.ceil(4 * sigma)) + 2
        rows = WIN_ROWS + pad
        cols = WIN_COLS + pad
        bgb = _blur_padded(bg, sigma, pad)
        self.bg = bgb[:, rows][:, :, cols].contiguous().to(dev)
        outside = _blur_padded(torch.zeros(1, OUT_H, OUT_W), sigma, pad, 1.0)
        self.outside = outside[0, rows][:, cols].contiguous().to(dev)
        sc = _blur_padded(screws[None], sigma, pad)
        self.screws = sc[0, rows][:, cols].contiguous().to(dev)
        gb = _blur_padded(glyphs, sigma, pad)               # N, 3, H+2p, W+2p
        self.glyphs = gb[:, :, rows].contiguous().to(dev)   # wide in x
        self.origin = torch.tensor([char_origins(c)[0] for c in GLYPHS], dtype=torch.float64)
        self.dev = dev

    def compose(self, plates):
        """Predicted blurred image (before lighting fit), B x 3 x rows x cols."""
        b = len(plates)
        gidx = torch.tensor([[GIDX[display_text(p)[i]] for i in SLOT_POS] for p in plates])
        org = torch.tensor([[char_origins(display_text(p))[i] for i in SLOT_POS] for p in plates], dtype=torch.float64)
        shift = (org - self.origin[gidx]).to(self.dev)   # B x 7, output px
        out = self.bg.expand(b, -1, -1, -1).clone()
        ncols = len(WIN_COLS)
        base = (WIN_COLS.to(self.dev).double() + self.pad)[None]
        width = self.glyphs.shape[-1]
        for j in range(7):
            t = self.glyphs[gidx[:, j].to(self.dev)]       # B, 3, rows, wide
            src = base - shift[:, j:j + 1]                  # B x cols, fractional
            x0 = src.floor()
            f = (src - x0).float()
            x0 = x0.long().clamp(0, width - 2)
            idx = x0[:, None, None, :].expand(-1, 3, t.shape[2], ncols)
            a = torch.gather(t, 3, idx)
            c = torch.gather(t, 3, idx + 1)
            out += a + (c - a) * f[:, None, None, :]
        return out


@functools.lru_cache(maxsize=None)
def _ramps(dev):
    """Smooth terms 1, x, y, x^2, xy, y^2 over the scored window."""
    h, w = len(WIN_ROWS), len(WIN_COLS)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, dtype=torch.float64),
                            torch.linspace(-1, 1, w, dtype=torch.float64), indexing="ij")
    x, y = xx.reshape(-1), yy.reshape(-1)
    r = torch.stack([torch.ones_like(x), x, y, x * x, x * y, y * y], 1)
    return r.to(dev)


class Scorer:
    """Closed-form lighting fit. Per colour channel the observation is
    gain(x, y) * model + offset(x, y) + a*outside + b*screws, with gain and
    offset quadratic in x and y. Returns the squared error left over."""

    def __init__(self, model):
        dev = model.dev
        r = _ramps(dev)
        extra = torch.stack([model.outside.reshape(-1), model.screws.reshape(-1)], 1).double()
        q, _ = torch.linalg.qr(torch.cat([r, extra], 1))
        self.q = q
        self.r = r
        k = r.shape[1]
        self.rr = (r[:, :, None] * r[:, None, :]).reshape(-1, k * k)
        self.qr = (q[:, :, None] * r[:, None, :]).reshape(q.shape[0], -1)
        self.k = k
        self.nq = q.shape[1]

    def prepare(self, y):
        """y: B x 3 x rows x cols observations -> (yp, syy)."""
        y = y.reshape(y.shape[0], 3, -1).double()
        yp = y - (y @ self.q) @ self.q.T
        return yp, (yp * yp).sum(-1)

    def sse(self, m, yp, syy):
        """m: B x 3 x rows x cols models; yp, syy from prepare (broadcast over B)."""
        b = max(m.shape[0], yp.shape[0])
        m = m.reshape(m.shape[0], 3, -1).double()
        k = self.k
        g = ((m * m) @ self.rr).reshape(m.shape[0], 3, k, k)
        qa = (m @ self.qr).reshape(m.shape[0], 3, self.nq, k)
        g = g - torch.einsum("bcqk,bcql->bckl", qa, qa)
        bb = (m * yp) @ self.r                                  # B x 3 x k
        tr = torch.diagonal(g, dim1=-2, dim2=-1).sum(-1).clamp_min(1e-12)
        g = g + torch.eye(k, dtype=g.dtype, device=g.device) * (1e-9 * tr)[..., None, None]
        sol = torch.linalg.solve(g, bb[..., None])[..., 0]     # batch dims broadcast
        return (syy - (bb * sol).sum(-1)).sum(-1).expand(b)


# ---------------------------------------------------------------------------
# Pose
# ---------------------------------------------------------------------------

def quad_from_pose(p):
    """B x 7 pose -> B x 4 x 2 corners (TL, TR, BR, BL) in frame px."""
    dx, dy, sx, sy, ang, key, shear = p.unbind(-1)
    top = 1 - key.clamp_min(0)
    bot = 1 + key.clamp_max(0)
    q = torch.stack([torch.stack([-top + shear, torch.full_like(top, -0.5)], -1),
                     torch.stack([top + shear, torch.full_like(top, -0.5)], -1),
                     torch.stack([bot - shear, torch.full_like(top, 0.5)], -1),
                     torch.stack([-bot - shear, torch.full_like(top, 0.5)], -1)], 1)
    a = torch.deg2rad(ang)
    c, s = torch.cos(a)[:, None], torch.sin(a)[:, None]
    x = q[..., 0] * c - q[..., 1] * s
    y = q[..., 0] * s + q[..., 1] * c
    x = x * (OUT_W / 2) * sx[:, None] + OUT_W / 2 + dx[:, None]
    y = y * OUT_H * sy[:, None] + OUT_H / 2 + dy[:, None]
    return torch.stack([x, y], -1)


def homographies(dst):
    """B x 4 x 2 quads -> B x 3 x 3 maps from the frame rectangle onto them."""
    src = torch.tensor([[0, 0], [OUT_W, 0], [OUT_W, OUT_H], [0, OUT_H]], dtype=torch.float64, device=dst.device)
    b = dst.shape[0]
    a = torch.zeros(b, 8, 8, dtype=torch.float64, device=dst.device)
    rhs = torch.zeros(b, 8, dtype=torch.float64, device=dst.device)
    for i in range(4):
        x, y = src[i]
        u, v = dst[:, i, 0], dst[:, i, 1]
        a[:, 2 * i, 0], a[:, 2 * i, 1], a[:, 2 * i, 2] = x, y, 1
        a[:, 2 * i, 6], a[:, 2 * i, 7] = -u * x, -u * y
        a[:, 2 * i + 1, 3], a[:, 2 * i + 1, 4], a[:, 2 * i + 1, 5] = x, y, 1
        a[:, 2 * i + 1, 6], a[:, 2 * i + 1, 7] = -v * x, -v * y
        rhs[:, 2 * i], rhs[:, 2 * i + 1] = u, v
    h = torch.linalg.solve(a, rhs)
    return torch.cat([h, torch.ones(b, 1, dtype=h.dtype, device=h.device)], 1).view(b, 3, 3)


@functools.lru_cache(maxsize=None)
def _window_points(dev):
    yy, xx = torch.meshgrid(WIN_ROWS.double() + 0.5, WIN_COLS.double() + 0.5, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1), torch.ones(xx.numel(), dtype=torch.float64)], 0).to(dev)


def rectify(img, poses):
    """img: 3 x H x W tensor. Returns B x 3 x rows x cols: the scored window
    of the plate frame, sampled from the image through each pose."""
    hm = homographies(quad_from_pose(poses))
    pts = hm @ _window_points(img.device)                 # B x 3 x n
    x = pts[:, 0] / pts[:, 2]
    y = pts[:, 1] / pts[:, 2]
    grid = torch.stack([x / OUT_W * 2 - 1, y / OUT_H * 2 - 1], -1).float()
    grid = grid.view(poses.shape[0], len(WIN_ROWS), len(WIN_COLS), 2)
    out = F.grid_sample(img[None].expand(poses.shape[0], -1, -1, -1), grid, mode="bilinear",
                        padding_mode="border", align_corners=False)
    return out


def pose_penalty(p):
    lim = POSE_LIMITS.to(p.device)
    lo, hi = lim[:, 0], lim[:, 1]
    over = (lo - p).clamp_min(0) + (p - hi).clamp_min(0)
    pen = (over / (hi - lo)).sum(-1) * 5.0
    q = quad_from_pose(p)
    out = ((-0.04 * OUT_W - q[..., 0]).clamp_min(0) + (q[..., 0] - 1.04 * OUT_W).clamp_min(0)
           + (-0.04 * OUT_H - q[..., 1]).clamp_min(0) + (q[..., 1] - 1.04 * OUT_H).clamp_min(0)).sum(-1)
    return pen + 0.02 * out


def cem(f, mean, std, iters=12, pop=128, elite=16, seed=0):
    """Cross-entropy search: sample poses around the mean, keep the best,
    move the mean there, shrink the spread. f maps B x 7 -> B."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    mean, std = mean.clone(), std.clone()
    best_v, best_p = math.inf, mean.clone()
    for _ in range(iters):
        p = mean + std * torch.randn(pop, 7, generator=g, dtype=torch.float64)
        p[0] = mean
        v = f(p).cpu()
        order = torch.argsort(v)
        if v[order[0]] < best_v:
            best_v, best_p = float(v[order[0]]), p[order[0]].clone()
        e = p[order[:elite]]
        mean = e.mean(0)
        std = e.std(0) * 0.9 + std * 0.1
    return best_p, best_v


@functools.lru_cache(maxsize=None)
def layout_basis(sigma, dev_str):
    """Grey-level basis that can represent any plate number approximately:
    background, and per slot the mean glyph plus 3 main shape variations,
    plus smooth light terms and the extra layers."""
    model = get_model(sigma, dev_str)
    dev = model.dev
    org = char_origins(REF_TEXT)
    # Background with the hyphen in place
    cols = [(model.bg + _single_glyph(model, "-", org[4])).mean(0).reshape(-1).double()]
    for slot, pos in enumerate([0, 1, 2, 6, 7, 8]):
        stack = torch.stack([_single_glyph(model, ch, org[pos]).mean(0).reshape(-1).double() for ch in SLOT_ALPHABET[slot]])
        mean = stack.mean(0)
        _, _, vt = torch.linalg.svd(stack - mean, full_matrices=False)
        cols.append(mean)
        cols.extend(vt[:3])
    r = _ramps(dev)
    bgc = cols[0]
    for k in range(1, r.shape[1]):
        cols += [r[:, k], bgc * r[:, k]]
    cols += [model.outside.reshape(-1).double(), model.screws.reshape(-1).double()]
    x = torch.stack([torch.ones_like(cols[0])] + cols, 1)
    q, _ = torch.linalg.qr(x)
    return q


def _single_glyph(model, ch, origin):
    """One shifted blurred glyph template, 3 x rows x cols."""
    t = model.glyphs[GIDX[ch]]
    shift = origin - float(model.origin[GIDX[ch]])
    src = (WIN_COLS.to(model.dev).double() + model.pad) - shift
    x0 = src.floor()
    f = (src - x0).float()
    x0 = x0.long().clamp(0, t.shape[-1] - 2)
    return t[..., x0] + (t[..., x0 + 1] - t[..., x0]) * f


@functools.lru_cache(maxsize=None)
def get_model(sigma, dev_str):
    return SigmaModel(sigma, torch.device(dev_str))


@functools.lru_cache(maxsize=None)
def get_scorer(sigma, dev_str):
    return Scorer(get_model(sigma, dev_str))


def layout_error(img, poses, sigma):
    q = layout_basis(sigma, str(img.device))
    y = rectify(img, poses).mean(1).reshape(poses.shape[0], -1).double()
    yc = y - y.mean(1, keepdim=True)
    res = y - (y @ q) @ q.T
    return (res * res).sum(1) / (yc * yc).sum(1).clamp_min(1e-9) + pose_penalty(poses)


def fit_pose(img, quick=False):
    """Pose and blur strength from the blurred crop alone."""
    it = 8 if quick else 14
    p, _ = cem(lambda ps: layout_error(img, ps.to(img.device), 16), POSE_START, POSE_STD, iters=it)
    errs = {s: float(layout_error(img, p[None].to(img.device), s)[0]) for s in SIGMA_GRID}
    sigma = min(errs, key=errs.get)
    p, _ = cem(lambda ps: layout_error(img, ps.to(img.device), sigma), p, POSE_STD * 0.3, iters=it // 2, seed=1)
    return p, sigma


# ---------------------------------------------------------------------------
# Character search
# ---------------------------------------------------------------------------

def fmt(chars):
    return "".join(chars[:3]) + "-" + "".join(chars[3:])


class Search:
    def __init__(self, img, pose, sigma, chunk=64):
        dev_str = str(img.device)
        self.model = get_model(sigma, dev_str)
        self.scorer = get_scorer(sigma, dev_str)
        y = rectify(img, pose[None].to(img.device))
        self.yp, self.syy = self.scorer.prepare(y)
        self.total = float(self.syy.sum())
        self.cache = {}
        self.chunk = chunk
        self.n_values = int(self.yp[0].numel())

    def score(self, plates):
        new = [p for p in dict.fromkeys(plates) if p not in self.cache]
        for i in range(0, len(new), self.chunk):
            part = new[i:i + self.chunk]
            m = self.model.compose(part)
            e = self.scorer.sse(m, self.yp, self.syy).cpu().tolist()
            self.cache.update(zip(part, e))
        return [self.cache[p] for p in plates]

    def descend(self, chars, rng):
        chars = list(chars)
        changed = True
        while changed:
            changed = False
            for k in rng.permutation(6):
                cands = []
                for ch in SLOT_ALPHABET[k]:
                    c2 = chars.copy()
                    c2[k] = ch
                    cands.append(fmt(c2))
                e = self.score(cands)
                best = SLOT_ALPHABET[k][int(np.argmin(e))]
                if best != chars[k]:
                    chars[k] = best
                    changed = True
        return chars

    def run(self, rng, restarts=6, start=None, top_pairs=5):
        starts = [list(start.replace("-", ""))] if start else []
        while len(starts) < restarts:
            starts.append([rng.choice(list(a)) for a in SLOT_ALPHABET])
        for s in starts:
            self.descend(s, rng)
        best = list(self.best().replace("-", ""))
        top = []
        for k in range(6):
            cands = []
            for ch in SLOT_ALPHABET[k]:
                c2 = best.copy()
                c2[k] = ch
                cands.append(fmt(c2))
            e = self.score(cands)
            top.append([SLOT_ALPHABET[k][i] for i in np.argsort(e)[:top_pairs]])
        pairs = []
        for i in range(6):
            for j in range(i + 1, 6):
                for a in top[i]:
                    for b in top[j]:
                        c2 = best.copy()
                        c2[i], c2[j] = a, b
                        pairs.append(fmt(c2))
        self.score(pairs)
        return self

    def best(self):
        return min(self.cache, key=self.cache.get)


def refine_pose(img, plate, pose, sigma, quick=False):
    """Pose and blur strength re-fitted with a decoded plate in the model."""
    dev_str = str(img.device)
    best = None
    for s in (sigma - 2, sigma, sigma + 2):
        if not (SIGMA_GRID[0] <= s <= SIGMA_GRID[-1]):
            continue
        model, scorer = get_model(s, dev_str), get_scorer(s, dev_str)
        m = model.compose([plate])

        def f(ps, scorer=scorer, m=m):
            yp, syy = scorer.prepare(rectify(img, ps.to(img.device)))
            return scorer.sse(m, yp, syy) / syy.sum(-1).clamp_min(1e-9) + pose_penalty(ps.to(img.device))

        p, v = cem(f, pose, POSE_STD * 0.12, iters=4 if quick else 7, pop=64, elite=8, seed=2)
        if best is None or v < best[0]:
            best = (v, p, s)
    return best[1], best[2], best[0]


def posterior(cache, n_values, temperature):
    plates = sorted(cache, key=cache.get)
    e = np.array([cache[p] for p in plates])
    var = e[0] / n_values
    logp = -(e - e[0]) / (2 * temperature * var)
    p = np.exp(logp - logp.max())
    return plates, p / p.sum(), e


DEFAULT_TEMPERATURE = 2000.0   # replaced by calibration (evaluate.py writes runs/calibration.json)


def recover(img_np, temperature=None, quick=False, seed=0, dev=None):
    """img_np: H x W x 3 RGB float (any size, resized to the frame).
    Returns ranked plates with probabilities, plus the fitted pose."""
    if temperature is None:
        cal = RUNS / "calibration.json"
        temperature = json.loads(cal.read_text()).get("template", DEFAULT_TEMPERATURE) if cal.exists() else DEFAULT_TEMPERATURE
    dev = dev or device()
    img = torch.from_numpy(np.ascontiguousarray(to_frame(img_np).transpose(2, 0, 1))).float().to(dev)
    rng = np.random.default_rng(seed)
    restarts = 4 if quick else 8
    pose, sigma = fit_pose(img, quick)
    s = Search(img, pose, sigma).run(rng, restarts)
    for _ in range(1 if quick else 2):
        best = s.best()
        pose, sigma, _ = refine_pose(img, best, pose, sigma, quick)
        s = Search(img, pose, sigma).run(rng, 2, start=best)
    # Each leading candidate gets its own pose, so none is judged with a pose
    # tuned to a different number
    cands = sorted(s.cache, key=s.cache.get)[:3 if quick else 6]
    rer = []
    for c in cands:
        p2, s2, v = refine_pose(img, c, pose, sigma, quick=True)
        rer.append((float(v), c, p2, s2))
    _, best, pose, sigma = min(rer, key=lambda r: r[0])
    s = Search(img, pose, sigma).run(rng, 2, start=best)
    plates, probs, errs = posterior(s.cache, s.n_values, temperature)
    return {
        "method": "template",
        "plates": plates, "probs": probs.tolist(), "sse": errs.tolist(),
        "sigma": sigma, "pose": pose.tolist(),
        "corners": quad_from_pose(pose[None])[0].tolist(),
        "evaluated": len(s.cache), "n_values": s.n_values,
    }
