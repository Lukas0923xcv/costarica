"""Car scenes from a local SDXL model, and an optional edge-blending pass.

generate_scenes: text-to-image rear views of cars (paint, light, weather,
surroundings vary). The Rust generator places the dummy plate into these
scenes with perspective and copies the scene's lighting onto it.

harmonize: for crops written with `platesim dataset --sharp-only`, SDXL
repaints a thin ring *outside* the plate edge (contact shadow, how the plate
sits in its recess). The plate pixels are copied back afterwards, so the
characters never change and the labels stay correct. About 2-4 s per image
on an RTX 5070 Ti, so meant for test sets of a few hundred, not for the
training set.

The model (stabilityai/stable-diffusion-xl-base-1.0, about 7 GB) downloads
from Hugging Face on first use into ~/.cache/huggingface.
"""
import random
import time
from pathlib import Path

import cv2
import numpy as np

from .common import SCENES, read_labels

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
SCENE_W, SCENE_H = 1344, 768   # an SDXL training resolution, close to the canvas shape

VEHICLES = ["silver hatchback", "white pickup truck", "red sedan", "black SUV", "blue compact car",
            "grey minivan", "white taxi", "dusty 4x4", "dark green old sedan", "beige delivery van",
            "yellow small car", "maroon station wagon", "white motorbike rear fender", "orange truck tailgate"]
SETTINGS = ["on a sunny street in a Central American town", "in a supermarket parking lot at noon",
            "on a wet road after rain", "in the shade of trees", "at dusk with warm light",
            "on a dusty gravel road", "in harsh midday sun with hard shadows", "under an overcast sky",
            "next to a concrete wall", "on a busy city street"]
STYLE = "close-up photo of the rear bumper and plate holder of a {v}, {s}, shot on a phone, natural light, realistic, detailed paint and dirt"
NEGATIVE = "text, letters, numbers, writing, logo, watermark, cartoon, illustration, 3d render, blurry"


def _pipe():
    import torch
    from diffusers import StableDiffusionXLPipeline
    if not torch.cuda.is_available():
        raise SystemExit("SDXL needs the GPU (CUDA). Check `nvidia-smi` and the PyTorch install.")
    pipe = StableDiffusionXLPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate_scenes(n, out=SCENES, seed=0, steps=25, progress=None):
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start_idx = len(list(out.glob("scene_*.jpg")))
    pipe = _pipe()
    rnd = random.Random(seed + start_idx)
    t0 = time.time()
    for i in range(n):
        prompt = STYLE.format(v=rnd.choice(VEHICLES), s=rnd.choice(SETTINGS))
        g = torch.Generator("cuda").manual_seed(seed * 100_000 + start_idx + i)
        img = pipe(prompt, negative_prompt=NEGATIVE, width=SCENE_W, height=SCENE_H,
                   num_inference_steps=steps, guidance_scale=6.0, generator=g).images[0]
        img.save(out / f"scene_{start_idx + i:05d}.jpg", quality=92)
        if progress:
            el = time.time() - t0
            progress({"phase": "scenes", "done": i + 1, "total": n, "eta_s": round(el / (i + 1) * (n - i - 1)), "last": prompt})
        print(f"\r{i + 1}/{n} scenes", end="", flush=True)
    print()


def ring_mask(shape, corners, outer=14, inner=0):
    """255 in a band around the plate quad, outside the plate only."""
    h, w = shape
    quad = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(quad, corners.astype(np.int32), 255, lineType=cv2.LINE_AA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outer + 1, 2 * outer + 1))
    ring = cv2.dilate(quad, k)
    ring[quad > 0] = 0
    return ring, quad


def harmonize(folder, strength=0.35, steps=25, progress=None, inpaint=None):
    """Blend plate edges in crops written by `platesim dataset --sharp-only`.
    Writes over sharp/ in place; run `platesim blur --dir folder` afterwards.
    `inpaint` can be passed for testing; by default SDXL inpainting is used."""
    folder = Path(folder)
    rows = read_labels(folder)
    if inpaint is None:
        import torch
        from diffusers import AutoPipelineForInpainting
        base = _pipe()
        pipe = AutoPipelineForInpainting.from_pipe(base)
        pipe.set_progress_bar_config(disable=True)

        def inpaint(img_rgb, mask, seed):
            from PIL import Image
            h, w = img_rgb.shape[:2]
            # SDXL works best near 1024 px; dimensions must be multiples of 8
            s = 1024 / max(h, w)
            W, H = int(round(w * s / 8)) * 8, int(round(h * s / 8)) * 8
            im = Image.fromarray(cv2.resize(img_rgb, (W, H), interpolation=cv2.INTER_CUBIC))
            mk = Image.fromarray(cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST))
            g = torch.Generator("cuda").manual_seed(seed)
            res = pipe("photo of a license plate mounted on a car bumper, contact shadow, realistic",
                       negative_prompt=NEGATIVE, image=im, mask_image=mk, strength=strength,
                       num_inference_steps=steps, guidance_scale=5.0, width=W, height=H, generator=g).images[0]
            return cv2.resize(np.asarray(res), (w, h), interpolation=cv2.INTER_AREA)

    t0 = time.time()
    for i, r in enumerate(rows):
        path = folder / "sharp" / r["file"].replace(".jpg", ".png")
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        # Labels hold corners in the 366 x 183 frame; scale to this crop
        c = r["corners"] * np.float32([w / 366, h / 183])
        ring, quad = ring_mask((h, w), c)
        if ring.any():
            out = inpaint(img, ring, i)
            # Plate pixels come back unchanged, so the characters can't drift
            keep = (quad > 0)[..., None]
            img = np.where(keep, img, out).astype(np.uint8)
            cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if progress:
            el = time.time() - t0
            progress({"phase": "harmonize", "done": i + 1, "total": len(rows), "eta_s": round(el / (i + 1) * (len(rows) - i - 1))})
