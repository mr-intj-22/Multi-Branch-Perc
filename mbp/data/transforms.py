"""Letterbox (aspect-preserving) resize with padding, and simple augmentation, for instance masks.

Training: random horizontal flip, random scale (70-100% of the letterbox size), random placement
inside the square canvas, and brightness / contrast jitter. Nothing is cropped, so every object
that survives the resize stays in the image.
Evaluation: same letterbox size, placed at the top-left, no augmentation.
"""
from __future__ import annotations

import random
from typing import Tuple

import numpy as np
from PIL import Image


def letterbox(img: np.ndarray, masks: np.ndarray, boxes: np.ndarray, labels: np.ndarray, size: int,
              train: bool = False, rng: random.Random | None = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """img (H, W, 3) uint8, masks (K, H, W) uint8, boxes (K, 4) xyxy, labels (K,).
    Returns (image (S, S, 3) uint8, masks (K', S, S) uint8, boxes (K', 4), labels (K',)). K' drops empty masks."""
    rng = rng or random
    h, w = img.shape[:2]
    base = size / max(h, w)
    scale = base * (rng.uniform(0.7, 1.0) if train else 1.0)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))

    flip = train and rng.random() < 0.5
    im = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    ms = np.stack([np.asarray(Image.fromarray(m).resize((nw, nh), Image.NEAREST)) for m in masks]) \
        if len(masks) else np.zeros((0, nh, nw), np.uint8)
    bx = boxes * np.array([nw / w, nh / h, nw / w, nh / h], dtype=np.float32)
    if flip:
        im = im[:, ::-1]
        ms = ms[:, :, ::-1]
        bx = np.stack([nw - bx[:, 2], bx[:, 1], nw - bx[:, 0], bx[:, 3]], 1) if len(bx) else bx

    if train:
        ox, oy = rng.randint(0, size - nw), rng.randint(0, size - nh)
    else:
        ox, oy = 0, 0
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[oy:oy + nh, ox:ox + nw] = im
    out_m = np.zeros((len(ms), size, size), np.uint8)
    out_m[:, oy:oy + nh, ox:ox + nw] = ms
    out_b = bx + np.array([ox, oy, ox, oy], dtype=np.float32) if len(bx) else bx.reshape(0, 4)
    keep = out_m.reshape(len(out_m), -1).sum(1) > 0 if len(out_m) else np.zeros(0, bool)
    out_m, out_b, out_l = out_m[keep], out_b[keep], labels[keep]

    if train:
        b = rng.uniform(0.8, 1.2)
        c = rng.uniform(0.8, 1.2)
        f = canvas.astype(np.float32)
        mean = f[oy:oy + nh, ox:ox + nw].mean() if nh and nw else 0.0
        f = (f - mean) * c + mean
        f = f * b
        canvas = np.clip(f, 0, 255).astype(np.uint8)
    return canvas, out_m, out_b.astype(np.float32), out_l
