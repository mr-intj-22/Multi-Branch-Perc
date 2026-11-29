"""PCA of the shared encoder's last-layer patch features (pure PyTorch, no timm).

Writes a contact sheet, one row per image: original | PCA of patch features (3 components as RGB),
plus a JSON file with per-frame timing and shapes.

Usage:  python tools/pca_viz.py --images FOLDER_OR_FILES... --out results/name.jpg [--max-images 6] [--width 1280]
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mbp.encoder import SharedEncoder  # noqa: E402


def pca_rgb(feats: torch.Tensor) -> torch.Tensor:
    """feats (N, C) -> (N, 3) in [0, 1]: top-3 principal components, each stretched over its 1-99% range."""
    x = feats - feats.mean(0, keepdim=True)
    _, _, v = torch.linalg.svd(x, full_matrices=False)
    p = x @ v[:3].T
    lo, hi = torch.quantile(p, 0.01, dim=0), torch.quantile(p, 0.99, dim=0)
    return ((p - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)


def collect(inputs, max_images):
    paths = []
    for p in inputs:
        if os.path.isdir(p):
            paths += sorted(glob.glob(os.path.join(p, "*.jpg")) + glob.glob(os.path.join(p, "*.png")))
        else:
            paths.append(p)
    if len(paths) > max_images:  # spread the picks evenly over the folder
        idx = np.linspace(0, len(paths) - 1, max_images).round().astype(int)
        paths = [paths[i] for i in idx]
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="dinov3_vits16")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--max-images", type=int, default=6)
    ap.add_argument("--panel-width", type=int, default=480, help="width of each panel in the contact sheet")
    args = ap.parse_args()

    cuda = torch.cuda.is_available()
    dev, dtype = ("cuda", torch.float16) if cuda else ("cpu", torch.float32)
    enc = SharedEncoder(args.model, device=dev, dtype=dtype)

    rows, stats = [], []
    for path in collect(args.images, args.max_images):
        rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        x = enc.preprocess(torch.from_numpy(rgb).permute(2, 0, 1)[None], width=args.width)
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = enc(x)
        if cuda:
            torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t0)

        h, w = out.grid
        H, W = x.shape[-2:]
        feats = out.last[0].float().flatten(1).T  # (h*w, C)
        pca = (pca_rgb(feats).reshape(h, w, 3).cpu().numpy() * 255).astype(np.uint8)
        pca = cv2.resize(pca, (W, H), interpolation=cv2.INTER_NEAREST)
        orig = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)

        pw = args.panel_width
        ph = round(pw * H / W)
        row = np.hstack([cv2.resize(orig, (pw, ph), interpolation=cv2.INTER_AREA),
                         cv2.resize(pca, (pw, ph), interpolation=cv2.INTER_AREA)])
        rows.append(row)
        stats.append({"file": os.path.basename(path), "input_hw": [H, W], "grid_hw": [h, w], "ms": round(ms, 1)})
        print(json.dumps(stats[-1]))

    sheet = np.vstack(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    info = {"model": args.model, "device": dev, "dtype": str(dtype), "frames": stats,
            "mean_ms": round(float(np.mean([s["ms"] for s in stats])), 1)}
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"wrote {args.out}  mean {info['mean_ms']} ms/frame on {dev}")


if __name__ == "__main__":
    main()
