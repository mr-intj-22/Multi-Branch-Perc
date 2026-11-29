"""Run a frozen DINOv3 ViT on images and visualise its patch features.

Stage 0 of the multi-branch perception project: prove the shared encoder runs on a T4
and look at what it produces. No branches yet.

Weights come from timm's mirrors (not gated, no Hugging Face login needed). They are still
under the DINOv3 License from Meta, same as the gated facebook/dinov3-* repos.

Output per image: original | PCA of patch features (3 components -> RGB), saved side by side,
plus a JSON with token grid, latency and memory.

Usage:
    python dinov3_demo.py --images img1.png img2.png --out-dir out \
        [--model vit_small_patch16_dinov3.lvd1689m] [--width 1280 --height 720]
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import timm
import torch


def load(path, w, h, patch, mean, std):
    bgr = cv2.imread(path)
    assert bgr is not None, f"cannot read {path}"
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # resize so both sides are multiples of the patch size
    w, h = (w // patch) * patch, (h // patch) * patch
    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    x = (rgb.astype(np.float32) / 255.0 - mean) / std
    return rgb, torch.from_numpy(x.transpose(2, 0, 1))[None]


def pca_rgb(feats, gh, gw):
    """feats: (N, C) patch features -> (gh, gw, 3) uint8 via 3-component PCA."""
    f = feats - feats.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(f, q=3, center=False)
    p = f @ v[:, :3]
    lo, hi = torch.quantile(p, 0.01, dim=0), torch.quantile(p, 0.99, dim=0)
    p = ((p - lo) / (hi - lo)).clamp(0, 1)
    return (p.reshape(gh, gw, 3).cpu().numpy() * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--model", default="vit_small_patch16_dinov3.lvd1689m")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--runs", type=int, default=20, help="timed forward passes per image")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    dev = "cuda"
    model = timm.create_model(args.model, pretrained=True, dynamic_img_size=True).to(dev).half().eval()
    patch = model.patch_embed.patch_size[0]
    n_prefix = model.num_prefix_tokens  # CLS + register tokens
    n_params = sum(p.numel() for p in model.parameters())
    mean = np.array(model.pretrained_cfg["mean"], np.float32)
    std = np.array(model.pretrained_cfg["std"], np.float32)

    results = []
    for path in args.images:
        rgb, x = load(path, args.width, args.height, patch, mean, std)
        x = x.to(dev, torch.float16)
        gh, gw = x.shape[-2] // patch, x.shape[-1] // patch

        with torch.no_grad():
            for _ in range(5):  # warm-up
                model.forward_features(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(args.runs):
                tokens = model.forward_features(x)
            torch.cuda.synchronize()
            ms = 1000 * (time.perf_counter() - t0) / args.runs

        tokens = tokens[0].float()  # (prefix + patches, C)
        patches = tokens[n_prefix:]
        assert patches.shape[0] == gh * gw, (patches.shape, gh, gw)

        pca = pca_rgb(patches, gh, gw)
        pca_up = cv2.resize(pca, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        side = np.hstack([rgb, pca_up])
        name = os.path.splitext(os.path.basename(path))[0]
        out_img = os.path.join(args.out_dir, f"{name}_dinov3_pca.jpg")
        cv2.imwrite(out_img, cv2.cvtColor(side, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])

        results.append({
            "image": path,
            "input_size_wh": [int(x.shape[-1]), int(x.shape[-2])],
            "patch_grid_hw": [gh, gw],
            "patch_tokens": gh * gw,
            "prefix_tokens": n_prefix,
            "feature_dim": int(tokens.shape[-1]),
            "forward_ms_fp16": round(ms, 1),
            "fps": round(1000 / ms, 1),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "output": out_img,
        })

    summary = {
        "model": args.model,
        "params_m": round(n_params / 1e6, 1),
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "results": results,
    }
    print(json.dumps(summary, indent=2))
    with open(os.path.join(args.out_dir, "dinov3_demo_stats.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
