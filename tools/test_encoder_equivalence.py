"""Check that our pure-PyTorch DINOv3 ViT matches timm's implementation.

timm is used here ONLY as a reference for testing; the project code does not import it.

Compares, for each model: final normed tokens and every block output, in float32 (tight tolerance)
and float16 (loose tolerance), on a random input and optionally a real image.

Usage:  python tools/test_encoder_equivalence.py [--models dinov3_vits16 dinov3_vits16plus] [--image path.jpg]
Exit code 0 = all checks passed.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mbp.encoder.dinov3_vit import MODELS, load_dinov3, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

TIMM_NAMES = {
    "dinov3_vits16": "vit_small_patch16_dinov3.lvd1689m",
    "dinov3_vits16plus": "vit_small_plus_patch16_dinov3.lvd1689m",
    "dinov3_vitb16": "vit_base_patch16_dinov3.lvd1689m",
    "dinov3_vitl16": "vit_large_patch16_dinov3.lvd1689m",
}


def image_input(path, H, W):
    import cv2
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (rgb - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1))[None]


def compare(name, x, dtype, tol, dev):
    import timm
    ref = timm.create_model(TIMM_NAMES[name], pretrained=True, dynamic_img_size=True).to(dev, dtype).eval()
    ours = load_dinov3(name, device=dev, dtype=dtype)
    x = x.to(dev, dtype)

    ref_blocks = []
    hooks = [b.register_forward_hook(lambda m, i, o: ref_blocks.append(o)) for b in ref.blocks]
    with torch.no_grad():
        ref_out = ref.forward_features(x)
        our_out, our_blocks = ours(x, taps=list(range(len(ours.blocks))))
    for h in hooks:
        h.remove()

    def rel(a, b):
        a, b = a.float(), b.float()
        return ((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()

    errs = {"final": rel(our_out, ref_out)}
    errs["worst_block"] = max(rel(o, r) for o, r in zip(our_blocks, ref_blocks))
    cos = torch.nn.functional.cosine_similarity(our_out.float().flatten(1), ref_out.float().flatten(1)).min().item()
    ok = errs["final"] < tol and errs["worst_block"] < tol and cos > 0.9999
    print(f"{name:20s} {str(dtype):14s} final rel.err {errs['final']:.2e}  worst block rel.err {errs['worst_block']:.2e}"
          f"  cosine {cos:.6f}  -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["dinov3_vits16", "dinov3_vits16plus"])
    ap.add_argument("--image", default=None)
    ap.add_argument("--size", nargs=2, type=int, default=[720, 1280], help="H W (multiples of 16)")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    H, W = args.size
    torch.manual_seed(0)
    inputs = {"random": torch.randn(1, 3, H, W)}
    if args.image:
        inputs["image"] = image_input(args.image, H, W)

    all_ok = True
    for name in args.models:
        for tag, x in inputs.items():
            print(f"--- {tag} input {H}x{W}")
            all_ok &= compare(name, x, torch.float32, 1e-4, dev)
            if dev == "cuda":
                all_ok &= compare(name, x, torch.float16, 2e-2, dev)
    print("ALL PASS" if all_ok else "SOME CHECKS FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
