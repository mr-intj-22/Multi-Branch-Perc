"""Benchmark the shared frozen encoder (pure PyTorch): latency and memory per frame and per clip.

Usage:  python tools/bench_encoder.py [--models dinov3_vits16 dinov3_vits16plus] [--width 1280] [--height 720]
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mbp.encoder import SharedEncoder  # noqa: E402


def bench(enc, B, H, W, runs=20, warm=5):
    x = torch.randn(B, 3, H, W, device=enc.device, dtype=enc.dtype)
    for _ in range(warm):
        enc(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(runs):
        out = enc(x)
    torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - t0) / runs
    return ms, torch.cuda.max_memory_allocated() / 1e9, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["dinov3_vits16", "dinov3_vits16plus"])
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--clip", type=int, default=5, help="frames per clip (LVMT TQP chunk)")
    args = ap.parse_args()
    rows = []
    for name in args.models:
        enc = SharedEncoder(name)
        H, W = (args.height // 16) * 16, (args.width // 16) * 16
        for B in (1, args.clip):
            ms, mem, out = bench(enc, B, H, W)
            rows.append({
                "model": name, **enc.describe(), "input_hw": [H, W], "batch_frames": B,
                "grid_hw": list(out.grid), "level_shapes": [list(l.shape) for l in out.levels],
                "ms_per_call": round(ms, 1), "ms_per_frame": round(ms / B, 1), "fps": round(1000 * B / ms, 1),
                "peak_gpu_mem_gb": round(mem, 2),
            })
            print(json.dumps(rows[-1]))
        del enc
        torch.cuda.empty_cache()
    info = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "results": rows}
    os.makedirs("out", exist_ok=True)
    with open("out/bench_encoder.json", "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
