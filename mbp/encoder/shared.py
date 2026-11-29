"""Shared frozen encoder: one DINOv3 forward per frame, features for every branch.

Every branch gets the same `EncoderOutput`:
- `levels`: list of feature maps (B, C, h, w) from the tapped blocks, each LayerNorm-ed with the
  encoder's final norm (LVMT style). Default taps for a 12-block ViT: blocks 3, 6, 9, 12 (1-based).
- `last`: final normed patch features (B, C, h, w) (= the last tap when it is the last block).
- `cls`, `registers`: the prefix tokens of the last layer.

The encoder is frozen: no gradients, eval mode forever, parameters with requires_grad=False.
Branches train on top of it independently.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dinov3_vit import IMAGENET_MEAN, IMAGENET_STD, load_dinov3


@dataclass
class EncoderOutput:
    levels: List[torch.Tensor]   # each (B, C, h, w)
    last: torch.Tensor           # (B, C, h, w)
    cls: torch.Tensor            # (B, C)
    registers: torch.Tensor      # (B, R, C)
    grid: Tuple[int, int]        # (h, w)
    stride: int                  # pixels per token (16)


class SharedEncoder(nn.Module):
    def __init__(self, name: str = "dinov3_vits16", taps: Optional[Sequence[int]] = None,
                 device: str = "cuda", dtype: torch.dtype = torch.float16, cache_dir: Optional[str] = None):
        super().__init__()
        self.vit = load_dinov3(name, device=device, dtype=dtype, cache_dir=cache_dir)
        depth = self.vit.cfg.depth
        # 0-based block indices; default = evenly spaced, ending at the last block
        self.taps = list(taps) if taps is not None else [depth // 4 - 1, depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]
        assert all(0 <= t < depth for t in self.taps), self.taps
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.name, self.device, self.dtype = name, device, dtype
        self.dim = self.vit.cfg.dim
        self.stride = self.vit.patch
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):  # stays frozen in eval mode
        return super().train(False)

    # ---------- preprocessing ----------
    def input_size(self, h: int, w: int, width: int) -> Tuple[int, int]:
        """Target (H, W) for an image of size (h, w) scaled to `width`, aspect kept, multiples of the stride."""
        s = self.stride
        H = round(h * width / w)
        return (H // s) * s, (width // s) * s

    def preprocess(self, images: torch.Tensor, width: int = 1280) -> torch.Tensor:
        """images: uint8 (B, 3, h, w) RGB or (B, h, w, 3) -> normalised (B, 3, H, W) in the model dtype."""
        if images.shape[-1] == 3 and images.shape[1] != 3:
            images = images.permute(0, 3, 1, 2)
        x = images.to(self.device, torch.float32) / 255.0
        H, W = self.input_size(x.shape[-2], x.shape[-1], width)
        if (H, W) != tuple(x.shape[-2:]):
            x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False, antialias=True)
        return ((x - self.mean) / self.std).to(self.dtype)

    # ---------- forward ----------
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> EncoderOutput:
        """x: preprocessed (B, 3, H, W) from `preprocess`. A clip of T frames is just B = T."""
        last_tokens, tapped = self.vit(x, taps=self.taps)
        h, w = x.shape[-2] // self.stride, x.shape[-1] // self.stride
        p = self.vit.num_prefix
        levels = [self._to_map(self.vit.norm(t)[:, p:], h, w) for t in tapped]
        return EncoderOutput(
            levels=levels,
            last=self._to_map(last_tokens[:, p:], h, w),
            cls=last_tokens[:, 0],
            registers=last_tokens[:, 1:p],
            grid=(h, w),
            stride=self.stride,
        )

    @staticmethod
    def _to_map(tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
        B, N, C = tokens.shape
        return tokens.transpose(1, 2).reshape(B, C, h, w)

    def describe(self) -> dict:
        c = self.vit.cfg
        return {
            "name": self.name, "dim": c.dim, "depth": c.depth, "heads": c.num_heads,
            "mlp": ("swiglu" if c.swiglu else "gelu") + f"-{c.mlp_hidden}", "registers": c.num_reg,
            "taps_1based": [t + 1 for t in self.taps], "params_m": round(sum(p.numel() for p in self.vit.parameters()) / 1e6, 1),
        }
