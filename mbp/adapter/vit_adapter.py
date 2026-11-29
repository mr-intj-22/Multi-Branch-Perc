"""ViT-Adapter branch in plain PyTorch: adds fine spatial detail to the frozen DINOv3 features.

Follows ViT-Adapter (Chen et al., ICLR 2023), adapted to our shared encoder:
- SpatialPrior: a small CNN on the raw image, giving stride 8 / 16 / 32 maps with fine detail.
- Injector (one per tapped ViT block): ViT tokens read the spatial maps through deformable attention
  and add the detail back, scaled by a learned gate.
- Extractor (one per tapped ViT block): spatial tokens read the ViT tokens through deformable attention
  and pick up semantics, followed by an FFN.
- Output: three maps (stride 8, 16, 32) with spatial detail plus ViT semantics.

The ViT stays frozen (its taps come from SharedEncoder). Only this branch is trained.
Deformable attention is written with grid_sample (no custom CUDA op), so it runs on any device.
"""
from __future__ import annotations

import math
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_bn_relu(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def grid_centers(h: int, w: int, device, dtype) -> torch.Tensor:
    """Normalised (x, y) centres of an h x w grid, row-major, shape (h*w, 2) in [0, 1]."""
    ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) / h
    xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) / w
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], -1).reshape(-1, 2)


class SpatialPrior(nn.Module):
    """Image (B, 3, H, W) -> stride 8, 16, 32 maps with `dim` channels. H and W must be multiples of 16."""

    def __init__(self, dim: int = 384, base: int = 64):
        super().__init__()
        self.stem = nn.Sequential(_conv_bn_relu(3, base, 2), _conv_bn_relu(base, base, 2))  # 1/4
        self.c2 = nn.Sequential(_conv_bn_relu(base, 2 * base, 2), _conv_bn_relu(2 * base, 2 * base, 1))  # 1/8
        self.c3 = _conv_bn_relu(2 * base, 4 * base, 2)  # 1/16
        self.c4 = _conv_bn_relu(4 * base, 4 * base, 2)  # 1/32
        self.proj = nn.ModuleList([nn.Conv2d(c, dim, 1) for c in (2 * base, 4 * base, 4 * base)])
        self.norm = nn.ModuleList([nn.GroupNorm(32, dim) for _ in range(3)])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        c2 = self.c2(self.stem(x))
        c3 = self.c3(c2)
        c4 = self.c4(c3)
        return [n(p(f)) for p, n, f in zip(self.proj, self.norm, (c2, c3, c4))]


class MSDeformAttn(nn.Module):
    """Multi-scale deformable attention (pure PyTorch reference).

    Each query samples `points` locations per head and per level around its reference point,
    and mixes them with softmax-normalised weights. Offsets are predicted from the query.
    """

    def __init__(self, dim: int, levels: int, heads: int = 6, points: int = 4):
        super().__init__()
        assert dim % heads == 0
        self.dim, self.L, self.H, self.P = dim, levels, heads, points
        self.offsets = nn.Linear(dim, heads * levels * points * 2)
        self.weights = nn.Linear(dim, heads * levels * points)
        self.value = nn.Conv2d(dim, dim, 1)
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.offsets.weight)
        nn.init.zeros_(self.weights.weight)
        # Deformable DETR init: head h looks in direction theta_h, point p at radius (p + 1)
        theta = torch.arange(heads, dtype=torch.float32) * (2 * math.pi / heads)
        d = torch.stack([theta.cos(), theta.sin()], -1)
        d = d / d.abs().max(-1, keepdim=True)[0]
        d = d.view(heads, 1, 1, 2).repeat(1, levels, points, 1)
        for p in range(points):
            d[:, :, p, :] *= p + 1
        with torch.no_grad():
            self.offsets.bias.copy_(d.reshape(-1))

    def forward(self, q: torch.Tensor, ref: torch.Tensor, maps: Sequence[torch.Tensor]) -> torch.Tensor:
        """q: (B, Nq, C). ref: (B, Nq, L, 2) normalised (x, y). maps: L tensors (B, C, Hl, Wl)."""
        B, Nq, _ = q.shape
        Dh = self.dim // self.H
        off = self.offsets(q).view(B, Nq, self.H, self.L, self.P, 2)
        w = self.weights(q).view(B, Nq, self.H, self.L * self.P).softmax(-1)
        w = w.view(B, Nq, self.H, self.L, self.P)
        out = 0
        for l, m in enumerate(maps):
            Hl, Wl = m.shape[-2:]
            v = self.value(m).reshape(B * self.H, Dh, Hl, Wl)
            size = torch.tensor([Wl, Hl], device=q.device, dtype=q.dtype)  # offsets are in pixels
            loc = ref[:, :, l][:, :, None, None, :] + off[:, :, :, l] / size  # (B, Nq, H, P, 2)
            grid = (loc * 2 - 1).permute(0, 2, 1, 3, 4).reshape(B * self.H, Nq, self.P, 2)
            s = F.grid_sample(v, grid.to(v.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)
            wl = w[:, :, :, l].permute(0, 2, 1, 3).reshape(B * self.H, 1, Nq, self.P)
            out = out + (s * wl.to(s.dtype)).sum(-1)  # (B*H, Dh, Nq)
        out = out.view(B, self.H, Dh, Nq).permute(0, 3, 1, 2).reshape(B, Nq, self.dim)
        return self.out(out)


class Injector(nn.Module):
    """ViT tokens (query) read spatial detail (values): tokens += gamma * deform_attn(norm(tokens))."""

    def __init__(self, dim: int, levels: int = 3, heads: int = 6, points: int = 4, gamma_init: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = MSDeformAttn(dim, levels, heads, points)
        self.gamma = nn.Parameter(torch.full((dim,), gamma_init))

    def forward(self, tokens, ref, maps):
        return tokens + self.gamma * self.attn(self.norm(tokens), ref, maps)


class Extractor(nn.Module):
    """Spatial tokens (query) read ViT semantics (values): x += deform_attn(norm(x)); x += ffn(norm(x))."""

    def __init__(self, dim: int, heads: int = 6, points: int = 4):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.attn = MSDeformAttn(dim, 1, heads, points)
        self.norm_f = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, ref, vit_map):
        x = x + self.attn(self.norm_q(x), ref, [vit_map])
        return x + self.ffn(self.norm_f(x))


class InteractionBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 6, points: int = 4):
        super().__init__()
        self.inj = Injector(dim, 3, heads, points)
        self.ext = Extractor(dim, heads, points)


class ViTAdapter(nn.Module):
    """Spatial prior + one interaction block per tapped ViT block.

    forward(image, enc) -> [p3, p4, p5]: maps at stride 8, 16, 32 with `dim` channels.
    `image` is the normalised tensor given to the encoder; `enc` is its EncoderOutput.
    """

    def __init__(self, dim: int = 384, num_blocks: int = 4, heads: int = 6, points: int = 4, base: int = 64):
        super().__init__()
        self.spm = SpatialPrior(dim, base)
        self.blocks = nn.ModuleList([InteractionBlock(dim, heads, points) for _ in range(num_blocks)])
        self.out_norm = nn.ModuleList([nn.GroupNorm(32, dim) for _ in range(3)])

    def forward(self, image: torch.Tensor, enc) -> List[torch.Tensor]:
        assert len(enc.levels) == len(self.blocks), (len(enc.levels), len(self.blocks))
        B = image.shape[0]
        h, w = enc.grid
        maps = self.spm(image.float())  # strides 8, 16, 32
        sizes = [m.shape[-2:] for m in maps]
        counts = [m.shape[-2] * m.shape[-1] for m in maps]
        dev = image.device
        ref_inj = grid_centers(h, w, dev, torch.float32)[None, :, None, :].expand(B, -1, 3, -1)
        ref_sp = torch.cat([grid_centers(*s, dev, torch.float32) for s in sizes], 0)
        ref_sp = ref_sp[None, :, None, :].expand(B, -1, -1, -1)  # (B, Ns, 1, 2)

        T_map = None
        for blk, tap in zip(self.blocks, enc.levels):
            T = tap.float().flatten(2).transpose(1, 2)  # (B, N, C)
            T = blk.inj(T, ref_inj, maps)
            T_map = T.transpose(1, 2).reshape(B, -1, h, w)
            S = torch.cat([m.flatten(2).transpose(1, 2) for m in maps], 1)  # (B, Ns, C)
            S = blk.ext(S, ref_sp, T_map)
            maps = [t.transpose(1, 2).reshape(B, -1, *sz) for t, sz in zip(S.split(counts, 1), sizes)]

        p3 = maps[0] + F.interpolate(T_map, size=sizes[0], mode="bilinear", align_corners=False)
        p4 = maps[1] + T_map
        p5 = maps[2] + F.interpolate(T_map, size=sizes[2], mode="bilinear", align_corners=False)
        return [n(p) for n, p in zip(self.out_norm, (p3, p4, p5))]
