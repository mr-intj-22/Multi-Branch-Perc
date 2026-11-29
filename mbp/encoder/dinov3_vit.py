"""DINOv3 ViT in plain PyTorch (no timm), loading the timm-format DINOv3 checkpoints.

Architecture (matches timm's `vit_*_patch16_dinov3` / Eva with rope_type='dinov3'):
- 16 x 16 patch embedding (Conv2d), no absolute position embedding
- tokens: [CLS, 4 register tokens, H*W patches]
- pre-norm blocks: x + gamma_1 * Attn(LN(x)),  x + gamma_2 * MLP(LN(x))   (LayerNorm eps 1e-5, LayerScale)
- attention: fused qkv (bias only in *_qkvb variants), RoPE on patch tokens only (not on CLS / registers),
  2D axial RoPE with "rotate-half" layout, base (temperature) 100, coords 0.5-centred and mapped to [-1, 1]
- MLP: GELU (S, B, L) or SwiGLU (S+, H+), detected from the checkpoint
- final LayerNorm

Weights: timm's Hugging Face mirrors `timm/vit_*_patch16_dinov3.lvd1689m` (not gated). They are under
Meta's DINOv3 License. The checkpoint is read with a tiny built-in safetensors reader (no extra package).
"""
from __future__ import annotations

import json
import math
import os
import struct
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# name -> (Hugging Face repo, num_heads). Width / depth / MLP type are read from the checkpoint.
MODELS: Dict[str, Tuple[str, int]] = {
    "dinov3_vits16": ("timm/vit_small_patch16_dinov3.lvd1689m", 6),
    "dinov3_vits16plus": ("timm/vit_small_plus_patch16_dinov3.lvd1689m", 6),
    "dinov3_vitb16": ("timm/vit_base_patch16_dinov3.lvd1689m", 12),
    "dinov3_vitl16": ("timm/vit_large_patch16_dinov3.lvd1689m", 16),
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------------------
# RoPE (DINOv3 flavour)
# --------------------------------------------------------------------------------------
class DINOv3RoPE(nn.Module):
    """2D axial rotary embedding as in DINOv3 / timm RotaryEmbeddingDinoV3 (eval mode, no coord augs)."""

    def __init__(self, head_dim: int, base: float = 100.0):
        super().__init__()
        assert head_dim % 4 == 0
        self.head_dim = head_dim
        self.base = base
        self.register_buffer("periods", self._periods(), persistent=False)  # always float32
        self._cache: Dict[Tuple[int, int, torch.device], torch.Tensor] = {}

    def _periods(self, device="cpu") -> torch.Tensor:
        n = self.head_dim // 4
        exponents = 2.0 * torch.arange(n, dtype=torch.float32) / (self.head_dim // 2)
        return (self.base ** exponents).to(device)

    def _apply(self, fn, *args, **kwargs):
        # model.half() would round the periods to fp16; recompute them in float32 instead (as timm does)
        out = super()._apply(fn, *args, **kwargs)
        if self.periods.dtype != torch.float32:
            self.periods = self._periods(self.periods.device)
        self._cache.clear()
        return out

    def forward(self, h: int, w: int) -> torch.Tensor:
        """Return (h*w, 2*head_dim) = [sin | cos], float32."""
        key = (h, w, self.periods.device)
        if key not in self._cache:
            ys = (torch.arange(0.5, h, dtype=torch.float32) / h)
            xs = (torch.arange(0.5, w, dtype=torch.float32) / w)
            grid = torch.stack(torch.meshgrid(ys, xs, indexing="ij"), dim=-1)  # (h, w, 2)
            coords = (2.0 * grid - 1.0).reshape(-1, 2).to(self.periods.device)  # (hw, 2) in [-1, 1]
            angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]  # (hw, 2, n)
            angles = angles.flatten(1)  # (hw, head_dim // 2): [y freqs, x freqs]
            sin, cos = angles.sin(), angles.cos()
            emb = torch.cat([torch.cat([sin, sin], -1), torch.cat([cos, cos], -1)], -1)  # rotate-half layout
            self._cache[key] = emb
        return self._cache[key]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
    """x: (..., N, head_dim); emb: (N, 2*head_dim) float32. Math in float32, result in x.dtype."""
    sin, cos = emb.chunk(2, dim=-1)
    return (x * cos + _rotate_half(x) * sin).to(x.dtype)


# --------------------------------------------------------------------------------------
# Transformer block
# --------------------------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool, num_prefix: int):
        super().__init__()
        self.num_heads = num_heads
        self.num_prefix = num_prefix
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:  # timm layout: separate q / v bias, k bias fixed to zero
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = self.v_bias = None
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        if self.q_bias is None:
            qkv = self.qkv(x)
        else:
            bias = torch.cat([self.q_bias, torch.zeros_like(self.q_bias), self.v_bias])
            qkv = F.linear(x, self.qkv.weight, bias)
        q, k, v = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        p = self.num_prefix
        q = torch.cat([q[:, :, :p], apply_rope(q[:, :, p:], rope)], dim=2).type_as(v)
        k = torch.cat([k[:, :, :p], apply_rope(k[:, :, p:], rope)], dim=2).type_as(v)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1_g = nn.Linear(dim, hidden)
        self.fc1_x = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.silu(self.fc1_g(x)) * self.fc1_x(x))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_hidden, swiglu, qkv_bias, num_prefix):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = Attention(dim, num_heads, qkv_bias, num_prefix)
        self.gamma_1 = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = SwiGLU(dim, mlp_hidden) if swiglu else Mlp(dim, mlp_hidden)
        self.gamma_2 = nn.Parameter(torch.ones(dim))

    def forward(self, x, rope):
        x = x + self.gamma_1 * self.attn(self.norm1(x), rope)
        x = x + self.gamma_2 * self.mlp(self.norm2(x))
        return x


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
@dataclass
class ViTConfig:
    dim: int
    depth: int
    num_heads: int
    mlp_hidden: int
    swiglu: bool
    qkv_bias: bool
    num_reg: int = 4
    patch: int = 16


class DINOv3ViT(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.cfg = cfg
        self.patch = cfg.patch
        self.num_prefix = 1 + cfg.num_reg
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, cfg.dim, cfg.patch, cfg.patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        self.reg_token = nn.Parameter(torch.zeros(1, cfg.num_reg, cfg.dim))
        self.rope = DINOv3RoPE(cfg.dim // cfg.num_heads)
        self.blocks = nn.ModuleList(
            [Block(cfg.dim, cfg.num_heads, cfg.mlp_hidden, cfg.swiglu, cfg.qkv_bias, self.num_prefix)
             for _ in range(cfg.depth)]
        )
        self.norm = nn.LayerNorm(cfg.dim, eps=1e-5)

    def embed(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """x: (B, 3, H, W) normalised, H and W multiples of 16 -> tokens (B, 5 + h*w, dim)."""
        B, _, H, W = x.shape
        assert H % self.patch == 0 and W % self.patch == 0, f"input {H}x{W} not a multiple of {self.patch}"
        h, w = H // self.patch, W // self.patch
        t = self.patch_embed.proj(x).flatten(2).transpose(1, 2)  # (B, h*w, dim)
        t = torch.cat([self.cls_token.expand(B, -1, -1), self.reg_token.expand(B, -1, -1), t], dim=1)
        return t, h, w

    def forward(self, x: torch.Tensor, taps: Optional[Sequence[int]] = None):
        """Returns the final normed tokens (B, 5 + h*w, dim), and if `taps` is given also the raw
        (un-normed) outputs of those blocks (0-based indices), as a list in the same order."""
        t, h, w = self.embed(x)
        rope = self.rope(h, w)
        want = set(taps or [])
        tapped: Dict[int, torch.Tensor] = {}
        for i, blk in enumerate(self.blocks):
            t = blk(t, rope)
            if i in want:
                tapped[i] = t
        out = self.norm(t)
        if taps is None:
            return out
        return out, [tapped[i] for i in taps]


# --------------------------------------------------------------------------------------
# Weights: download + minimal safetensors reader
# --------------------------------------------------------------------------------------
_ST_DTYPES = {
    "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "F64": torch.float64, "I64": torch.int64, "I32": torch.int32,
}


def read_safetensors(path: str) -> Dict[str, torch.Tensor]:
    """Minimal reader for the safetensors format: 8-byte little-endian header size, JSON header, raw data."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = bytearray(f.read())
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        t = torch.frombuffer(data, dtype=_ST_DTYPES[info["dtype"]], count=(end - start) // _ST_DTYPES[info["dtype"]].itemsize,
                             offset=start) if end > start else torch.empty(0, dtype=_ST_DTYPES[info["dtype"]])
        out[name] = t.reshape(info["shape"]).clone()
    return out


def download(name: str, cache_dir: Optional[str] = None) -> str:
    repo, _ = MODELS[name]
    cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "mbp")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, repo.replace("/", "__") + ".safetensors")
    if not os.path.exists(path):
        url = f"https://huggingface.co/{repo}/resolve/main/model.safetensors"
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


def config_from_state_dict(sd: Dict[str, torch.Tensor], num_heads: int) -> ViTConfig:
    dim = sd["cls_token"].shape[-1]
    depth = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    swiglu = "blocks.0.mlp.fc1_g.weight" in sd
    hidden = sd["blocks.0.mlp.fc1_g.weight" if swiglu else "blocks.0.mlp.fc1.weight"].shape[0]
    qkv_bias = "blocks.0.attn.q_bias" in sd
    num_reg = sd["reg_token"].shape[1] if "reg_token" in sd else 0
    patch = sd["patch_embed.proj.weight"].shape[-1]
    return ViTConfig(dim, depth, num_heads, hidden, swiglu, qkv_bias, num_reg, patch)


def load_dinov3(name: str = "dinov3_vits16", device="cpu", dtype=torch.float32,
                cache_dir: Optional[str] = None) -> DINOv3ViT:
    """Build our DINOv3ViT and load the timm checkpoint (strict, except head / unused keys reported)."""
    path = download(name, cache_dir)
    sd = read_safetensors(path)
    cfg = config_from_state_dict(sd, MODELS[name][1])
    model = DINOv3ViT(cfg)
    own = model.state_dict()
    unused = [k for k in sd if k not in own]
    missing = [k for k in own if k not in sd]
    if missing:
        raise RuntimeError(f"checkpoint is missing keys: {missing[:10]}")
    model.load_state_dict({k: v for k, v in sd.items() if k in own}, strict=True)
    if unused:
        print(f"[load_dinov3] ignored {len(unused)} checkpoint keys: {unused[:5]}")
    return model.to(device=device, dtype=dtype).eval()
