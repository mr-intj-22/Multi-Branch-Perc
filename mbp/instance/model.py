"""Instance segmentation on the frozen DINOv3 encoder + trainable ViT-Adapter (plain PyTorch).

    image -> SharedEncoder (DINOv3 ViT-S/16, frozen, FP16) -> taps 3/6/9/12
          -> ViTAdapter (trainable) -> p3 / p4 / p5 (stride 8 / 16 / 32) + its CNN stem (stride 4)
          -> PixelDecoder: FPN top-down p5 -> p4 -> p3 -> stem  => mask features at stride 4
          -> MaskedDecoder: object queries, masked cross-attention round-robin over 2 scales
             (p4 coarse / p3 fine), self-attention, FFN; class + mask prediction after every layer.

Design choices (see README Step 3): Mask2Former-style masked attention + deep supervision, NMS-free
one-to-one queries, plus a training-only one-to-many query group (H-DETR style hybrid matching) whose
self-attention is blocked from the one-to-one group, dual-scale decoding, stride-4 masks for small objects.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mbp.adapter import ViTAdapter
from mbp.encoder import SharedEncoder


def conv_gn(cin: int, cout: int, k: int = 3) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.GroupNorm(32, cout), nn.GELU())


def sine_pos(h: int, w: int, d: int, device, dtype) -> torch.Tensor:
    """2D sine positional encoding (DETR), (h*w, d)."""
    n = d // 4
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h * 2 * math.pi
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w * 2 * math.pi
    freq = 10000 ** (torch.arange(n, device=device, dtype=torch.float32) / n)
    py = ys[:, None] / freq
    px = xs[:, None] / freq
    py = torch.cat([py.sin(), py.cos()], -1)[:, None, :].expand(h, w, -1)
    px = torch.cat([px.sin(), px.cos()], -1)[None, :, :].expand(h, w, -1)
    return torch.cat([py, px], -1).reshape(h * w, d).to(dtype)


class PixelDecoder(nn.Module):
    def __init__(self, cin: int = 384, cstem: int = 64, d: int = 256):
        super().__init__()
        self.lat = nn.ModuleList([nn.Conv2d(cin, d, 1) for _ in range(3)])  # p5, p4, p3
        self.out = nn.ModuleList([conv_gn(d, d) for _ in range(3)])
        self.lat_stem = nn.Conv2d(cstem, d, 1)
        self.out_stem = conv_gn(d, d)
        self.mask_proj = nn.Conv2d(d, d, 1)

    def forward(self, p3, p4, p5, stem):
        up = lambda x, ref: F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        y5 = self.out[0](self.lat[0](p5))
        y4 = self.out[1](self.lat[1](p4) + up(y5, p4))
        y3 = self.out[2](self.lat[2](p3) + up(y4, p3))
        s4 = self.lat_stem(stem)
        y2 = self.out_stem(s4 + up(y3, s4))
        return self.mask_proj(y2), [y4, y3]  # mask features (stride 4); decoder memory: coarse, fine


class Attention(nn.Module):
    """Multi-head attention on scaled_dot_product_attention; bool mask True = may attend, broadcast over heads."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, q, k, v, mask: Optional[torch.Tensor] = None):
        B, Nq, D = q.shape
        sp = lambda x: x.view(B, -1, self.h, D // self.h).transpose(1, 2)
        out = F.scaled_dot_product_attention(sp(self.q(q)), sp(self.k(k)), sp(self.v(v)), attn_mask=mask)
        return self.o(out.transpose(1, 2).reshape(B, Nq, D))


class DecoderLayer(nn.Module):
    """Mask2Former order: masked cross-attention -> self-attention -> FFN, post-norm."""

    def __init__(self, d: int, heads: int, ffn: int):
        super().__init__()
        self.cross, self.self_attn = Attention(d, heads), Attention(d, heads)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, q, qpos, mem, mpos, cross_mask, self_mask):
        q = self.n1(q + self.cross(q + qpos, mem + mpos, mem, cross_mask))
        q = self.n2(q + self.self_attn(q + qpos, q + qpos, q, self_mask))
        return self.n3(q + self.ffn(q))


class MaskedDecoder(nn.Module):
    def __init__(self, num_classes: int, d: int = 256, queries: int = 150, o2m_queries: int = 150,
                 layers: int = 9, heads: int = 8, ffn: int = 1024, levels: int = 2):
        super().__init__()
        self.nq, self.nq_o2m, self.levels, self.d = queries, o2m_queries, levels, d
        self.query_feat = nn.Embedding(queries + o2m_queries, d)
        self.query_pos = nn.Embedding(queries + o2m_queries, d)
        self.level_embed = nn.Embedding(levels, d)
        self.layers = nn.ModuleList([DecoderLayer(d, heads, ffn) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.cls = nn.Linear(d, num_classes + 1)  # last = no object
        self.mask_embed = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def predict(self, q, mask_feat, attn_hw):
        x = self.norm(q)
        logits = self.cls(x)
        masks = torch.einsum("bqc,bchw->bqhw", self.mask_embed(x), mask_feat)
        with torch.no_grad():
            am = F.interpolate(masks.float(), size=attn_hw, mode="bilinear", align_corners=False)
            am = am.flatten(2).sigmoid() >= 0.5  # True = attend
            am[~am.any(-1)] = True               # empty mask -> attend everywhere
        return logits, masks, am[:, None]

    def forward(self, mask_feat, mems: List[torch.Tensor], with_o2m: bool = False):
        B = mask_feat.shape[0]
        nq = self.nq + (self.nq_o2m if with_o2m else 0)
        srcs, poss, sizes = [], [], []
        for i, m in enumerate(mems):
            h, w = m.shape[-2:]
            srcs.append(m.flatten(2).transpose(1, 2) + self.level_embed.weight[i])
            poss.append(sine_pos(h, w, self.d, m.device, m.dtype)[None])
            sizes.append((h, w))
        q = self.query_feat.weight[:nq][None].expand(B, -1, -1)
        qpos = self.query_pos.weight[:nq][None].expand(B, -1, -1)
        self_mask = None
        if with_o2m:  # the two query groups do not see each other (one-to-one stays independent)
            g = torch.zeros(nq, dtype=torch.long, device=q.device)
            g[self.nq:] = 1
            self_mask = (g[:, None] == g[None, :])[None, None]
        outs = []
        logits, masks, am = self.predict(q, mask_feat, sizes[0])
        outs.append((logits, masks))
        for i, layer in enumerate(self.layers):
            lvl = i % self.levels
            q = layer(q, qpos, srcs[lvl], poss[lvl], am, self_mask)
            logits, masks, am = self.predict(q, mask_feat, sizes[(i + 1) % self.levels])
            outs.append((logits, masks))
        return outs  # list of (logits (B, nq, C+1), masks (B, nq, H/4, W/4)); last = final prediction


class InstanceSegmenter(nn.Module):
    """Frozen SharedEncoder + trainable ViTAdapter + PixelDecoder + MaskedDecoder."""

    def __init__(self, num_classes: int, encoder: str = "dinov3_vits16", queries: int = 150,
                 o2m_queries: int = 150, layers: int = 9, d: int = 256, device: str = "cuda"):
        super().__init__()
        self.enc = SharedEncoder(encoder, device=device, dtype=torch.float16 if device == "cuda" else torch.float32)
        for p in self.enc.parameters():
            p.requires_grad_(False)
        self.adapter = ViTAdapter(dim=384, num_blocks=4)
        self._stem = None
        self.adapter.spm.stem.register_forward_hook(lambda m, i, o: setattr(self, "_stem", o))
        self.pixel = PixelDecoder(384, self.adapter.spm.stem[-1][0].out_channels, d)
        self.decoder = MaskedDecoder(num_classes, d, queries, o2m_queries, layers)
        self.num_classes = num_classes

    def trainable(self):
        return [p for n, p in self.named_parameters() if not n.startswith("enc.") and p.requires_grad]

    def forward(self, images_uint8: torch.Tensor, with_o2m: bool = False):
        """images_uint8: (B, 3, S, S) RGB uint8, S a multiple of 32."""
        x = self.enc.preprocess(images_uint8, width=images_uint8.shape[-1])
        with torch.no_grad():
            enc_out = self.enc(x)
        p3, p4, p5 = self.adapter(x, enc_out)
        mask_feat, mems = self.pixel(p3, p4, p5, self._stem)
        return self.decoder(mask_feat, mems, with_o2m)


@torch.no_grad()
def instance_inference(logits: torch.Tensor, masks: torch.Tensor, out_hw: Tuple[int, int], topk: int = 100):
    """NMS-free Mask2Former inference for one image. logits (Q, C+1), masks (Q, h, w).
    Returns labels (k,), scores (k,), binary masks (k, H, W) bool, top-k over all (query, class) pairs."""
    Q, C1 = logits.shape
    C = C1 - 1
    prob = logits.float().softmax(-1)[:, :C]
    scores, idx = prob.flatten().topk(min(topk, Q * C))
    labels, qi = idx % C, idx // C
    m = F.interpolate(masks[qi][None].float(), size=out_hw, mode="bilinear", align_corners=False)[0]
    binm = m > 0
    mask_score = (m.sigmoid() * binm).flatten(1).sum(1) / binm.flatten(1).sum(1).clamp_min(1)
    return labels, scores * mask_score, binm
