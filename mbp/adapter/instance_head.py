"""Instance segmentation head: object queries over the ViT-Adapter features (plain PyTorch).

Like DETR / Mask2Former. Each query predicts one object: a class (or "no object") and a mask.
Masks are the dot product of the query's embedding with a per-pixel embedding map at stride 8.
Training matches predictions to ground-truth objects with the Hungarian algorithm
(scipy.optimize.linear_sum_assignment) and applies classification, BCE and Dice losses.

Input: the adapter's [p3, p4, p5]. p4 and p5 are resized to p3's grid and summed, so the memory
and the pixel embeddings come from all three scales. Assumes p3 is 64 x 64 (a 512 x 512 input).
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


class DecoderLayer(nn.Module):
    def __init__(self, d: int, heads: int = 8):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, q, mem, pos):
        x = self.n1(q)
        q = q + self.self_attn(x, x, x, need_weights=False)[0]
        x = self.n2(q)
        q = q + self.cross_attn(x, mem + pos, mem, need_weights=False)[0]
        return q + self.ffn(self.n3(q))


class InstanceHead(nn.Module):
    def __init__(self, dim: int = 384, d: int = 256, num_queries: int = 200, num_classes: int = 5,
                 layers: int = 6, grid: int = 64):
        super().__init__()
        self.num_classes, self.grid, self.d = num_classes, grid, d
        self.proj = nn.Linear(dim, d)  # memory tokens
        self.pos = nn.Parameter(torch.randn(1, grid * grid, d) * 0.02)
        self.query = nn.Embedding(num_queries, d)
        self.layers = nn.ModuleList([DecoderLayer(d) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.cls = nn.Linear(d, num_classes + 1)  # last index = no object
        self.mask_embed = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.pixel = nn.Sequential(nn.Conv2d(dim, d, 3, padding=1), nn.GroupNorm(32, d), nn.GELU(),
                                   nn.Conv2d(d, d, 1))

    def forward(self, feats: Sequence[torch.Tensor]):
        p3 = feats[0]
        B, _, h, w = p3.shape
        assert h == self.grid and w == self.grid, (h, w, self.grid)
        fused = p3 + F.interpolate(feats[1], size=(h, w), mode="bilinear", align_corners=False) \
            + F.interpolate(feats[2], size=(h, w), mode="bilinear", align_corners=False)
        pix = self.pixel(fused)  # (B, d, h, w)
        mem = self.proj(fused.flatten(2).transpose(1, 2))  # (B, hw, d)
        q = self.query.weight[None].expand(B, -1, -1)
        for layer in self.layers:
            q = layer(q, mem, self.pos)
        q = self.norm(q)
        logits = self.cls(q)  # (B, N, C+1)
        emb = self.mask_embed(q)  # (B, N, d)
        masks = torch.einsum("bnd,bdhw->bnhw", emb, pix) / self.d ** 0.5  # (B, N, h, w) logits
        return logits, masks


# ---------------- loss ----------------

def dice_cost(pm: torch.Tensor, tm: torch.Tensor) -> torch.Tensor:
    """pm: (N, P) probabilities, tm: (K, P) binary targets -> (N, K) dice cost."""
    num = 2 * pm @ tm.T
    den = pm.sum(1)[:, None] + tm.sum(1)[None]
    return 1 - (num + 1) / (den + 1)


@torch.no_grad()
def match(logits: torch.Tensor, masks: torch.Tensor, labels: torch.Tensor, tgt: torch.Tensor):
    """logits (N, C+1), masks (N, h, w) logits, labels (K,), tgt (K, h, w) in {0, 1}.
    Returns (query_idx, target_idx) as LongTensors."""
    prob = logits.softmax(-1)[:, labels]  # (N, K)
    cost = -prob + dice_cost(masks.flatten(1).sigmoid(), tgt.flatten(1))
    r, c = linear_sum_assignment(cost.float().cpu().numpy())
    return torch.as_tensor(r, dtype=torch.long), torch.as_tensor(c, dtype=torch.long)


def dice_loss(pm: torch.Tensor, tm: torch.Tensor) -> torch.Tensor:
    """pm: (M, h, w) logits, tm: (M, h, w) binary -> mean Dice loss over the M pairs."""
    p = pm.flatten(1).sigmoid()
    t = tm.flatten(1)
    return (1 - (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)).mean()


def instance_loss(logits, masks, targets: List[dict], num_classes: int, eos_weight: float = 0.1,
                  w_cls: float = 2.0, w_bce: float = 5.0, w_dice: float = 5.0, obj_weights=None):
    """targets: per image dict with 'labels' (K,) long and 'masks' (K, h, w) float {0,1} at the mask grid."""
    B, N, _ = logits.shape
    cls_t = torch.full((B, N), num_classes, dtype=torch.long, device=logits.device)
    pm_all, tm_all = [], []
    for b, t in enumerate(targets):
        if len(t["labels"]) == 0:
            continue
        r, c = match(logits[b].float(), masks[b].float(), t["labels"], t["masks"])
        r, c = r.to(logits.device), c.to(logits.device)
        cls_t[b, r] = t["labels"][c]
        pm_all.append(masks[b, r].float())
        tm_all.append(t["masks"][c])
    cw = torch.ones(num_classes + 1, device=logits.device)
    if obj_weights is not None:
        cw[:num_classes] = obj_weights.to(logits.device)
    cw[-1] = eos_weight
    l_cls = F.cross_entropy(logits.float().transpose(1, 2), cls_t, weight=cw)
    if pm_all:
        pm, tm = torch.cat(pm_all), torch.cat(tm_all)
        l_bce = F.binary_cross_entropy_with_logits(pm, tm)
        l_dice = dice_loss(pm, tm)
    else:
        l_bce = l_dice = masks.sum() * 0.0
    total = w_cls * l_cls + w_bce * l_bce + w_dice * l_dice
    return total, {"cls": l_cls.item(), "bce": l_bce.item(), "dice": l_dice.item()}


@torch.no_grad()
def predict(logits: torch.Tensor, masks: torch.Tensor, score_thr: float = 0.5, out_size=None):
    """Per image: list of (labels, scores, binary masks). Background queries are dropped by score."""
    probs = logits.softmax(-1)
    results = []
    for b in range(logits.shape[0]):
        score, lab = probs[b, :, :-1].max(-1)
        keep = score > score_thr
        m = masks[b, keep]
        if out_size is not None:
            if m.shape[0]:
                m = F.interpolate(m[None].float(), size=out_size, mode="bilinear", align_corners=False)[0]
            else:
                m = m.new_zeros((0, *out_size))
        results.append((lab[keep], score[keep], m.sigmoid() > 0.5))
    return results
