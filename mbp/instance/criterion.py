"""Set-prediction losses for the instance decoder (plain PyTorch + scipy's Hungarian solver).

- One-to-one (o2o): Hungarian matching per image and per decoder layer (deep supervision), costs
  2 x class + 5 x point BCE + 5 x point Dice (Mask2Former), computed on P uniformly sampled points.
- One-to-many (o2m, training only): a separate query group matched to the ground truth repeated k times,
  so several queries learn each object; it shares all weights and is dropped at inference (H-DETR / the
  dense-to-sparse "foreground alignment" idea of YOLO27). Its weight decays over training (ProgLoss idea).
- Mask losses on importance-sampled points against FULL-RESOLUTION ground truth (no grid downsampling,
  so small objects never become empty targets).
- Small-target-aware weight (STAL idea): matched instances get weight min(2, (4096 / area_px) ** 0.25) >= 1
  on their mask and class losses (area at the 640 px training size; 1 for objects >= 64 x 64 px).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def point_sample(x: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """x (N, H, W), pts (N, P, 2) in [0, 1] (x, y) -> (N, P), bilinear."""
    return F.grid_sample(x[:, None].float(), 2 * pts[:, None] - 1, align_corners=False)[:, 0, 0]


def uncertain_points(logits: torch.Tensor, n: int, oversample: int = 3, importance: float = 0.75) -> torch.Tensor:
    """Mask2Former point selection: logits (N, H, W) -> points (N, n, 2)."""
    N = logits.shape[0]
    cand = torch.rand(N, n * oversample, 2, device=logits.device)
    unc = -point_sample(logits, cand).abs()
    k = int(importance * n)
    idx = unc.topk(k, dim=1).indices
    pts = torch.gather(cand, 1, idx[..., None].expand(-1, -1, 2))
    return torch.cat([pts, torch.rand(N, n - k, 2, device=logits.device)], 1)


def dice_loss(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    p = p.sigmoid()
    return 1 - (2 * (p * t).sum(-1) + 1) / (p.sum(-1) + t.sum(-1) + 1)


@torch.no_grad()
def hungarian(logits, masks, labels, gt, n_points: int, w_cls=2.0, w_bce=5.0, w_dice=5.0, rep: int = 1):
    """logits (Q, C+1), masks (Q, h, w), labels (K,), gt (K, H, W) float -> (q_idx, k_idx).
    With rep > 1 the ground truth is repeated rep times; k_idx then indexes the repeated list (use % K)."""
    pts = torch.rand(1, n_points, 2, device=masks.device)
    pm = point_sample(masks, pts.expand(masks.shape[0], -1, -1))  # (Q, P)
    tm = point_sample(gt, pts.expand(gt.shape[0], -1, -1))        # (K, P)
    if rep > 1:
        tm, labels = tm.repeat(rep, 1), labels.repeat(rep)
    c_cls = -logits.float().softmax(-1)[:, labels]
    pos = F.binary_cross_entropy_with_logits(pm, torch.ones_like(pm), reduction="none")
    neg = F.binary_cross_entropy_with_logits(pm, torch.zeros_like(pm), reduction="none")
    c_bce = (pos @ tm.T + neg @ (1 - tm).T) / n_points
    ps = pm.sigmoid()
    c_dice = 1 - (2 * ps @ tm.T + 1) / (ps.sum(1)[:, None] + tm.sum(1)[None] + 1)
    cost = w_cls * c_cls + w_bce * c_bce + w_dice * c_dice
    r, c = linear_sum_assignment(cost.float().cpu().numpy())
    return torch.as_tensor(r, device=masks.device), torch.as_tensor(c, device=masks.device)


class SetCriterion:
    def __init__(self, num_classes: int, eos_weight: float = 0.1, w_cls: float = 2.0, w_bce: float = 5.0,
                 w_dice: float = 5.0, match_points: int = 4096, loss_points: int = 4096, o2m_k: int = 4,
                 small_ref_area: float = 4096.0, small_max_w: float = 2.0):
        self.C, self.eos = num_classes, eos_weight
        self.w = (w_cls, w_bce, w_dice)
        self.match_points, self.loss_points, self.k = match_points, loss_points, o2m_k
        self.small_ref, self.small_max = small_ref_area, small_max_w

    def _single(self, logits, masks, targets, repeat: int) -> Dict[str, torch.Tensor]:
        """Loss for one decoder output (one query group). logits (B, Q, C+1), masks (B, Q, h, w)."""
        B, Q, _ = logits.shape
        dev = logits.device
        cls_t = torch.full((B, Q), self.C, dtype=torch.long, device=dev)
        cls_w = torch.ones((B, Q), device=dev)
        pm_all, gt_all, w_all = [], [], []
        for b, t in enumerate(targets):
            K = len(t["labels"])
            if K == 0:
                continue
            labels, gt, area = t["labels"], t["masks_f"], t["area"]
            rep = max(1, min(repeat, Q // K)) if repeat > 1 else 1
            qi, ki = hungarian(logits[b], masks[b], labels, gt, self.match_points, *self.w, rep=rep)
            ki = ki % K
            sw = (self.small_ref / area[ki].clamp_min(1)).pow(0.25).clamp(1, self.small_max)
            cls_t[b, qi] = labels[ki]
            cls_w[b, qi] = sw
            pm_all.append(masks[b, qi])
            gt_all.append(gt[ki])
            w_all.append(sw)
        ce_w = torch.ones(self.C + 1, device=dev)
        ce_w[-1] = self.eos
        ce = F.cross_entropy(logits.float().transpose(1, 2), cls_t, weight=ce_w, reduction="none")
        l_cls = (ce * cls_w).sum() / (ce_w[cls_t] * cls_w).sum()
        if pm_all:
            pm, gt, sw = torch.cat(pm_all), torch.cat(gt_all), torch.cat(w_all)
            with torch.no_grad():
                pts = uncertain_points(pm.float(), self.loss_points)
            pl = point_sample(pm, pts)
            tl = point_sample(gt, pts)
            l_bce = (F.binary_cross_entropy_with_logits(pl, tl, reduction="none").mean(1) * sw).sum() / sw.sum()
            l_dice = (dice_loss(pl, tl) * sw).sum() / sw.sum()
        else:
            l_bce = l_dice = masks.sum() * 0.0
        return {"cls": l_cls, "bce": l_bce, "dice": l_dice}

    def prepare(self, targets: List[dict], dev) -> List[dict]:
        out = []
        for t in targets:
            m = t["masks"].to(dev, non_blocking=True)
            out.append({"labels": t["labels"].to(dev), "masks_f": m.float(), "area": m.flatten(1).sum(1).float()})
        return out

    def __call__(self, outs: List[Tuple[torch.Tensor, torch.Tensor]], targets: List[dict], nq: int,
                 o2m_weight: float = 0.0) -> Tuple[torch.Tensor, Dict[str, float]]:
        """outs: per decoder layer (logits, masks) with both query groups concatenated (o2o first, nq queries)."""
        wc, wb, wd = self.w
        total, logs = 0.0, {}
        for li, (logits, masks) in enumerate(outs):
            parts = self._single(logits[:, :nq], masks[:, :nq], targets, repeat=1)
            lt = wc * parts["cls"] + wb * parts["bce"] + wd * parts["dice"]
            if o2m_weight > 0 and logits.shape[1] > nq:
                p2 = self._single(logits[:, nq:], masks[:, nq:], targets, repeat=self.k)
                lt = lt + o2m_weight * (wc * p2["cls"] + wb * p2["bce"] + wd * p2["dice"])
                if li == len(outs) - 1:
                    logs.update({f"o2m_{k}": v.item() for k, v in p2.items()})
            total = total + lt
            if li == len(outs) - 1:
                logs.update({k: v.item() for k, v in parts.items()})
        return total, logs
