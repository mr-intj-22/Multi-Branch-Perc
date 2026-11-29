"""COCO-style mask AP in plain PyTorch / NumPy (follows pycocotools' COCOeval logic for segm).

Per class and per image: detections sorted by score (max 100 per image and class), greedy matching at each
IoU threshold 0.50:0.05:0.95. Crowd ground truth never counts as a miss; a detection matched to crowd (IoU =
intersection / detection area) is ignored. Ground truth outside the area range is ignored; unmatched
detections outside the area range are ignored. Precision is interpolated at 101 recall points.
Checked against pycocotools in tools/test_instance_eval.py (pycocotools is only the test reference).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

IOU_THRS = np.linspace(0.5, 0.95, 10)
REC_THRS = np.linspace(0.0, 1.0, 101)
AREAS = {"all": (0, 1e10), "small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, 1e10)}


class MaskAP:
    def __init__(self, classes: List[str], max_dets: int = 100):
        self.classes, self.max_dets = classes, max_dets
        # per (class, area): list of (scores, matched (T, D) bool, ignored (T, D) bool), and #gt
        self.records = {(c, a): [] for c in range(len(classes)) for a in AREAS}
        self.npos = {(c, a): 0 for c in range(len(classes)) for a in AREAS}

    @torch.no_grad()
    def add(self, labels, scores, masks, gt_labels, gt_masks, crowd_labels=None, crowd_masks=None):
        """One image. masks / gt_masks / crowd_masks: (N, H, W) bool or {0,1} tensors on the same device."""
        dev = masks.device
        if crowd_labels is None:
            crowd_labels = torch.zeros(0, dtype=torch.long, device=dev)
            crowd_masks = torch.zeros((0, *masks.shape[-2:]), dtype=torch.bool, device=dev)
        for c in range(len(self.classes)):
            d = (labels == c).nonzero().flatten()
            d = d[scores[d].argsort(descending=True)][: self.max_dets]
            g = (gt_labels == c).nonzero().flatten()
            cr = (crowd_labels == c).nonzero().flatten()
            # float32: exact pixel counts (float16 cannot count above 2048, which skews large objects)
            dm = masks[d].flatten(1).float()
            gm = gt_masks[g].flatten(1).float()
            cm = crowd_masks[cr].flatten(1).float()
            d_area = dm.sum(1).float()
            g_area = gm.sum(1).float()
            iou = torch.zeros((len(d), len(g)), device=dev)
            if len(d) and len(g):
                inter = (dm @ gm.T).float()
                iou = inter / (d_area[:, None] + g_area[None] - inter).clamp_min(1)
            ciou = torch.zeros((len(d), len(cr)), device=dev)
            if len(d) and len(cr):
                ciou = (dm @ cm.T).float() / d_area[:, None].clamp_min(1)
            iou, ciou = iou.cpu().numpy(), ciou.cpu().numpy()
            sc = scores[d].float().cpu().numpy()
            d_area, g_area = d_area.cpu().numpy(), g_area.cpu().numpy()
            # One gt list as in COCO: regular objects then crowd regions (crowd: always ignored, reusable).
            all_iou = np.concatenate([iou, ciou], 1)
            is_crowd = np.r_[np.zeros(len(g), bool), np.ones(len(cr), bool)]
            for a, (lo, hi) in AREAS.items():
                g_ign = np.r_[(g_area < lo) | (g_area > hi), np.ones(len(cr), bool)]
                self.npos[(c, a)] += int((~g_ign).sum())
                if len(d) == 0:
                    continue
                order = np.argsort(g_ign, kind="stable")  # COCO sorts gt: non-ignored first
                iou_s, g_ign_s, crowd_s = all_iou[:, order], g_ign[order], is_crowd[order]
                T, D, G = len(IOU_THRS), len(d), len(order)
                matched = np.zeros((T, D), bool)
                ignored = np.zeros((T, D), bool)
                for ti, thr in enumerate(IOU_THRS):
                    taken = np.zeros(G, bool)
                    for di in range(D):
                        best, m = min(thr, 1 - 1e-10), -1
                        for gi in range(G):
                            if taken[gi] and not crowd_s[gi]:
                                continue
                            if m > -1 and not g_ign_s[m] and g_ign_s[gi]:
                                break
                            if iou_s[di, gi] < best:
                                continue
                            best, m = iou_s[di, gi], gi
                        if m > -1:
                            taken[m] = True
                            matched[ti, di] = not g_ign_s[m]
                            ignored[ti, di] = g_ign_s[m]
                    out = (d_area < lo) | (d_area > hi)
                    ignored[ti] |= (~matched[ti]) & (~ignored[ti]) & out
                self.records[(c, a)].append((sc, matched, ignored))

    def summarize(self) -> Dict:
        res = {"per_class": {}}
        ap = np.full((len(IOU_THRS), len(self.classes), len(AREAS)), -1.0)
        for ci in range(len(self.classes)):
            for ai, a in enumerate(AREAS):
                recs, npos = self.records[(ci, a)], self.npos[(ci, a)]
                if npos == 0:
                    continue
                if not recs:
                    ap[:, ci, ai] = 0.0
                    continue
                sc = np.concatenate([r[0] for r in recs])
                mt = np.concatenate([r[1] for r in recs], 1)
                ig = np.concatenate([r[2] for r in recs], 1)
                o = np.argsort(-sc, kind="mergesort")
                mt, ig = mt[:, o], ig[:, o]
                for ti in range(len(IOU_THRS)):
                    tp = np.cumsum(mt[ti] & ~ig[ti])
                    fp = np.cumsum(~mt[ti] & ~ig[ti])
                    rc = tp / npos
                    pr = tp / np.maximum(tp + fp, np.spacing(1))
                    for i in range(len(pr) - 1, 0, -1):
                        pr[i - 1] = max(pr[i - 1], pr[i])
                    inds = np.searchsorted(rc, REC_THRS, side="left")
                    q = np.array([pr[i] if i < len(pr) else 0.0 for i in inds])
                    ap[ti, ci, ai] = q.mean()

        def mean(x):
            x = x[x > -1]
            return float(x.mean()) if x.size else -1.0

        r4 = lambda v: round(100 * v, 2)
        res["AP"] = r4(mean(ap[:, :, 0]))
        res["AP50"] = r4(mean(ap[0, :, 0]))
        res["AP75"] = r4(mean(ap[5, :, 0]))
        res["APs"], res["APm"], res["APl"] = (r4(mean(ap[:, :, i])) for i in (1, 2, 3))
        for ci, c in enumerate(self.classes):
            res["per_class"][c] = {"AP": r4(mean(ap[:, ci, 0])), "AP50": r4(mean(ap[0, ci, 0]))}
        return res
