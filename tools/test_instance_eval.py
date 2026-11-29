"""Check mbp.instance.evaluate.MaskAP against pycocotools (used ONLY here, as a test reference).

Builds random scenes: ground-truth blobs (incl. small / large and crowd regions) and noisy, shifted,
duplicated and false-positive detections with random scores, then compares AP, AP50, AP75, APs/m/l.
Usage: python tools/test_instance_eval.py   (exit 0 = all within 0.1 AP)
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mbp.instance.evaluate import MaskAP  # noqa: E402


def blob(H, W, rng, r=None):
    r = r or rng.integers(3, 60)
    cy, cx = rng.integers(0, H), rng.integers(0, W)
    yy, xx = np.ogrid[:H, :W]
    return ((yy - cy) ** 2 / (r * rng.uniform(0.5, 1.5)) ** 2 + (xx - cx) ** 2 / r ** 2) <= 1


def main():
    from pycocotools import mask as mu
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    rng = np.random.default_rng(0)
    H = W = 160
    classes = ["a", "b", "c"]
    ours = MaskAP(classes)
    gts, dts, images = [], [], []
    aid = 1
    for img_id in range(1, 61):
        images.append({"id": img_id, "height": H, "width": W})
        g_lab, g_m, c_lab, c_m = [], [], [], []
        for _ in range(rng.integers(0, 8)):
            m = blob(H, W, rng)
            if m.sum() == 0:
                continue
            g_lab.append(int(rng.integers(0, 3)))
            g_m.append(m)
        if rng.random() < 0.2:
            m = blob(H, W, rng, r=40)
            c_lab.append(int(rng.integers(0, 3)))
            c_m.append(m)
        d_lab, d_sc, d_m = [], [], []
        for lab, m in zip(g_lab, g_m):
            for _ in range(rng.integers(0, 3)):  # 0..2 detections per object (misses, duplicates)
                sh = np.roll(m, (rng.integers(-4, 5), rng.integers(-4, 5)), (0, 1))
                d_lab.append(lab if rng.random() < 0.85 else int(rng.integers(0, 3)))
                d_sc.append(float(rng.random()))
                d_m.append(sh)
        for _ in range(rng.integers(0, 4)):  # false positives
            d_lab.append(int(rng.integers(0, 3)))
            d_sc.append(float(rng.random()))
            d_m.append(blob(H, W, rng))
        for lab, m in zip(c_lab, c_m):  # detections on crowd
            d_lab.append(lab)
            d_sc.append(float(rng.random()))
            d_m.append(m & blob(H, W, rng, r=50) | m)
        for lab, m, crowd in [(l, m, 0) for l, m in zip(g_lab, g_m)] + [(l, m, 1) for l, m in zip(c_lab, c_m)]:
            rle = mu.encode(np.asfortranarray(m.astype(np.uint8)))
            rle["counts"] = rle["counts"].decode()
            gts.append({"id": aid, "image_id": img_id, "category_id": lab + 1, "segmentation": rle,
                        "area": float(m.sum()), "iscrowd": crowd, "bbox": list(mu.toBbox(rle))})
            aid += 1
        for lab, s, m in zip(d_lab, d_sc, d_m):
            rle = mu.encode(np.asfortranarray(m.astype(np.uint8)))
            rle["counts"] = rle["counts"].decode()
            dts.append({"image_id": img_id, "category_id": lab + 1, "segmentation": rle, "score": s})
        t = lambda x, dt: torch.tensor(np.array(x), dtype=dt)
        z = lambda: torch.zeros((0, H, W), dtype=torch.bool)
        ours.add(t(d_lab, torch.long), t(d_sc, torch.float32), t(d_m, torch.bool) if d_m else z(),
                 t(g_lab, torch.long), t(g_m, torch.bool) if g_m else z(),
                 t(c_lab, torch.long), t(c_m, torch.bool) if c_m else z())

    coco = COCO()
    coco.dataset = {"images": images, "annotations": gts, "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)]}
    coco.createIndex()
    ev = COCOeval(coco, coco.loadRes(dts), "segm")
    ev.evaluate(); ev.accumulate(); ev.summarize()
    ref = dict(zip(["AP", "AP50", "AP75", "APs", "APm", "APl"], [round(100 * v, 2) for v in ev.stats[:6]]))
    mine = ours.summarize()
    ok = True
    for k, v in ref.items():
        diff = abs(mine[k] - v)
        ok &= diff <= 0.1
        print(f"{k:5s} pycocotools {v:6.2f}  ours {mine[k]:6.2f}  diff {diff:.2f}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
