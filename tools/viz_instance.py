"""Sample sheet for one instance-segmentation checkpoint: COCO val (ground truth | prediction) and nuScenes
CAM_FRONT predictions. The same images every time, so sheets from different steps can be compared.

Usage (Colab, repo root; CPU so it can run next to a training job on the GPU):
  python tools/viz_instance.py --ckpt <out>/ckpt_002500.pt --coco /content/coco \
      --nuscenes /content/nuscenes/samples/CAM_FRONT --out /content/viz/step_002500.jpg --device cpu
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mbp.data.transforms import letterbox  # noqa: E402
from mbp.instance import CLASSES, CocoInstances, InstanceSegmenter, instance_inference  # noqa: E402

COL = [(230, 40, 40), (40, 200, 90), (66, 135, 245), (250, 150, 20), (245, 220, 40), (170, 80, 230)]  # RGB


def draw(img, masks, labels, scores=None, alpha=0.55):
    """Each pixel is tinted ONCE (constant alpha), with the colour of the top mask covering it.
    Predictions: higher score on top; ground truth: smaller object on top. Overlapping (duplicate)
    predictions therefore do not darken the overlay; their outlines are still drawn."""
    if scores is not None:
        order = np.argsort(scores) if len(masks) else []                 # low score first, best on top
    else:
        order = np.argsort([-int(m.sum()) for m in masks]) if len(masks) else []  # big first
    colour = np.zeros_like(img, dtype=np.float32)
    cover = np.zeros(img.shape[:2], bool)
    for k in order:
        m = masks[k].astype(bool)
        colour[m] = COL[int(labels[k])]
        cover |= m
    out = img.astype(np.float32).copy()
    out[cover] = (1 - alpha) * out[cover] + alpha * colour[cover]
    out = out.astype(np.uint8)
    for k in order:
        m = masks[k].astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, COL[int(labels[k])], 1)
        ys, xs = np.nonzero(m)
        if len(xs) and m.sum() > 80:
            txt = CLASSES[int(labels[k])] + (f" {scores[k]:.2f}" if scores is not None else "")
            x, y = int(xs.min()), max(10, int(ys.min()) - 2)
            cv2.putText(out, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(out, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def n_duplicates(masks, labels, scores, iou_thr=0.5):
    """Predictions that overlap a higher-scored prediction of the same class with IoU >= iou_thr."""
    if len(masks) < 2:
        return 0
    m = torch.from_numpy(masks.reshape(len(masks), -1)).float()
    inter = m @ m.T
    area = m.sum(1)
    iou = inter / (area[:, None] + area[None] - inter).clamp_min(1)
    same = torch.from_numpy(labels[:, None] == labels[None, :])
    better = torch.from_numpy(scores[None, :] > scores[:, None])
    return int(((iou >= iou_thr) & same & better).any(1).sum())


def bar(w, text, h=22, bg=30, fg=255):
    b = np.full((h, w, 3), bg, np.uint8)
    cv2.putText(b, text, (6, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (fg,) * 3, 1, cv2.LINE_AA)
    return b


def legend(w, thr, title):
    b = np.full((26, w, 3), 255, np.uint8)
    x = 8
    for c, name in enumerate(CLASSES):
        cv2.rectangle(b, (x, 7), (x + 14, 19), COL[c], -1)
        cv2.putText(b, name, (x + 18, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        x += 28 + 8 * len(name)
    cv2.putText(b, f"{title} | score > {thr}", (x + 10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--coco", required=True)
    ap.add_argument("--nuscenes", default=None, help="folder of nuScenes CAM_FRONT jpgs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--panel", type=int, default=400, help="panel width in px")
    ap.add_argument("--coco-images", type=int, default=3)
    ap.add_argument("--nusc-images", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(2)
    dev = args.device

    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck.get("args", {})
    model = InstanceSegmenter(len(CLASSES), queries=a.get("queries", 150), o2m_queries=a.get("o2m_queries", 150),
                              layers=a.get("layers", 9), device=dev).to(dev).eval()
    model.load_state_dict(ck["model"], strict=False)
    step = ck.get("step", "?")
    S, pw = args.size, args.panel

    @torch.no_grad()
    def infer(img):
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].to(dev)
        if dev == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                logits, masks = model(x)[-1]
        else:
            logits, masks = model(x)[-1]
        lab, sc, bm = instance_inference(logits[0], masks[0], (S, S))
        keep = sc > args.thr
        return bm[keep].cpu().numpy(), lab[keep].cpu().numpy(), sc[keep].cpu().numpy()

    def fit(img, h_valid, w_valid):
        img = img[:h_valid, :w_valid]
        return cv2.resize(img, (pw, round(pw * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)

    rows = []
    val = CocoInstances(os.path.join(args.coco, "annotations", "instances_val2017.json"),
                        os.path.join(args.coco, "val2017"), S, train=False)
    picked = []
    for i, (im, anns, _) in enumerate(val.items):  # fixed picks: a vehicle + a person, not too crowded
        labs = {val.cat_class[x["category_id"]] for x in anns}
        if 0 in labs and labs & {1, 2, 3, 4, 5} and len(anns) <= 12 and len(labs) >= 2:
            picked.append(i)
        if len(picked) == args.coco_images:
            break
    for i in picked:
        it = val[i]
        img = it["image"].permute(1, 2, 0).numpy()
        h, w = it["valid_hw"]
        pm, pl, ps = infer(img)
        gt = draw(img, it["masks"].numpy(), it["labels"].numpy())
        pr = draw(img, pm, pl, ps)
        gt, pr = fit(gt, h, w), fit(pr, h, w)
        rows.append(np.vstack([np.hstack([bar(pw, f"COCO val {it['image_id']}: ground truth ({len(it['labels'])})"),
                                          bar(pw, f"prediction ({len(pl)}, {n_duplicates(pm, pl, ps)} duplicates)")]),
                               np.hstack([gt, pr])]))
    if args.nuscenes:
        paths = sorted(glob.glob(os.path.join(args.nuscenes, "*.jpg")))
        idx = np.linspace(0, len(paths) - 1, 6).round().astype(int)[:: max(1, 6 // args.nusc_images)][: args.nusc_images]
        for p in [paths[i] for i in idx]:
            rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            img, _, _, _ = letterbox(rgb, np.zeros((0, *rgb.shape[:2]), np.uint8), np.zeros((0, 4), np.float32),
                                     np.zeros(0, np.int64), S, False)
            h, w = round(rgb.shape[0] * S / rgb.shape[1]), S
            pm, pl, ps = infer(img)
            rows.append(np.vstack([np.hstack([bar(pw, os.path.basename(p)[:44]),
                                              bar(pw, f"prediction ({len(pl)}, {n_duplicates(pm, pl, ps)} duplicates)")]),
                                   np.hstack([fit(img, h, w), fit(draw(img, pm, pl, ps), h, w)])]))
    sheet = np.vstack([legend(2 * pw, args.thr, f"step {step}")] + rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
    print("wrote", args.out, sheet.shape, os.path.getsize(args.out), "bytes")


if __name__ == "__main__":
    main()
