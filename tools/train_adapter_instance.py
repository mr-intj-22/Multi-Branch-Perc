"""Train the ViT-Adapter + instance head on COCO (car, bus, truck, pedestrian, cyclist).

The DINOv3 encoder is frozen (FP16). The adapter and the query-based instance head are trained.
Inputs are letterboxed to a square (aspect ratio kept, padded) with flip / scale / placement / colour augmentation.
Evaluation: per-class mask precision and recall at IoU 0.5 on val images (greedy, by score), plus mean IoU of matches.

Usage (Colab, from the repo root):
  python tools/train_adapter_instance.py --coco /content/coco --out /content/ckpt --steps 4000
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mbp.encoder import SharedEncoder  # noqa: E402
from mbp.adapter import ViTAdapter, InstanceHead  # noqa: E402
from mbp.adapter.instance_head import instance_loss, predict  # noqa: E402
from mbp.data import CocoObjects, CLASSES  # noqa: E402
from mbp.data.transforms import letterbox  # noqa: E402

NC = len(CLASSES)


class InstanceSet(Dataset):
    def __init__(self, base, size: int, train: bool):
        self.base, self.size, self.train = base, size, train

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        it = self.base[i]
        img, m, b, l = letterbox(it["image"].permute(1, 2, 0).numpy(), it["masks"].numpy(),
                                 it["boxes"].numpy(), it["labels"].numpy(), self.size, self.train)
        return {"image": torch.from_numpy(img).permute(2, 0, 1).contiguous(),
                "masks": torch.from_numpy(m), "labels": torch.from_numpy(l).long(),
                "boxes": torch.from_numpy(b)}


def collate(batch):
    return {"image": torch.stack([b["image"] for b in batch]),
            "targets": [{"labels": b["labels"], "masks": b["masks"]} for b in batch]}


def to_grid(targets, g: int, dev):
    """Full-size masks -> binary masks at the head's grid (area downsampling, threshold 0.5)."""
    out = []
    for t in targets:
        m = t["masks"].float()
        if len(m):
            m = (F.interpolate(m[:, None], size=(g, g), mode="area")[:, 0] > 0.5).float()
        else:
            m = torch.zeros(0, g, g)
        out.append({"labels": t["labels"].to(dev), "masks": m.to(dev)})
    return out


def build(args, dev):
    enc = SharedEncoder("dinov3_vits16", device=dev, dtype=torch.float16)
    ad = ViTAdapter(dim=384, num_blocks=4).to(dev)
    head = InstanceHead(dim=384, num_queries=args.queries, num_classes=NC, layers=args.layers,
                        grid=args.size // 8).to(dev)
    return enc, ad, head


def run_model(enc, ad, head, images, args, dev):
    x = enc.preprocess(images.to(dev), width=args.size)  # square input, no resize
    with torch.no_grad():
        out = enc(x)
    with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
        feats = ad(x, out)
        logits, masks = head(feats)
    return logits.float(), masks.float()


@torch.no_grad()
def evaluate(enc, ad, head, loader, args, dev):
    ad.eval()
    head.eval()
    tp, fp, fn = np.zeros(NC), np.zeros(NC), np.zeros(NC)
    matched_iou = []
    for batch in loader:
        logits, masks = run_model(enc, ad, head, batch["image"], args, dev)
        preds = predict(logits, masks, 0.5, out_size=(args.size, args.size))
        for (lab, sc, pm), t in zip(preds, batch["targets"]):
            gm = t["masks"].to(dev).bool()
            gl = t["labels"].to(dev)
            for c in range(NC):
                idx = (lab == c).nonzero().flatten()
                idx = idx[sc[idx].argsort(descending=True)].tolist()
                gc = (gl == c).nonzero().flatten().tolist()
                used = set()
                for i in idx:
                    best, bj = 0.0, -1
                    for j in gc:
                        if j in used:
                            continue
                        inter = (pm[i] & gm[j]).sum().item()
                        union = (pm[i] | gm[j]).sum().item()
                        iou = inter / max(union, 1)
                        if iou > best:
                            best, bj = iou, j
                    if best >= 0.5:
                        tp[c] += 1
                        used.add(bj)
                        matched_iou.append(best)
                    else:
                        fp[c] += 1
                fn[c] += len(gc) - len(used)
    ad.train()
    head.train()
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / np.maximum(tp + fn, 1)
    return {
        "precision": {CLASSES[c]: round(float(prec[c]), 4) for c in range(NC)},
        "recall": {CLASSES[c]: round(float(rec[c]), 4) for c in range(NC)},
        "mean_matched_iou": round(float(np.mean(matched_iou)), 4) if matched_iou else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-images", type=int, default=1000)
    ap.add_argument("--resume", default="", help="checkpoint .pt to continue from (adapter + head weights, step)")
    args = ap.parse_args()
    assert args.size % 32 == 0, "size must be a multiple of 32 (stride 32 level)"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    train_base = CocoObjects(os.path.join(args.coco, "annotations", "instances_train2017.json"),
                             os.path.join(args.coco, "train2017"))
    val_base = CocoObjects(os.path.join(args.coco, "annotations", "instances_val2017.json"),
                           os.path.join(args.coco, "val2017"))
    tr = DataLoader(InstanceSet(train_base, args.size, True), batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, collate_fn=collate, drop_last=True,
                    persistent_workers=args.workers > 0)
    va = DataLoader(Subset(InstanceSet(val_base, args.size, False), range(min(args.eval_images, len(val_base)))),
                    batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=collate)

    # Class weights: inverse square root of instance frequency, scaled to mean 1 over the object classes.
    counts = train_base.class_counts()
    freq = np.array([counts[c] for c in CLASSES], dtype=np.float64)
    w = freq ** -0.5
    w = w / w.mean()
    obj_weights = torch.tensor(w, dtype=torch.float32)
    print('class weights', {c: round(float(x), 3) for c, x in zip(CLASSES, w)}, flush=True)

    enc, ad, head = build(args, dev)
    params = [p for p in list(ad.parameters()) + list(head.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    warm = 200

    def lr_at(s):
        return min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler(dev, enabled=(dev == "cuda"))
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "train_log.jsonl"), "a")
    print(f"device {dev}, train images {len(train_base)}, val images {len(val_base)}", flush=True)

    step, t0 = 0, time.time()
    if args.resume:
        ck = torch.load(args.resume, map_location=dev)
        ad.load_state_dict(ck["adapter"])
        head.load_state_dict(ck["head"])
        step = ck["step"]
        for _ in range(step):
            sched.step()  # keep the learning-rate schedule where it stopped
        print(f"resumed from {args.resume} at step {step}", flush=True)
    ad.train()
    head.train()
    it = iter(tr)
    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(tr)
            batch = next(it)
        logits, masks = run_model(enc, ad, head, batch["image"], args, dev)
        targets = to_grid(batch["targets"], args.size // 8, dev)
        loss, parts = instance_loss(logits, masks, targets, NC, obj_weights=obj_weights)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 0.1)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        if step % 50 == 0:
            rec = {"step": step, "loss": round(loss.item(), 4), **{k: round(v, 4) for k, v in parts.items()},
                   "lr": sched.get_last_lr()[0], "min": round((time.time() - t0) / 60, 1)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            res = evaluate(enc, ad, head, va, args, dev)
            rec = {"step": step, "val": res}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            torch.save({"adapter": ad.state_dict(), "head": head.state_dict(), "step": step,
                        "classes": CLASSES, "args": vars(args)},
                       os.path.join(args.out, f"ckpt_{step:06d}.pt"))
    log.close()
    # Freeze the adapter after this run: save it alone so later branches load it with requires_grad=False.
    for q in ad.parameters():
        q.requires_grad_(False)
    torch.save({"adapter": ad.state_dict(), "step": step, "dim": 384, "num_blocks": 4},
               os.path.join(args.out, "adapter_frozen.pt"))
    print("saved frozen adapter to", os.path.join(args.out, "adapter_frozen.pt"), flush=True)


if __name__ == "__main__":
    main()
