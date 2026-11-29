"""Train the instance segmenter (frozen DINOv3 + trainable ViT-Adapter + masked query decoder) on COCO.

Classes: person, bicycle, car, motorcycle, bus, truck. Evaluation: COCO-style mask AP on val2017.

Usage (Colab, repo root):
  python tools/train_instance.py --coco /content/coco --out /content/drive/MyDrive/multi_branch_perc/inst_v2
  python tools/train_instance.py ... --resume auto            # continue from <out>/last.pt
  python tools/train_instance.py ... --eval-only <ckpt> --eval-images 0   # full val
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mbp.instance.criterion import SetCriterion  # noqa: E402
from mbp.instance.data import CLASSES, CocoInstances, collate  # noqa: E402
from mbp.instance.evaluate import MaskAP  # noqa: E402
from mbp.instance.model import InstanceSegmenter, instance_inference  # noqa: E402


@torch.no_grad()
def evaluate(model, loader, dev, max_batches=None):
    model.eval()
    ap = MaskAP(CLASSES)
    t_model, n = 0.0, 0
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            outs = model(batch["image"].to(dev))
        logits, masks = outs[-1]
        torch.cuda.synchronize()
        t_model += time.perf_counter() - t0
        n += len(batch["image"])
        S = batch["image"].shape[-1]
        for b, t in enumerate(batch["targets"]):
            lab, sc, bm = instance_inference(logits[b], masks[b], (S, S))
            ap.add(lab, sc, bm, t["labels"].to(dev), t["masks"].to(dev).bool(),
                   t["crowd_labels"].to(dev), t["crowd_masks"].to(dev).bool())
    model.train()
    res = ap.summarize()
    res["model_ms_per_image"] = round(1000 * t_model / max(n, 1), 1)
    res["images"] = n
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--queries", type=int, default=150)
    ap.add_argument("--o2m-queries", type=int, default=150)
    ap.add_argument("--o2m-k", type=int, default=4)
    ap.add_argument("--layers", type=int, default=9)
    ap.add_argument("--points", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--eval-images", type=int, default=500, help="0 = all val images")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--init-adapter", default=None, help="checkpoint with an 'adapter' state dict to start from")
    ap.add_argument("--resume", default=None, help="checkpoint path, or 'auto' for <out>/last.pt")
    ap.add_argument("--eval-only", default=None)
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)

    val = CocoInstances(os.path.join(args.coco, "annotations", "instances_val2017.json"),
                        os.path.join(args.coco, "val2017"), args.size, train=False)
    n_val = len(val) if args.eval_images == 0 else min(args.eval_images, len(val))
    va = DataLoader(Subset(val, range(n_val)), batch_size=8, num_workers=args.workers, collate_fn=collate)

    model = InstanceSegmenter(len(CLASSES), queries=args.queries, o2m_queries=args.o2m_queries,
                              layers=args.layers, device=dev).to(dev)
    print(f"trainable params {sum(p.numel() for p in model.trainable()) / 1e6:.2f} M, "
          f"frozen encoder {sum(p.numel() for p in model.enc.parameters()) / 1e6:.2f} M", flush=True)

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location=dev)
        model.load_state_dict(ck["model"], strict=False)
        res = evaluate(model, va, dev)
        print(json.dumps({"step": ck.get("step"), "val": res}), flush=True)
        return

    train = CocoInstances(os.path.join(args.coco, "annotations", "instances_train2017.json"),
                          os.path.join(args.coco, "train2017"), args.size, train=True)
    print(f"train images {len(train)}, val images {len(val)} (eval on {n_val}), classes {CLASSES}", flush=True)
    print("train instances", train.class_counts(), flush=True)
    tr = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate,
                    drop_last=True, persistent_workers=True, pin_memory=True)

    crit = SetCriterion(len(CLASSES), match_points=args.points, loss_points=args.points, o2m_k=args.o2m_k)
    params = model.trainable()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)

    def lr_at(s):
        if s < args.warmup:
            return (s + 1) / args.warmup
        t = (s - args.warmup) / max(1, args.steps - args.warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler("cuda")
    step = 0
    resume = os.path.join(args.out, "last.pt") if args.resume == "auto" else args.resume
    if resume and os.path.exists(resume):
        ck = torch.load(resume, map_location=dev)
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        step = ck["step"]
        print(f"resumed from {resume} at step {step}", flush=True)
    elif args.init_adapter:
        sd = torch.load(args.init_adapter, map_location=dev)["adapter"]
        print("init adapter from", args.init_adapter, model.adapter.load_state_dict(sd), flush=True)

    def save(path, full=True):
        sd = {k: v for k, v in model.state_dict().items() if not k.startswith("enc.")}
        ck = {"model": sd, "step": step, "classes": CLASSES, "args": vars(args)}
        if full:  # optimizer state triples the size; only last.pt needs it (for --resume)
            ck.update(opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict())
        torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)

    log = open(os.path.join(args.out, "train_log.jsonl"), "a")
    model.train()
    it = iter(tr)
    t0, t_data, t_step = time.time(), 0.0, 0.0
    while step < args.steps:
        td = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            it = iter(tr)
            batch = next(it)
        t_data += time.perf_counter() - td
        ts = time.perf_counter()
        o2m_w = 1.0 - 0.75 * step / args.steps  # ProgLoss-style: dense o2m help early, o2o dominates late
        with torch.autocast("cuda", dtype=torch.float16):
            outs = model(batch["image"].to(dev, non_blocking=True), with_o2m=args.o2m_queries > 0)
        targets = crit.prepare(batch["targets"], dev)
        loss, parts = crit(outs, targets, args.queries, o2m_w)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        torch.cuda.synchronize()
        t_step += time.perf_counter() - ts
        if step % args.log_every == 0:
            rec = {"step": step, "loss": round(loss.item(), 3), **{k: round(v, 4) for k, v in parts.items()},
                   "gnorm": round(float(gn), 2), "lr": round(sched.get_last_lr()[0], 7), "o2m_w": round(o2m_w, 3),
                   "s_step": round(t_step / args.log_every, 3), "s_data": round(t_data / args.log_every, 3),
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "min": round((time.time() - t0) / 60, 1)}
            t_data = t_step = 0.0
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % args.save_every == 0:
            save(os.path.join(args.out, "last.pt"))
        if step % args.eval_every == 0 or step == args.steps:
            res = evaluate(model, va, dev)
            rec = {"step": step, "val": res}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            save(os.path.join(args.out, f"ckpt_{step:06d}.pt"), full=False)
    save(os.path.join(args.out, "last.pt"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
