"""COCO 2017 instance masks for the objects branch (plain Python + PyTorch).

Classes (COCO native names, clean labels): person, bicycle, car, motorcycle, bus, truck.
A "rider" is not a COCO class; it can be derived later from a person overlapping a bicycle / motorcycle.

Each item is one image letterboxed to a square canvas of `size` px. Polygons are transformed and rasterised
directly at the output size (no full-resolution rasterise + resize), which keeps the CPU loader fast.
Crowd regions (iscrowd=1, RLE) are returned separately so evaluation can ignore detections on them,
as COCO's evaluation does. Training ignores them.

Training augmentation: random scale (default 0.5-1.6 x the letterbox scale, then random crop / placement),
horizontal flip, brightness / contrast / saturation jitter. Scaling up helps small objects.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from mbp.data.rle import decode_rle

CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]


class CocoInstances(Dataset):
    def __init__(self, ann_file: str, img_dir: str, size: int = 640, train: bool = False,
                 classes: Sequence[str] = CLASSES, scale_range: Tuple[float, float] = (0.5, 1.6),
                 min_area: float = 4.0, seed: Optional[int] = None):
        with open(ann_file) as f:
            d = json.load(f)
        self.classes = list(classes)
        self.cat_class = {c["id"]: self.classes.index(c["name"]) for c in d["categories"] if c["name"] in self.classes}
        images = {im["id"]: im for im in d["images"]}
        per_image: Dict[int, list] = {}
        crowd: Dict[int, list] = {}
        for a in d["annotations"]:
            if a["category_id"] not in self.cat_class:
                continue
            if a.get("iscrowd"):
                crowd.setdefault(a["image_id"], []).append(a)
            elif isinstance(a["segmentation"], list) and a["area"] > 0:
                per_image.setdefault(a["image_id"], []).append(a)
        self.items = [(images[i], per_image[i], crowd.get(i, [])) for i in sorted(per_image)]
        self.img_dir = Path(img_dir)
        self.size, self.train, self.scale_range, self.min_area = size, train, scale_range, min_area
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.items)

    def class_counts(self) -> Dict[str, int]:
        counts = {c: 0 for c in self.classes}
        for _, anns, _ in self.items:
            for a in anns:
                counts[self.classes[self.cat_class[a["category_id"]]]] += 1
        return counts

    def __getitem__(self, i: int) -> dict:
        im, anns, crowds = self.items[i]
        rng = self.rng if self.train else random.Random(0)
        S = self.size
        img = Image.open(self.img_dir / im["file_name"]).convert("RGB")
        w, h = img.size
        s = S / max(h, w)
        if self.train:
            s *= rng.uniform(*self.scale_range)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        sx, sy = nw / w, nh / h
        if self.train:
            ox = rng.randint(min(0, S - nw), max(0, S - nw))
            oy = rng.randint(min(0, S - nh), max(0, S - nh))
            flip = rng.random() < 0.5
        else:
            ox = oy = 0
            flip = False
        img = img.resize((nw, nh), Image.BILINEAR)
        if flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        canvas = Image.new("RGB", (S, S), (0, 0, 0))
        canvas.paste(img, (ox, oy))
        arr = np.asarray(canvas, dtype=np.uint8)
        if self.train:
            arr = self._jitter(arr, rng)

        def tx(poly):
            xs = np.asarray(poly[0::2], np.float32) * sx
            ys = np.asarray(poly[1::2], np.float32) * sy
            if flip:
                xs = nw - xs
            return list(zip((xs + ox).tolist(), (ys + oy).tolist()))

        masks, labels = [], []
        for a in anns:
            m = Image.new("L", (S, S), 0)
            dr = ImageDraw.Draw(m)
            for poly in a["segmentation"]:
                if len(poly) >= 6:
                    dr.polygon(tx(poly), fill=1)
            m = np.asarray(m, dtype=np.uint8)
            if m.sum() >= self.min_area:
                masks.append(m)
                labels.append(self.cat_class[a["category_id"]])

        crowd_masks, crowd_labels = [], []
        if not self.train:
            for a in crowds:
                seg = a["segmentation"]
                full = decode_rle(seg["counts"], seg["size"])
                m = np.asarray(Image.fromarray(full).resize((nw, nh), Image.NEAREST))
                c = np.zeros((S, S), np.uint8)
                c[:nh, :nw] = m[: S, : S]
                crowd_masks.append(c)
                crowd_labels.append(self.cat_class[a["category_id"]])

        def stack(ms):
            return torch.from_numpy(np.stack(ms)) if ms else torch.zeros((0, S, S), dtype=torch.uint8)

        return {
            "image": torch.from_numpy(arr).permute(2, 0, 1).contiguous(),
            "masks": stack(masks),
            "labels": torch.tensor(labels, dtype=torch.long),
            "crowd_masks": stack(crowd_masks),
            "crowd_labels": torch.tensor(crowd_labels, dtype=torch.long),
            "image_id": im["id"],
            "valid_hw": (min(S, nh + oy), min(S, nw + ox)),
        }

    @staticmethod
    def _jitter(arr: np.ndarray, rng: random.Random) -> np.ndarray:
        f = arr.astype(np.float32)
        b, c, s = rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2)
        gray = f.mean(-1, keepdims=True)
        f = gray + (f - gray) * s          # saturation
        f = (f - f.mean()) * c + f.mean()  # contrast
        f = f * b                          # brightness
        return np.clip(f, 0, 255).astype(np.uint8)


def collate(batch: List[dict]) -> dict:
    return {"image": torch.stack([b["image"] for b in batch]),
            "targets": [{k: v for k, v in b.items() if k != "image"} for b in batch]}
