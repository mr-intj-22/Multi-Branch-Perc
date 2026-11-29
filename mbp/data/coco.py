"""COCO 2017 instance masks for the objects branch, keeping only images with our five classes.

Source: COCO 2017 (annotations_trainval2017.zip + train2017 / val2017 images), from cocodataset.org.
Class mapping (branch 1L):
- car -> car, bus -> bus, truck -> truck, bicycle -> cyclist
- person -> pedestrian. COCO's 'person' also covers people riding bikes, so riders count as pedestrians.
Crowd annotations (iscrowd=1) are skipped. Images with no kept annotation are dropped.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from .nuimages import CLASSES, CLASS_ID

COCO_TO_CLASS = {"car": "car", "bus": "bus", "truck": "truck", "bicycle": "cyclist", "person": "pedestrian"}


def polygon_mask(polygons: List[List[float]], h: int, w: int) -> np.ndarray:
    """Rasterise COCO polygons (list of [x1, y1, x2, y2, ...]) into a uint8 (H, W) mask."""
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    for poly in polygons:
        if len(poly) >= 6:
            draw.polygon([(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)], fill=1)
    return np.asarray(canvas, dtype=np.uint8)


class CocoObjects(Dataset):
    """One item = one image that has at least one kept object. Keys: image, masks, labels, boxes."""

    def __init__(self, ann_file: str, img_dir: str, min_area: float = 16.0):
        with open(ann_file) as f:
            d = json.load(f)
        cat_class = {c["id"]: CLASS_ID[COCO_TO_CLASS[c["name"]]] for c in d["categories"]
                     if c["name"] in COCO_TO_CLASS}
        images = {im["id"]: im for im in d["images"]}
        per_image = {}
        for a in d["annotations"]:
            if a.get("iscrowd") or a["category_id"] not in cat_class or a["area"] < min_area:
                continue
            if not isinstance(a["segmentation"], list):  # RLE segmentation: only crowds use it, skipped above
                continue
            per_image.setdefault(a["image_id"], []).append(a)
        self.img_dir = Path(img_dir)
        self.cat_class = cat_class
        self.items = [(images[i], anns) for i, anns in per_image.items()]

    def __len__(self) -> int:
        return len(self.items)

    def class_counts(self) -> dict:
        counts = {c: 0 for c in CLASSES}
        for _, anns in self.items:
            for a in anns:
                counts[CLASSES[self.cat_class[a["category_id"]]]] += 1
        return counts

    def __getitem__(self, i: int) -> dict:
        im, anns = self.items[i]
        img = np.asarray(Image.open(self.img_dir / im["file_name"]).convert("RGB"))
        h, w = img.shape[:2]
        masks, labels, boxes = [], [], []
        for a in anns:
            masks.append(polygon_mask(a["segmentation"], h, w))
            labels.append(self.cat_class[a["category_id"]])
            x, y, bw, bh = a["bbox"]
            boxes.append([x, y, x + bw, y + bh])
        return {
            "image": torch.from_numpy(np.array(img)).permute(2, 0, 1).contiguous(),
            "masks": torch.from_numpy(np.stack(masks)),
            "labels": torch.tensor(labels, dtype=torch.long),
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "image_id": im["id"],
        }
