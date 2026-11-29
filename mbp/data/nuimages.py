"""nuImages (v1.0-mini) instance masks for the objects branch, in plain Python + PyTorch.

Expected layout after extracting the archive (from nuscenes.org, needs an account):
  <root>/v1.0-mini/{category.json, sample_data.json, object_ann.json}
  <root>/samples/... (keyframe images)

Classes (branch 1L):  car, bus, truck, pedestrian, cyclist.
- car:        vehicle.car
- bus:        vehicle.bus.* (bendy and rigid)
- truck:      vehicle.truck
- pedestrian: human.pedestrian.* (all subclasses)
- cyclist:    vehicle.bicycle only (nuImages has no rider class, so the rider is not included)
Other categories are ignored.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .rle import decode_rle

CLASSES = ["car", "bus", "truck", "pedestrian", "cyclist"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}


def map_category(name: str) -> Optional[str]:
    if name == "vehicle.car":
        return "car"
    if name.startswith("vehicle.bus."):
        return "bus"
    if name == "vehicle.truck":
        return "truck"
    if name.startswith("human.pedestrian."):
        return "pedestrian"
    if name == "vehicle.bicycle":
        return "cyclist"
    return None


def _load_table(path: Path) -> list:
    with open(path) as f:
        return json.load(f)


class NuImagesMini(Dataset):
    """Keyframe images with instance masks for the five classes. One item = one image."""

    def __init__(self, root: str, version: str = "v1.0-mini", min_area: int = 16):
        self.root = Path(root)
        meta = self.root / version
        cats = _load_table(meta / "category.json")
        cat_class = {}
        for c in cats:
            cls = map_category(c["name"])
            if cls is not None:
                cat_class[c["token"]] = CLASS_ID[cls]

        sample_data = _load_table(meta / "sample_data.json")
        self.frames = [s for s in sample_data if s.get("is_key_frame", False)
                       and s["filename"].lower().endswith((".jpg", ".jpeg", ".png"))]

        self.anns: Dict[str, List[dict]] = {}
        for a in _load_table(meta / "object_ann.json"):
            if a["category_token"] not in cat_class or a.get("mask") is None:
                continue
            if (a["bbox"][2] - a["bbox"][0]) * (a["bbox"][3] - a["bbox"][1]) < min_area:
                continue
            self.anns.setdefault(a["sample_data_token"], []).append(
                {"label": cat_class[a["category_token"]], "bbox": a["bbox"], "mask": a["mask"]})

        keep = {f["token"] for f in self.frames if f["token"] in self.anns}
        self.frames = [f for f in self.frames if f["token"] in keep]

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> dict:
        f = self.frames[i]
        img = np.asarray(Image.open(self.root / f["filename"]).convert("RGB"))
        h, w = img.shape[:2]
        masks, labels, boxes = [], [], []
        for a in self.anns[f["token"]]:
            m = decode_rle(a["mask"]["counts"], a["mask"]["size"])
            if m.shape != (h, w):
                continue
            masks.append(m)
            labels.append(a["label"])
            boxes.append(a["bbox"])
        return {
            "image": torch.from_numpy(np.array(img)).permute(2, 0, 1).contiguous(),  # uint8 (3, H, W)
            "masks": torch.from_numpy(np.stack(masks)) if masks else torch.zeros(0, h, w, dtype=torch.uint8),
            "labels": torch.tensor(labels, dtype=torch.long),
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "sample_data_token": f["token"],
        }
