"""COCO-style run-length masks (plain Python + NumPy), as stored in nuImages `object_ann.json`.

`counts` is either a list of ints (uncompressed RLE) or a compressed string (pycocotools' format).
Runs alternate starting with background (0). The mask is stored column-major (Fortran order),
so the flat run sequence is reshaped to (W, H) and transposed to (H, W).
"""
from __future__ import annotations

from typing import List, Sequence, Union

import numpy as np


def _decompress_counts(s: str) -> List[int]:
    """Decode the compressed COCO RLE string: 5 bits per char, continuation bit 0x20, sign bit 0x10,
    values after the first two are stored as differences from the run two positions back."""
    counts: List[int] = []
    p, n = 0, len(s)
    while p < n:
        x, k, more = 0, 0, 1
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)  # sign-extend
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def decode_rle(counts: Union[str, Sequence[int]], size: Sequence[int]) -> np.ndarray:
    """Return a uint8 mask (H, W) with 1 for the object, 0 for background."""
    h, w = int(size[0]), int(size[1])
    runs = _decompress_counts(counts) if isinstance(counts, str) else list(counts)
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for r in runs:
        if val:
            flat[pos:pos + r] = 1
        pos += r
        val ^= 1
    return flat.reshape(w, h).T  # column-major
