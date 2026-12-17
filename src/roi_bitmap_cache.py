#!/usr/bin/env python3
"""Headless Bounded ROI Engineering-Label Bitmap Cache (Paper 2, Algorithm 1).

Eliminates full-frame BGR <-> PIL round-trip overhead on 2048x2000 rail frames by:
  1. Drawing bounding boxes in-place with native OpenCV `cv2.rectangle`.
  2. Pre-rendering (class_id, round(confidence * 100)) label patches once via PIL,
     converting the small ROI patch to BGR, and caching up to `max_entries=2048`
     (strictly covering the finite 8 x 101 = 808 key space with FIFO cap eviction).
  3. Blitting cached patches directly into the frame via microsecond NumPy slicing.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_CLASS_MAP: Dict[int, str] = {
    0: "Damage",
    1: "Dirt",
    2: "Unknown",
    3: "Gap",
    4: "Dent",
    5: "Crush",
    6: "Scratch",
    7: "Slant",
}

DEFAULT_COLORS: List[Tuple[int, int, int]] = [
    (255, 0, 0),
    (255, 165, 0),
    (255, 255, 0),
    (0, 255, 0),
    (0, 255, 255),
    (0, 0, 255),
    (128, 0, 128),
    (255, 192, 203),
]


class BoundedROILabelCache:
    """In-place OpenCV box renderer with bounded ROI label bitmap cache."""

    def __init__(
        self,
        class_map: Dict[int, str] | None = None,
        colors: List[Tuple[int, int, int]] | None = None,
        max_entries: int = 2048,
        font_size: int = 22,
    ) -> None:
        self.class_map = class_map or DEFAULT_CLASS_MAP
        self.colors = colors or DEFAULT_COLORS
        self.max_entries = max_entries
        self._cache: OrderedDict[Tuple[int, int], np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.font = self._load_font(font_size)

    @staticmethod
    def _load_font(size: int):
        for name in ("msyh.ttc", "simhei.ttf", "DejaVuSans.ttf", "arial.ttf"):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default()

    def get_label_patch(self, class_id: int, conf_pct: int) -> np.ndarray:
        key = (class_id, int(max(0, min(100, conf_pct))))
        patch = self._cache.get(key)
        if patch is not None:
            self.hits += 1
            return patch
        self.misses += 1
        label = f"{self.class_map.get(class_id, str(class_id))} {key[1] / 100.0:.2f}"
        color = self.colors[class_id % len(self.colors)]
        dummy = Image.new("RGB", (1, 1))
        tb = ImageDraw.Draw(dummy).textbbox((0, 0), label, font=self.font)
        tw = max(1, tb[2] - tb[0] + 6)
        th = max(1, tb[3] - tb[1] + 6)
        im = Image.new("RGB", (tw, th), color=color)
        ImageDraw.Draw(im).text((3 - tb[0], 3 - tb[1]), label, font=self.font, fill=(255, 255, 255))
        patch = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
        if len(self._cache) >= self.max_entries:
            self._cache.popitem(last=False)
        self._cache[key] = patch
        return patch

    def draw_in_place(self, frame_bgr: np.ndarray, boxes: List[Tuple[int, int, int, int, int, float]]) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        for x1, y1, x2, y2, cid, conf in boxes:
            rgb = self.colors[cid % len(self.colors)]
            bgr = (rgb[2], rgb[1], rgb[0])
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), bgr, 3)
            patch = self.get_label_patch(cid, int(round(conf * 100)))
            ph, pw = patch.shape[:2]
            ty1 = max(0, y1 - ph)
            tx1 = max(0, min(x1, w - pw))
            ty2 = min(h, ty1 + ph)
            tx2 = min(w, tx1 + pw)
            frame_bgr[ty1:ty2, tx1:tx2] = patch[: ty2 - ty1, : tx2 - tx1]
        return frame_bgr

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (100.0 * self.hits / total) if total else 0.0
