"""Trace connected line runs from the robot towards the horizon.

Directions are image-relative: left/right as seen by a forward-facing camera.
This is not a visual-marker recognizer or a motor safety controller.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class ForkResult:
    centroids: List[Optional[Tuple[float, float]]]
    fork_detected: bool
    needs_decision: bool


class ForkTracker:
    def __init__(self, direction: Optional[str] = None, slices: int = 6):
        self.set_direction(direction)
        self.slices = slices
        self.previous = None

    def set_direction(self, direction: Optional[str]) -> None:
        if direction not in (None, 'left', 'straight', 'right'):
            raise ValueError('direction must be left, straight, right or None')
        self.direction = direction
        self.previous = None

    def trace(self, mask: np.ndarray) -> ForkResult:
        h, w = mask.shape
        if h < self.slices or w < 2:
            raise ValueError('mask is too small')
        # Closely spaced rows preserve connectivity even for sloping branches.
        step = max(1, h // 96)
        rows = list(range(h - 1, -1, -step))
        path = []
        current = None
        split = False
        unresolved = False
        min_width = max(3, int(w * .008))
        for y in rows:
            row = mask[y] != 0
            edges = np.diff(np.r_[False, row, False].astype(np.int8))
            runs = [(int(a), int(b - 1)) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)) if b - a >= min_width]
            if current is None:
                if path or not runs:
                    if path:
                        break
                    continue
                # A line touching the bottom is the incoming path. Ignore remote
                # islands; a nearer-to-center start is preferred over their area.
                current = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - w / 2))
            else:
                margin = max(2, int(w * .012))
                candidates = [r for r in runs if r[0] <= current[1] + margin and r[1] >= current[0] - margin]
                if not candidates:
                    break
                center = (current[0] + current[1]) / 2
                if len(candidates) > 1:
                    split = True
                    if self.direction is None:
                        unresolved = True
                        break
                    if self.direction == 'left':
                        current = min(candidates, key=lambda r: r[0])
                    elif self.direction == 'right':
                        current = max(candidates, key=lambda r: r[1])
                    else:
                        current = min(candidates, key=lambda r: abs((r[0] + r[1]) / 2 - center))
                else:
                    current = candidates[0]
            path.append(((current[0] + current[1]) / 2, y))
        points = []
        for i in range(self.slices):
            y2 = h - i * h // self.slices
            y1 = h - (i + 1) * h // self.slices
            band = [(x, y) for x, y in path if y1 <= y < y2]
            points.append((sum(x for x, _ in band) / len(band), sum(y for _, y in band) / len(band)) if band else None)
        return ForkResult(points, split, unresolved)
