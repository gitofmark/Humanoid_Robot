"""Follow a selected fork without changing branches on each frame.

Matching is performed in image coordinates. It does not replace robot safety,
marker recognition or motion compensation.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class ForkResult:
    centroids: List[Optional[Tuple[float, float]]]
    fork_detected: bool
    needs_decision: bool
    tracking_uncertain: bool = False


class ForkTracker:
    def __init__(self, direction: Optional[str] = None, slices: int = 6):
        self.slices = slices
        self.previous = None
        self._shape = None
        self._junction_near_bottom = False
        self._clear_frames = 0
        self.set_direction(direction)

    def set_direction(self, direction: Optional[str]) -> None:
        """Set the preference for the next fork; retain any current lock."""
        if direction not in (None, 'left', 'straight', 'right'):
            raise ValueError('direction must be left, straight, right or None')
        self.direction = direction

    def reset(self) -> None:
        """Clear a lock only after the robot has stopped and its route is known."""
        self.previous = None
        self._shape = None
        self._junction_near_bottom = False
        self._clear_frames = 0

    def trace(self, mask: np.ndarray) -> ForkResult:
        if mask.ndim != 2:
            raise ValueError('mask must be single-channel')
        h, w = mask.shape
        if h < self.slices or w < 2:
            raise ValueError('mask is too small')
        empty = [None] * self.slices
        locked = self.previous is not None
        if locked and self._shape != mask.shape:
            return ForkResult(empty, False, False, True)
        step = max(1, h // 96)
        rows = range(h - 1, -1, -step)
        old = dict((y, x) for x, y in self.previous) if locked else {}
        paths = []  # (current run, bottom-to-top points)
        split = False
        bottom_multiple = False
        min_width = max(3, int(w * .008))
        for y in rows:
            row = mask[y] != 0
            edges = np.diff(np.r_[False, row, False].astype(np.int8))
            runs = [(int(a), int(b - 1)) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)) if b - a >= min_width]
            if not paths:
                if not runs:
                    continue
                bottom_multiple = len(runs) > 1
                if not locked:
                    runs = [min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - w / 2))]
                paths = [(r, [((r[0] + r[1]) / 2, y)]) for r in runs]
                continue
            new_paths = []
            margin = max(2, int(w * .012))
            for current, points_so_far in paths:
                candidates = [r for r in runs if r[0] <= current[1] + margin and r[1] >= current[0] - margin]
                if len(candidates) > 1:
                    split = True
                    if y > h * .8:
                        self._junction_near_bottom = True
                for r in candidates:
                    new_paths.append((r, points_so_far + [((r[0] + r[1]) / 2, y)]))
            if not new_paths:
                break
            if len(new_paths) > 32:
                return ForkResult(empty, True, False, True)
            paths = new_paths
        candidates = [p for _, p in paths]
        if locked:
            scores = []
            for candidate in candidates:
                diffs = [abs(x - old[y]) for x, y in candidate if y in old]
                if len(diffs) >= max(5, int(len(old) * .6)):
                    scores.append((float(np.mean(diffs)) / w, candidate))
            scores.sort(key=lambda item: item[0])
            # A short common trunk or similarly plausible alternatives must not
            # cause an automatic switch to the other branch.
            if (not scores or scores[0][0] > .06 or
                    (len(scores) > 1 and scores[1][0] - scores[0][0] < .015)):
                self._clear_frames = 0
                return ForkResult(empty, split, False, True)
            path = scores[0][1]
            self.previous = path
            if bottom_multiple:
                self._junction_near_bottom = True
            if self._junction_near_bottom and not split and not bottom_multiple and len(path) >= len(rows) * .8:
                self._clear_frames += 1
                if self._clear_frames >= 5:
                    self.reset()
            else:
                self._clear_frames = 0
        elif split and len(candidates) > 1:
            if self.direction is None:
                return ForkResult(empty, True, True)
            if self.direction == 'left':
                path = min(candidates, key=lambda p: p[-1][0])
            elif self.direction == 'right':
                path = max(candidates, key=lambda p: p[-1][0])
            else:
                start = candidates[0][0][0]
                path = min(candidates, key=lambda p: abs(p[-1][0] - start))
            self.previous = path
            self._shape = mask.shape
        else:
            path = candidates[0] if candidates else []

        points = []
        for i in range(self.slices):
            y2 = h - i * h // self.slices
            y1 = h - (i + 1) * h // self.slices
            band = [(x, y) for x, y in path if y1 <= y < y2]
            points.append((sum(x for x, _ in band) / len(band), sum(y for _, y in band) / len(band)) if band else None)
        return ForkResult(points, split, False)
