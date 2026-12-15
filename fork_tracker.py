"""Track a chosen line through a junction; coordinates are image-relative.

A conservative image-space association is used, not odometry. When association
is uncertain the caller must stop rather than drive on another branch.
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
    state: str = 'following'


class ForkTracker:
    def __init__(self, direction: Optional[str] = None, slices: int = 6,
                 confirm_frames: int = 2, clear_frames: int = 5):
        if slices < 1 or confirm_frames < 1 or clear_frames < 1:
            raise ValueError('slice and frame counts must be positive')
        self.slices = slices
        self.confirm_frames = confirm_frames
        self.clear_frames = clear_frames
        self.direction = None
        self._path = None
        self.locked_direction = None
        self._shape = None
        self._fork_frames = 0
        self._clear_frames = 0
        self.state = 'following'
        self.set_direction(direction)

    def set_direction(self, direction: Optional[str]) -> None:
        """Set preference for the next junction; never change an active lock."""
        if direction not in (None, 'left', 'straight', 'right'):
            raise ValueError('direction must be left, straight, right or None')
        self.direction = direction

    def reset(self) -> None:
        """Discard a lock only when a higher-level controller has made it safe."""
        self._path = None
        self.locked_direction = None
        self._shape = None
        self._fork_frames = self._clear_frames = 0
        self.state = 'following'

    @staticmethod
    def _runs(mask, y, minimum):
        row = mask[y] != 0
        edges = np.diff(np.r_[False, row, False].astype(np.int8))
        return [(int(a), int(b - 1)) for a, b in
                zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
                if b - a >= minimum]

    def _paths(self, mask, all_roots):
        h, w = mask.shape
        step = max(1, h // 96)
        rows = range(h - 1, -1, -step)
        minimum = max(3, int(w * .008))
        margin = max(2, int(w * .012))
        paths = []
        split = False
        for y in rows:
            runs = self._runs(mask, y, minimum)
            if not paths:
                if not runs:
                    continue
                if not all_roots:
                    runs = [min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - w / 2))]
                paths = [(r, [((r[0] + r[1]) / 2, y)]) for r in runs]
                continue
            next_paths = []
            for prev, points in paths:
                matches = [r for r in runs if r[0] <= prev[1] + margin and r[1] >= prev[0] - margin]
                if len(matches) > 1:
                    split = True
                for r in matches:
                    next_paths.append((r, points + [((r[0] + r[1]) / 2, y)]))
            if not next_paths:
                break
            # Bound work at complex junctions. Overflow is treated as uncertain.
            if len(next_paths) > 32:
                return [], True, True
            paths = next_paths
        return [p for _, p in paths], split, False

    @staticmethod
    def _score(old, new, width):
        """Median disagreement in shared rows, with a penalty for poor overlap."""
        previous = {y: x for x, y in old}
        diffs = [abs(x - previous[y]) for x, y in new if y in previous]
        # A short common trunk is not enough to identify a branch.
        required = max(5, int(len(old) * .55))
        if len(diffs) < required:
            return float('inf')
        # Mean includes the outgoing half and prevents the common trunk from
        # dominating as a median might. No unconstrained image translation is
        # allowed: that could align the prediction to the wrong arm.
        return float(np.mean(diffs)) / width

    def _centroids(self, path, h):
        points = []
        for i in range(self.slices):
            y2 = h - i * h // self.slices
            y1 = h - (i + 1) * h // self.slices
            band = [(x, y) for x, y in path if y1 <= y < y2]
            points.append((sum(x for x, _ in band) / len(band),
                           sum(y for _, y in band) / len(band)) if band else None)
        return points

    def trace(self, mask: np.ndarray) -> ForkResult:
        if mask.ndim != 2:
            raise ValueError('mask must be a single-channel image')
        h, w = mask.shape
        if h < self.slices or w < 2:
            raise ValueError('mask is too small')
        locked = self._path is not None
        if locked and self._shape != mask.shape:
            self.state = 'uncertain'
            return ForkResult([None] * self.slices, False, False, True, self.state)
        paths, split, overflow = self._paths(mask, all_roots=locked)
        if overflow:
            self.state = 'uncertain'
            return ForkResult([None] * self.slices, True, False, True, self.state)
        if locked:
            scores = sorted((self._score(self._path, p, w), i) for i, p in enumerate(paths))
            # Reject weak matches and ambiguous associations. Never fall back to
            # the other branch, even when the selected one vanishes.
            if (not scores or scores[0][0] > .08 or
                    (len(scores) > 1 and scores[1][0] - scores[0][0] < .015)):
                self.state = 'uncertain'
                self._clear_frames = 0
                return ForkResult([None] * self.slices, split, False, True, self.state)
            selected = paths[scores[0][1]]
            self._path = selected
            self.state = 'committed'
            if not split and len(paths) == 1 and len(selected) >= max(5, int(h / max(1, h // 96) * .8)):
                self._clear_frames += 1
            else:
                self._clear_frames = 0
            if self._clear_frames >= self.clear_frames:
                self.reset()
            return ForkResult(self._centroids(selected, h), split, False, False, self.state)

        if not paths:
            if self.state == 'fork_pending':
                self._fork_frames = 0
                return ForkResult([None] * self.slices, False, False, True, self.state)
            self._fork_frames = 0
            self.state = 'following'
            return ForkResult([None] * self.slices, False, False, False, self.state)
        if self.state == 'fork_pending' and not split:
            # The fork disappeared before we could commit. Do not guess which
            # line remains; a controller may explicitly reset after stopping.
            self._fork_frames = 0
            return ForkResult([None] * self.slices, False, False, True, self.state)
        if split and len(paths) > 1:
            self._fork_frames += 1
            self.state = 'fork_pending'
            # Until confirmed, require the motor controller to stop.
            if self.direction is None or self._fork_frames < self.confirm_frames:
                return ForkResult([None] * self.slices, True, self.direction is None,
                                  self.direction is not None, self.state)
            # Compare outgoing endpoints in the incoming image frame.
            if self.direction == 'left':
                selected = min(paths, key=lambda p: p[-1][0])
            elif self.direction == 'right':
                selected = max(paths, key=lambda p: p[-1][0])
            else:
                start = paths[0][0][0]
                selected = min(paths, key=lambda p: abs(p[-1][0] - start))
            self._path = selected
            self.locked_direction = self.direction
            self._shape = mask.shape
            self._clear_frames = 0
            self.state = 'committed'
            return ForkResult(self._centroids(selected, h), True, False, False, self.state)
        self._fork_frames = 0
        self.state = 'following'
        return ForkResult(self._centroids(paths[0], h), False, False, False, self.state)
