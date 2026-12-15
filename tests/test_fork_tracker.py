import unittest

import cv2
import numpy as np

from fork_tracker import ForkTracker
from line_follower import LineFollowerConfig, RobustLineFollower


def fork():
    mask = np.zeros((240, 320), dtype=np.uint8)
    cv2.line(mask, (160, 239), (160, 125), 255, 13)
    cv2.line(mask, (160, 130), (60, 0), 255, 13)
    cv2.line(mask, (160, 130), (260, 0), 255, 13)
    return mask


class ForkTests(unittest.TestCase):
    def test_select_different_branches(self):
        mask = fork()
        left = ForkTracker('left').trace(mask)
        right = ForkTracker('right').trace(mask)
        self.assertTrue(left.fork_detected and right.fork_detected)
        self.assertLess(left.centroids[-1][0], 120)
        self.assertGreater(right.centroids[-1][0], 200)
        # Changes to the unselected arm must not pull the chosen path.
        mask[:, 260:] = 0
        self.assertAlmostEqual(ForkTracker('left').trace(mask).centroids[-1][0], left.centroids[-1][0], delta=2)

    def test_unselected_fork_requests_stop(self):
        result = ForkTracker().trace(fork())
        self.assertTrue(result.fork_detected)
        self.assertTrue(result.needs_decision)

    def test_single_and_empty(self):
        mask = np.zeros((240, 320), np.uint8)
        cv2.line(mask, (160, 239), (160, 0), 255, 15)
        result = ForkTracker().trace(mask)
        self.assertFalse(result.fork_detected)
        self.assertTrue(all(p is not None for p in result.centroids))
        self.assertTrue(all(p is None for p in ForkTracker().trace(mask * 0).centroids))

    def test_process_frame_requests_decision(self):
        follower = RobustLineFollower(LineFollowerConfig(thresh_method='otsu'))
        frame = cv2.cvtColor(255 - fork(), cv2.COLOR_GRAY2BGR)
        steer, _, _, _ = follower.process_frame(frame, .033, False)
        self.assertTrue(follower.needs_branch_decision)
        self.assertEqual(steer, 0)

    def test_invalid_direction(self):
        with self.assertRaises(ValueError):
            ForkTracker('up')


if __name__ == '__main__':
    unittest.main()
