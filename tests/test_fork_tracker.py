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

    def test_right_lock_survives_motion_and_preference_change(self):
        tracker = ForkTracker('right')
        first = tracker.trace(fork())
        self.assertGreater(first.centroids[-1][0], 200)
        tracker.set_direction('left')  # affects the next fork only
        for dy in (2, 4, 6, 8, 10, 12, 14, 16):
            image = cv2.warpAffine(fork(), np.float32([[1, 0, 0], [0, 1, dy]]), (320, 240))
            result = tracker.trace(image)
            self.assertFalse(result.tracking_uncertain)
            self.assertGreater(result.centroids[-1][0], 180)

    def test_missing_selected_path_reports_uncertain(self):
        tracker = ForkTracker('right')
        tracker.trace(fork())
        image = np.zeros((240, 320), np.uint8)
        cv2.line(image, (160, 239), (160, 125), 255, 13)
        cv2.line(image, (160, 130), (60, 0), 255, 13)
        for _ in range(5):
            result = tracker.trace(image)
            self.assertTrue(result.tracking_uncertain)
            self.assertTrue(all(p is None for p in result.centroids))
        self.assertFalse(tracker.trace(fork()).tracking_uncertain)

    def test_process_frame_stops_on_lost_locked_path(self):
        follower = RobustLineFollower(LineFollowerConfig(thresh_method='otsu', branch='right'))
        frame = cv2.cvtColor(255 - fork(), cv2.COLOR_GRAY2BGR)
        follower.process_frame(frame, .033, False)
        steer, _, _, _ = follower.process_frame(np.full_like(frame, 255), .033, False)
        self.assertTrue(follower.tracking_uncertain)
        self.assertEqual(steer, 0)

    def test_invalid_direction(self):
        with self.assertRaises(ValueError):
            ForkTracker('up')


if __name__ == '__main__':
    unittest.main()
