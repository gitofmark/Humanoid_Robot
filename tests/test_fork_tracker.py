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


def commit(tracker, mask):
    pending = tracker.trace(mask)
    assert pending.tracking_uncertain
    result = tracker.trace(mask)
    assert result.state == 'committed'
    return result


class ForkTests(unittest.TestCase):
    def test_select_different_branches(self):
        mask = fork()
        left = commit(ForkTracker('left'), mask)
        right = commit(ForkTracker('right'), mask)
        self.assertTrue(left.fork_detected and right.fork_detected)
        self.assertLess(left.centroids[-1][0], 120)
        self.assertGreater(right.centroids[-1][0], 200)

    def test_preserve_right_despite_preference_change_and_camera_motion(self):
        tracker = ForkTracker('right')
        commit(tracker, fork())
        tracker.set_direction('left')  # preference is for the next fork
        for dy in (4, 8, 12, 16):
            frame = cv2.warpAffine(fork(), np.float32([[1, 0, 0], [0, 1, dy]]), (320, 240))
            result = tracker.trace(frame)
            self.assertFalse(result.tracking_uncertain)
            self.assertEqual(result.state, 'committed')
            self.assertGreater(result.centroids[-1][0], 180)

    def test_lost_selected_branch_never_switches(self):
        tracker = ForkTracker('right')
        commit(tracker, fork())
        mask = np.zeros((240, 320), np.uint8)
        cv2.line(mask, (160, 239), (160, 125), 255, 13)
        cv2.line(mask, (160, 130), (60, 0), 255, 13)
        for _ in range(8):
            result = tracker.trace(mask)
            self.assertTrue(result.tracking_uncertain)
            self.assertTrue(all(p is None for p in result.centroids))
        self.assertEqual(tracker.trace(fork()).state, 'committed')

    def test_stop_if_fork_disappears_during_confirmation(self):
        tracker = ForkTracker('right')
        self.assertTrue(tracker.trace(fork()).tracking_uncertain)
        self.assertTrue(tracker.trace(np.zeros((240, 320), np.uint8)).tracking_uncertain)

    def test_unlock_after_single_outgoing_path_is_stable(self):
        tracker = ForkTracker('right')
        commit(tracker, fork())
        mask = fork()
        # remove the left arm but retain the incoming trunk
        cv2.line(mask, (160, 130), (60, 0), 0, 19)
        cv2.line(mask, (160, 239), (160, 125), 255, 13)
        cv2.line(mask, (160, 130), (260, 0), 255, 13)
        for _ in range(5):
            result = tracker.trace(mask)
            self.assertFalse(result.tracking_uncertain)
        self.assertEqual(result.state, 'following')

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

    def test_process_frame_requires_stop(self):
        follower = RobustLineFollower(LineFollowerConfig(thresh_method='otsu', branch='right'))
        frame = cv2.cvtColor(255 - fork(), cv2.COLOR_GRAY2BGR)
        steer, _, _, _ = follower.process_frame(frame, .033, False)
        self.assertTrue(follower.tracking_uncertain)
        self.assertEqual(steer, 0)
        follower.process_frame(frame, .033, False)
        self.assertFalse(follower.tracking_uncertain)
        blank = np.full_like(frame, 255)
        steer, _, _, _ = follower.process_frame(blank, .033, False)
        self.assertTrue(follower.tracking_uncertain)
        self.assertEqual(steer, 0)

    def test_invalid_direction(self):
        with self.assertRaises(ValueError):
            ForkTracker('up')


class VisualizationTests(unittest.TestCase):
    def test_mask_overlay_and_preference_are_visible(self):
        from unittest.mock import patch

        follower = RobustLineFollower(LineFollowerConfig(thresh_method='otsu', branch='right'))
        frame = cv2.cvtColor(255 - fork(), cv2.COLOR_GRAY2BGR)
        follower.process_frame(frame, .033, True)  # confirm fork over two frames
        original_put_text = cv2.putText
        labels = []

        def capture(image, text, *args, **kwargs):
            labels.append(text)
            return original_put_text(image, text, *args, **kwargs)

        with patch('line_follower.cv2.putText', side_effect=capture):
            _, _, vis, mask = follower.process_frame(frame, .033, True)
        self.assertTrue(any('Preference: right' in text and 'Locked: right' in text for text in labels))
        self.assertTrue(np.any(mask))
        # At a segmented line pixel below the banner, the green overlay differs
        # from the grayscale input. Both branches remain visible in the mask.
        green_increase = vis[:, :, 1].astype(int) - frame[:, :, 1].astype(int)
        self.assertTrue(np.any((mask[87:120, :155] > 0) & (green_increase[87:120, :155] > 0)))
        self.assertTrue(np.any((mask[87:120, 165:] > 0) & (green_increase[87:120, 165:] > 0)))


if __name__ == '__main__':
    unittest.main()
