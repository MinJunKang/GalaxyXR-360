"""Regression tests for small moving subjects and transient blurry spots."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pano_upscale import take_spots
from pano_video_h3 import clear


class VideoDetailPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(22)
        cls.background = cv2.GaussianBlur(rng.integers(20, 230, (128, 256, 3), dtype=np.uint8), (3, 3), 0)

    def test_tracked_subject_is_preserved(self):
        frames = np.repeat(self.background[None], 20, axis=0)
        for t in range(6, 12):
            frames[t, 56:72, 60 + (t - 6) * 7:76 + (t - 6) * 7] = [255, 10, 30]
        legacy, _ = take_spots(frames, policy='legacy')
        detail, _ = take_spots(frames, policy='detail')
        self.assertGreater(np.count_nonzero(legacy != frames), 0)
        np.testing.assert_array_equal(detail, frames)

    def test_transient_blurred_spot_is_repaired(self):
        frames = np.repeat(self.background[None], 20, axis=0)
        frames[8, 40:88, 100:148] = [190, 160, 170]
        detail, stats = take_spots(frames, policy='detail')
        self.assertGreater(stats[1], 0)
        self.assertLess(np.abs(detail[8].astype(int) - self.background.astype(int)).mean(),
                        np.abs(frames[8].astype(int) - self.background.astype(int)).mean())

    def test_off_and_unknown_policy(self):
        frames = np.repeat(self.background[None], 8, axis=0)
        result, counts = take_spots(frames, policy='off')
        np.testing.assert_array_equal(result, frames)
        self.assertEqual(counts, [0, 0])
        with self.assertRaises(ValueError):
            take_spots(frames, policy='unknown')

    def test_optional_prompt_retains_small_visible_subjects(self):
        text = 'birds fly above trees, water flows'
        self.assertNotIn('birds', clear(text, ', '))
        self.assertIn('birds', clear(text, ', ', preserve_small=True))

    def test_tracked_subject_does_not_disappear(self):
        frames = np.repeat(self.background[None], 20, axis=0)
        for t in range(6, 12):
            alpha = np.zeros((128, 256), np.float32)
            cv2.circle(alpha, (60 + (t - 6) * 7, 64), 9, 1, -1)
            frames[t] = (frames[t] * (1 - alpha[..., None]) + np.array([255, 10, 30]) * alpha[..., None]).astype(np.uint8)
        old, _ = take_spots(frames, policy='legacy')
        new, _ = take_spots(frames, policy='tracked')
        self.assertGreater(np.any(old != frames, axis=(1, 2, 3)).sum(), 0)
        np.testing.assert_array_equal(new, frames)

    def test_tracked_filter_still_removes_moving_blurred_blob(self):
        frames = np.repeat(self.background[None], 20, axis=0)
        for t in range(6, 12):
            alpha = np.zeros((128, 256), np.float32)
            cv2.circle(alpha, (60 + (t - 6) * 7, 64), 9, 1, -1)
            alpha = cv2.GaussianBlur(alpha, (0, 0), 5)
            frames[t] = (frames[t] * (1 - alpha[..., None]) + np.array([255, 10, 30]) * alpha[..., None]).astype(np.uint8)
        old, _ = take_spots(frames, policy='legacy')
        new, _ = take_spots(frames, policy='tracked')
        self.assertGreater(np.count_nonzero(new != frames), 0)
        np.testing.assert_array_equal(new, old)

    def test_tracked_subject_crosses_panorama_seam(self):
        frames = np.repeat(self.background[None], 20, axis=0)
        for t in range(6, 12):
            alpha = np.zeros((128, 256), np.float32)
            cx = (238 + (t - 6) * 7) % 256
            for offset in (-256, 0, 256):
                cv2.circle(alpha, (cx + offset, 64), 9, 1, -1)
            frames[t] = (frames[t] * (1 - alpha[..., None]) + np.array([255, 10, 30]) * alpha[..., None]).astype(np.uint8)
        legacy, _ = take_spots(frames, policy='legacy')
        tracked, _ = take_spots(frames, policy='tracked')
        self.assertGreater(np.count_nonzero(legacy != frames), 0)
        np.testing.assert_array_equal(tracked, frames)


if __name__ == '__main__':
    unittest.main()
