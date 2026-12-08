"""The two packings score the same real frames; padding is not a split."""
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from ktcal_paper.processed_3et import RECORDING_LENGTHS, real_frame_mask, assert_repeat_padding, load_processed_3et
from ktcal_paper.evaluation_protocol import summarize_pixel_errors
from scripts.verify_3et import validate_reproduction


class Processed3ETTests(unittest.TestCase):
    def test_real_counts_and_extra_windows(self):
        a = real_frame_mask((93, 100, 2, 60, 80))
        b = real_frame_mask((50, 200, 2, 60, 80))
        self.assertEqual(a.shape, (93, 100))
        self.assertEqual(b.shape, (100, 100))
        self.assertEqual(int(a.sum()), 8740)
        self.assertEqual(int(b.sum()), 8740)
        self.assertEqual(int((~a).sum()), 560)
        self.assertEqual(int((~b).sum()), 1260)
        self.assertEqual(np.flatnonzero(~b.any(axis=1)).tolist(), [7, 21, 27, 35, 57, 85, 99])
        # Stripping the 200 packing's all-padding windows leaves the 100 mask.
        np.testing.assert_array_equal(a, b[b.any(axis=1)])

    def test_tail_validation_rejects_real_changes_in_declared_padding(self):
        x = np.zeros((2, 100, 2, 60, 80), dtype=np.float32)
        y = np.full((2, 100, 2), .5, dtype=np.float32)
        x[0, :3] = np.arange(3, dtype=np.float32)[:, None, None, None] / 3
        x[0, 3:] = x[0, 2]
        x[1, :4] = .2
        x[1, 4:] = x[1, 3]
        assert_repeat_padding(x, y, (3, 4), 100)
        x[1, 99, 0, 0, 0] += .1
        with self.assertRaisesRegex(ValueError, 'Tail'):
            assert_repeat_padding(x, y, (3, 4), 100)

    def test_mask_does_not_drop_real_failures_or_stationary_labels(self):
        mask = real_frame_mask((50, 200, 2, 60, 80))
        y = np.full(mask.shape + (2,), .5, dtype=np.float32)
        p = y.copy()
        p[~mask] = -1000  # arbitrary padding errors must not affect scores
        p[0, 0] = 10     # this real failure must remain in the denominator
        m = summarize_pixel_errors(p[mask], y[mask])
        self.assertEqual(m['frames'], 8740)
        self.assertEqual(m['p3'], 8739 / 8740)
        self.assertEqual(m['p10'], 8739 / 8740)

    def test_invalid_container_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'wrong.h5'
            with h5py.File(p, 'w') as f:
                f.create_dataset('frames', shape=(1, 100, 2, 60, 80), dtype='f4')
                f.create_dataset('label', shape=(1, 100, 2), dtype='f4')
            with self.assertRaisesRegex(ValueError, 'released'):
                load_processed_3et(p)

    def test_verifier_distinguishes_scored_and_processed_counts(self):
        metric = dict(frames=8740, p3=.9, p5=.95, p10=.99, mean_error_px=1.5)
        counts = dict(frames=10000, tier1=6000, tier2=100, tier3=3900, small_fusion_calls=0)
        validate_reproduction(metric, metric, counts, counts, processed_frames=10000)
        with self.assertRaisesRegex(ValueError, 'count'):
            validate_reproduction(metric, metric, counts, counts)


if __name__ == '__main__':
    unittest.main()
