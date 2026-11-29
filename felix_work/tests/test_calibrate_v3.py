import unittest

import numpy as np

from felix_work.scripts.calibrate_v3 import calibrate


class CalibrationTests(unittest.TestCase):
    def test_affine_calibration_preserves_order_and_moments(self):
        original = np.array([0.3, 0.4, 0.5, 0.6, 0.7])
        changed = calibrate(original, 0.55, 0.1)
        self.assertTrue(np.all(np.diff(changed) > 0))
        self.assertAlmostEqual(changed.mean(), 0.55)
        self.assertAlmostEqual(changed.std(), 0.1)

    def test_clips_to_submission_range(self):
        changed = calibrate(np.array([0.1, 0.5, 0.9]), 0.5, 0.4)
        self.assertTrue(np.all((changed >= 0) & (changed <= 1)))

    def test_rejects_nonfinite_and_constant(self):
        with self.assertRaises(ValueError):
            calibrate(np.array([0.5, np.nan]), 0.5, 0.1)
        with self.assertRaises(ValueError):
            calibrate(np.array([0.5, 0.5]), 0.5, 0.1)


if __name__ == "__main__":
    unittest.main()
