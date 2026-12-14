"""spotlight_sigma: sigma_min at the centre, the geometric mean at the radius R (which changes around the
middle frame), and up to sigma_max far away."""

import unittest

import numpy as np

from sequences import SPOTLIGHT_RADIUS, SPOTLIGHT_SIGMA, spotlight_sigma, zones


class SpotlightTest(unittest.TestCase):
    def test_levels(self):
        n, frames = 256, 9
        s_min, s_max = SPOTLIGHT_SIGMA
        sig = spotlight_sigma(n, frames)
        r, _ = zones(n)
        for t, radius in ((0, SPOTLIGHT_RADIUS[0]), (frames - 1, SPOTLIGHT_RADIUS[1])):
            pixel = np.unravel_index(np.argmin(np.abs(r - radius * n)), r.shape)
            self.assertAlmostEqual(sig[t][pixel], np.sqrt(s_min * s_max), delta=2e-3)
        self.assertAlmostEqual(sig.min(), s_min, delta=1e-4)
        self.assertLess(sig.max(), s_max)
        self.assertGreater(sig[-1].max(), .9 * s_max)


if __name__ == "__main__":
    unittest.main()
