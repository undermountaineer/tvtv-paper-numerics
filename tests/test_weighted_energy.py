import unittest

import numpy as np

from tvtv_numerics.operators import spatial_gradient, transport_operator
from tvtv_numerics.weighted_energy import l32_fidelity, weighted_image_tv, weighted_u_block_objective


class TestWeightedEnergy(unittest.TestCase):
    def test_l32_fidelity(self):
        u = np.array([[[0.0, 1.0]]])
        self.assertAlmostEqual(l32_fidelity(u, np.zeros_like(u)), 2.0 / 3.0)

    def test_constant_image_weight_scales_tv(self):
        u = np.random.default_rng(7).normal(size=(3, 5, 6))
        alpha = 0.17
        self.assertAlmostEqual(weighted_image_tv(u, np.full(u.shape, alpha)),
                               alpha * np.sum(np.linalg.norm(spatial_gradient(u), axis=-1)), places=12)

    def test_u_block_objective_adds_the_three_terms(self):
        rng = np.random.default_rng(14)
        u, f = rng.normal(size=(3, 4, 5)), rng.normal(size=(3, 4, 5))
        v = rng.normal(size=(2, 4, 5, 2))
        alpha, kappa, ht, hx, hy = np.full(u.shape, 0.02), 1.3, 0.5, 0.2, 0.25
        expected = ht * hx * hy * (l32_fidelity(u, f) + weighted_image_tv(u, alpha, hx, hy)
                                   + kappa * np.sum(np.abs(transport_operator(u, v, ht, hx, hy))))
        self.assertAlmostEqual(weighted_u_block_objective(u, f, v, alpha, kappa, ht, hx, hy), expected, places=12)


if __name__ == "__main__":
    unittest.main()
