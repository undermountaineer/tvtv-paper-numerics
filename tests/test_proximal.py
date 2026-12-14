import unittest

import numpy as np

from tvtv_numerics.proximal import project_scalar_tv_ball, prox_l32_fidelity


class TestProximalMappings(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20260907)

    def test_scalar_tv_projection_respects_radius(self):
        p = self.rng.normal(size=(3, 5, 6, 2))
        radius = self.rng.uniform(0.2, 1.0, size=(3, 5, 6))
        norm = np.linalg.norm(project_scalar_tv_ball(p, radius), axis=-1)
        self.assertTrue(np.all(norm <= radius + 1e-12))

    def test_scalar_tv_projection_leaves_interior_unchanged(self):
        p = 0.01 * self.rng.normal(size=(3, 5, 6, 2))
        np.testing.assert_allclose(project_scalar_tv_ball(p, radius=1.0), p)

    def test_l32_proximal_satisfies_optimality_equation(self):
        z = self.rng.normal(size=(4, 5))
        f = self.rng.normal(size=(4, 5))
        tau = 0.37
        result = prox_l32_fidelity(z, f, tau)
        difference = result - f
        residual = result - z + tau * np.sign(difference) * np.sqrt(np.abs(difference))
        np.testing.assert_allclose(residual, 0.0, rtol=1e-11, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
