"""The safeguard of the image block evaluates the objective with the raw weights, not their envelope."""
import unittest
from unittest.mock import patch

import numpy as np

import tvtv_numerics.weighted_solver as solver
from tvtv_numerics.weighted_energy import weighted_u_block_objective
from tvtv_numerics.weights import forward_stencil_lower_envelope


class TestBlockObjective(unittest.TestCase):
    def test_image_block_uses_the_objective_of_the_raw_weights(self):
        config = solver.SolverConfig(max_iterations=4, min_iterations=1, hx=0.2, hy=0.25, ht=0.5)
        u = np.broadcast_to(np.array([0.2, 0.3, 0.5, 0.7, 0.8]), (3, 4, 5)).copy()
        f = np.full(u.shape, 0.4)
        v = np.zeros((2, 4, 5, 2))
        v[..., 0] = np.array([0.0, 0.1, 0.3, 0.5, 0.6])
        alpha = np.full(u.shape, 0.2)
        alpha[..., 3:] = 0.02
        args = (config.kappa, config.ht, config.hx, config.hy)
        expected = weighted_u_block_objective(u, f, v, alpha, *args)
        enveloped = weighted_u_block_objective(u, f, v, forward_stencil_lower_envelope(alpha), *args)
        self.assertNotAlmostEqual(expected, enveloped, places=10)

        seen = []
        real = solver._objective_safeguard

        def spy(initial, candidate, objective, config):
            seen.append(objective(initial))
            return real(initial, candidate, objective, config)

        with patch.object(solver, "_objective_safeguard", spy):
            solver.solve_weighted_u_block(f, v, alpha, u, config)
        self.assertTrue(seen)
        self.assertAlmostEqual(seen[0], expected, places=12)


if __name__ == "__main__":
    unittest.main()
