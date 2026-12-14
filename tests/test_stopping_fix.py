"""Stopping rule of pdhg_block: a residual-qualified iterate is accepted only if its safeguarded point is
a fixed point too."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

import tvtv_numerics.weighted_solver as solver


class TestStopping(unittest.TestCase):
    def setUp(self):
        # A constant image is already a minimizer, so the first residual check (iteration 10) passes.
        self.f = np.full((3, 8, 8), .4)
        self.v = np.zeros((2, 8, 8, 2))
        self.alpha = np.full(self.f.shape, .001)
        self.config = solver.SolverConfig(hx=1/8, hy=1/8, min_iterations=10, max_iterations=30)

    def solve(self, config=None):
        return solver.solve_weighted_u_block(self.f, self.v, self.alpha, self.f, config or self.config)

    def test_converges_at_the_first_check(self):
        result = self.solve()
        self.assertTrue(result.converged)
        self.assertEqual(result.iterations, 10)

    def test_bad_returned_image_cannot_pass_using_raw_iterate_residual(self):
        # The raw PDHG residuals are zero, but the returned state is not a fixed point of the data prox.
        with patch.object(solver, "_objective_safeguard", lambda initial, candidate, objective, config: initial + .01):
            self.assertFalse(self.solve().converged)

    def test_below_minimum_iterations_does_not_become_converged(self):
        self.assertFalse(self.solve(replace(self.config, max_iterations=3)).converged)

    def test_bad_damping_certificate_causes_more_work(self):
        real, calls = solver._objective_safeguard, []

        def bad_once(initial, candidate, objective, config):
            calls.append(1)
            return initial + .01 if len(calls) == 1 else real(initial, candidate, objective, config)

        with patch.object(solver, "_objective_safeguard", bad_once):
            result = self.solve()
        self.assertTrue(result.converged)
        self.assertEqual(result.iterations, 11)

    def test_frames_tv_converges(self):
        result = solver.solve_frames_tv(self.f, self.alpha, self.config)
        self.assertTrue(result.converged)
        np.testing.assert_allclose(result.value, self.f)


if __name__ == "__main__":
    unittest.main()
