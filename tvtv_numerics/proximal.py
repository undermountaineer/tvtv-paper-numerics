"""Pointwise proximal map of the 3/2 fidelity and projection onto the dual TV balls."""
import numpy as np


def project_scalar_tv_ball(p, radius):
    """Project p (..., 2) onto the pointwise Euclidean balls of the given radius."""
    norm = np.sqrt(p[..., 0] * p[..., 0] + p[..., 1] * p[..., 1])
    scale = np.maximum(1.0, norm / radius)
    return p / scale[..., None]


def prox_l32_fidelity(z, f, tau):
    """Proximal map of tau (2/3) |u - f|^{3/2}, in closed form."""
    difference = z - f
    root = 0.5 * (np.sqrt(tau * tau + 4.0 * np.abs(difference)) - tau)
    return f + np.sign(difference) * root * root
