"""Discrete energy of the image block of TV-TV with known motion v:

    ht hx hy [ (2/3) sum |u - f|^{3/2} + sum alpha |grad u| + kappa sum |D_t u + grad_c u . v| ],

with alpha replaced by its lower envelope on the forward stencil (weights.py).
"""
import numpy as np

from .operators import spatial_gradient, transport_operator
from .weights import forward_stencil_lower_envelope


def l32_fidelity(u, f):
    """(2/3) sum |u - f|^{3/2}."""
    return float((2.0 / 3.0) * np.sum(np.abs(u - f) ** 1.5))


def weighted_image_tv(u, alpha_weight, hx=1.0, hy=1.0):
    """Weighted isotropic spatial TV, sum alpha |grad u|."""
    alpha = forward_stencil_lower_envelope(alpha_weight)
    gradient_norm = np.linalg.norm(spatial_gradient(u, hx, hy), axis=-1)
    return float(np.sum(alpha * gradient_norm))


def weighted_u_block_objective(u, f, v, alpha_weight, kappa, ht=1.0, hx=1.0, hy=1.0):
    """The energy above, convex in u."""
    cell_volume = float(ht * hx * hy)
    transport = float(kappa) * float(np.sum(np.abs(transport_operator(u, v, ht, hx, hy))))
    return float(cell_volume * (l32_fidelity(u, f) + weighted_image_tv(u, alpha_weight, hx, hy) + transport))
