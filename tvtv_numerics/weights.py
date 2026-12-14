"""Space-time weight maps alpha of shape (nt, ny, nx), piecewise constant on the cells of a partition."""
import numpy as np


def validate_weight_map(weight, expected_shape, name):
    """The weight as a float array, checked to have the given shape and finite positive values."""
    result = np.asarray(weight, dtype=float)
    if result.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}")
    if not np.all(np.isfinite(result)) or np.any(result <= 0.0):
        raise ValueError(f"{name} must contain finite positive values")
    return result


def forward_stencil_lower_envelope(weight):
    """Weight of each forward difference: the minimum over the pixels it touches.

    At an interface between cells, the difference takes the smaller weight (the lower semicontinuous
    envelope of the piecewise constant weight); a constant weight is unchanged.
    """
    weight = np.asarray(weight, dtype=float)
    result = weight.copy()
    if weight.shape[-1] > 1:
        result[..., :-1] = np.minimum(result[..., :-1], weight[..., 1:])
    if weight.shape[-2] > 1:
        result[..., :-1, :] = np.minimum(result[..., :-1, :], weight[..., 1:, :])
    return result
