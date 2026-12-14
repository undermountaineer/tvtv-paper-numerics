"""Dyadic space-time cells of an image sequence of shape (nt, ny, nx), and the weight map of a partition."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, order=True)
class DyadicCell:
    """Frames t0..t1 (time intervals t0..t1-1) and the half-open pixel ranges [y0, y1) x [x0, x1).

    The field order is the identity of a cell in experiment.py (list(vars(cell).values())): keep it.
    """
    level: int
    t0: int
    t1: int
    y0: int
    y1: int
    x0: int
    x1: int

    @classmethod
    def root(cls, data_shape):
        nt, ny, nx = data_shape
        return cls(level=0, t0=0, t1=nt - 1, y0=0, y1=ny, x0=0, x1=nx)

    @property
    def temporal_intervals(self):
        return self.t1 - self.t0

    @property
    def u_slices(self):
        return slice(self.t0, self.t1 + 1), slice(self.y0, self.y1), slice(self.x0, self.x1)

    @property
    def v_slices(self):
        return slice(self.t0, self.t1), slice(self.y0, self.y1), slice(self.x0, self.x1), slice(None)

    def image_time_weights(self):
        """Trapezoidal weights in time: additive when a cell is split in time."""
        weights = np.ones(self.temporal_intervals + 1, dtype=float)
        weights[0] = 0.5
        weights[-1] = 0.5
        return weights


def assemble_weight_map(data_shape, cell_alphas):
    """Weight map of a partition {cell: alpha}: on a frame shared by two cells, the smaller alpha."""
    alpha = np.full(data_shape, np.inf, dtype=float)
    for cell, value in cell_alphas.items():
        value = float(value)
        if value <= 0.0:
            raise ValueError("cell parameters must be positive")
        alpha[cell.u_slices] = np.minimum(alpha[cell.u_slices], value)
    if not np.all(np.isfinite(alpha)):
        raise ValueError("the cells do not cover the data domain")
    return alpha
