"""Finite differences on image sequences u of shape (nt, ny, nx), and the discrete transport operator.

Spatial gradient: forward differences, zero at the right and lower boundaries. Transport: forward
difference in time plus central differences in space, dotted with the motion v of shape (nt-1, ny, nx, 2).
"""
import numpy as np


def dx_forward(u, hx=1.0):
    result = np.zeros_like(u)
    result[..., :-1] = (u[..., 1:] - u[..., :-1]) / hx
    return result


def dx_forward_adjoint(p, hx=1.0):
    result = np.zeros_like(p)
    result[..., :-1] -= p[..., :-1] / hx
    result[..., 1:] += p[..., :-1] / hx
    return result


def dy_forward(u, hy=1.0):
    result = np.zeros_like(u)
    result[..., :-1, :] = (u[..., 1:, :] - u[..., :-1, :]) / hy
    return result


def dy_forward_adjoint(p, hy=1.0):
    result = np.zeros_like(p)
    result[..., :-1, :] -= p[..., :-1, :] / hy
    result[..., 1:, :] += p[..., :-1, :] / hy
    return result


def dt_forward(u, ht=1.0):
    """Forward difference on the nt-1 time intervals."""
    return (u[1:] - u[:-1]) / ht


def dt_forward_adjoint(p, nt, ht=1.0):
    result = np.zeros((nt, *p.shape[1:]), dtype=p.dtype)
    result[:-1] -= p / ht
    result[1:] += p / ht
    return result


def dx_central(u, hx=1.0):
    """Central difference, zero at both x-boundaries."""
    result = np.zeros_like(u)
    if u.shape[-1] >= 3:
        result[..., 1:-1] = (u[..., 2:] - u[..., :-2]) / (2.0 * hx)
    return result


def dx_central_adjoint(p, hx=1.0):
    result = np.zeros_like(p)
    if p.shape[-1] >= 3:
        result[..., 2:] += p[..., 1:-1] / (2.0 * hx)
        result[..., :-2] -= p[..., 1:-1] / (2.0 * hx)
    return result


def dy_central(u, hy=1.0):
    """Central difference, zero at both y-boundaries."""
    result = np.zeros_like(u)
    if u.shape[-2] >= 3:
        result[..., 1:-1, :] = (u[..., 2:, :] - u[..., :-2, :]) / (2.0 * hy)
    return result


def dy_central_adjoint(p, hy=1.0):
    result = np.zeros_like(p)
    if p.shape[-2] >= 3:
        result[..., 2:, :] += p[..., 1:-1, :] / (2.0 * hy)
        result[..., :-2, :] -= p[..., 1:-1, :] / (2.0 * hy)
    return result


def spatial_gradient(u, hx=1.0, hy=1.0):
    """Forward spatial gradient, components (x, y) on the last axis."""
    return np.stack((dx_forward(u, hx), dy_forward(u, hy)), axis=-1)


def spatial_gradient_adjoint(p, hx=1.0, hy=1.0):
    return dx_forward_adjoint(p[..., 0], hx) + dy_forward_adjoint(p[..., 1], hy)


def transport_operator(u, v, ht=1.0, hx=1.0, hy=1.0):
    """D_t u + grad_c u . v on the time intervals, with grad_c u taken on the first frame of each."""
    if v.shape != (u.shape[0] - 1, *u.shape[1:], 2):
        raise ValueError("v must have shape (nt-1, ny, nx, 2)")
    ux = dx_central(u[:-1], hx)
    uy = dy_central(u[:-1], hy)
    return dt_forward(u, ht) + v[..., 0] * ux + v[..., 1] * uy


def transport_adjoint(p, v, nt, ht=1.0, hx=1.0, hy=1.0):
    """Adjoint in u of transport_operator for fixed v."""
    result = dt_forward_adjoint(p, nt=nt, ht=ht)
    result[:-1] += dx_central_adjoint(v[..., 0] * p, hx)
    result[:-1] += dy_central_adjoint(v[..., 1] * p, hy)
    return result
