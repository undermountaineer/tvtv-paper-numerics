"""PDHG solvers for one image sequence f of shape (nt, ny, nx) with a weight map alpha of the same shape.

solve_weighted_u_block: TV-TV with known motion v, the energy of weighted_energy.py.
solve_frames_tv: TV on each frame, no transport term (the frame-by-frame model).
Both stop when the scaled PDHG residuals, and then the fixed-point defects of the returned iterate, are
below tolerance + absolute_tolerance; a returned iterate never has a larger objective than the start.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .operators import spatial_gradient, spatial_gradient_adjoint, transport_adjoint, transport_operator
from .proximal import project_scalar_tv_ball, prox_l32_fidelity
from .weighted_energy import weighted_u_block_objective
from .weights import forward_stencil_lower_envelope, validate_weight_map


@dataclass(frozen=True)
class SolverConfig:
    kappa: float = 1.0  # weight of the transport term
    hx: float = 1.0
    hy: float = 1.0
    ht: float = 1.0
    max_iterations: int = 400
    min_iterations: int = 10
    tolerance: float = 1.0e-5
    absolute_tolerance: float = 1.0e-7
    theta: float = 1.0
    step_safety: float = 0.90
    balanced_u_step: float = 0.1  # primal step tau
    objective_increase_tolerance: float = 1.0e-8
    objective_increase_absolute_tolerance: float = 1.0e-10
    max_objective_backtracks: int = 12

    def __post_init__(self):
        if min(self.kappa, self.hx, self.hy, self.ht, self.balanced_u_step, self.tolerance,
               self.absolute_tolerance) <= 0.0:
            raise ValueError("kappa, spacings, step and tolerances must be positive")
        if not 0.0 < self.step_safety < 1.0 or not 0.0 <= self.theta <= 1.0:
            raise ValueError("step_safety must lie in (0, 1) and theta in [0, 1]")


@dataclass
class BlockResult:
    value: np.ndarray
    converged: bool
    iterations: int


def _rms(value):
    array = np.asarray(value, dtype=float)
    return float(np.sqrt(np.vdot(array, array) / array.size)) if array.size else 0.0


@lru_cache(maxsize=128)
def spatial_norm_squared(ny, nx, hx, hy):
    """Exact squared norm of the forward spatial gradient with its boundary condition."""
    lx = 0.0 if nx == 1 else 4 * np.cos(np.pi / (2 * nx)) ** 2 / hx**2
    ly = 0.0 if ny == 1 else 4 * np.cos(np.pi / (2 * ny)) ** 2 / hy**2
    return float(lx + ly)


def balanced_u_steps(v, shape, config):
    """Primal step and the dual steps of the TV and transport blocks, each with half of the step budget.

    Uses ||T(v)|| <= 2/ht + max|vx|/hx + max|vy|/hy.
    """
    spatial = spatial_norm_squared(shape[1], shape[2], config.hx, config.hy)
    transport = (2 / config.ht + np.max(np.abs(v[..., 0])) / config.hx
                 + np.max(np.abs(v[..., 1])) / config.hy) ** 2
    tau = config.balanced_u_step
    budget = config.step_safety**2
    sigma_tv = budget / (2 * tau * max(spatial, 1e-12))
    sigma_transport = budget / (2 * tau * max(transport, 1e-12))
    return tau, sigma_tv, sigma_transport


def _objective_safeguard(initial, candidate, objective, config):
    """The candidate, halved towards the initial point until the objective does not increase."""
    objective_before = float(objective(initial))
    objective_after = float(objective(candidate))
    tolerance = (config.objective_increase_absolute_tolerance
                 + config.objective_increase_tolerance * max(1.0, abs(objective_before)))
    if objective_after <= objective_before + tolerance:
        return candidate
    direction = candidate - initial
    scale = 1.0
    for _ in range(config.max_objective_backtracks):
        scale *= 0.5
        trial = initial + scale * direction
        if float(objective(trial)) <= objective_before + tolerance:
            return trial
    return initial.copy()


def pdhg_block(x, duals, *, forward, adjoint, prox_primal, prox_duals, tau, sigmas,
               primal_scale, dual_scales, objective, max_iterations, config):
    """PDHG for min_x G(x) + sum_i F_i(K_i x), one dual step per block.

    K x and K* p are carried between iterations, so the residuals cost no extra operator applications.
    An iterate whose residuals pass is safeguarded against an increase of the objective; it is
    accepted if the fixed-point defects of the safeguarded point also pass, and otherwise PDHG goes on.
    Primal defects are scaled by primal_scale, dual defects by the radii of the dual balls.
    """
    x_start = x
    kx = kx_bar = forward(x)
    kty = adjoint(duals)
    limit = config.absolute_tolerance + config.tolerance
    adjustment_limit = limit * float(np.min(primal_scale))
    accepted = None

    def fixed_point_defects(value):
        """Defects of x = prox(x - tau K*p) and p = prox(p + sigma K x)."""
        probe = prox_primal(value - tau * kty, tau)
        kv = kx if value is x else forward(value)
        probe_duals = prox_duals(tuple(p + s * k for p, s, k in zip(duals, sigmas, kv)))
        return (_rms((value - probe) / primal_scale),
                max(_rms((p - q) / d) for p, q, d in zip(duals, probe_duals, dual_scales)))

    for iteration in range(1, max_iterations + 1):
        x_old, duals_old, kx_old, kty_old = x, duals, kx, kty
        duals = prox_duals(tuple(p + s * k for p, s, k in zip(duals, sigmas, kx_bar)))
        kty = adjoint(duals)
        x = prox_primal(x - tau * kty, tau)
        kx = forward(x)
        kx_bar = tuple(k + config.theta * (k - k_old) for k, k_old in zip(kx, kx_old))

        if iteration < config.min_iterations and iteration != max_iterations:
            continue
        primal_gap = (x_old - x) / tau - (kty_old - kty)
        dual_gaps = [(p_old - p) / s - (k_old - k)
                     for p_old, p, s, k_old, k in zip(duals_old, duals, sigmas, kx_old, kx)]
        primal_residual = _rms(tau * primal_gap / primal_scale)
        dual_residual = max(_rms(s * g / d) for s, g, d in zip(sigmas, dual_gaps, dual_scales))
        if iteration < config.min_iterations or primal_residual > limit or dual_residual > limit:
            continue
        guarded = _objective_safeguard(x_start, x, objective, config)
        defects = fixed_point_defects(guarded)
        if defects[0] <= limit and defects[1] <= limit and _rms(guarded - x) <= adjustment_limit:
            accepted = guarded
            break

    if accepted is None:
        return BlockResult(_objective_safeguard(x_start, x, objective, config), False, iteration)
    return BlockResult(accepted, True, iteration)


def solve_weighted_u_block(f, v, alpha_weight, initial_u, config):
    """TV-TV with known motion v of shape (nt-1, ny, nx, 2), started at initial_u with zero duals."""
    f = np.asarray(f, dtype=float)
    v = np.asarray(v, dtype=float)
    u = np.asarray(initial_u, dtype=float)
    if u.shape != f.shape or u.ndim != 3:
        raise ValueError("initial_u and f must have shape (nt, ny, nx)")
    if v.shape != (f.shape[0] - 1, *f.shape[1:], 2):
        raise ValueError("v must have shape (nt-1, ny, nx, 2)")

    raw_alpha = validate_weight_map(alpha_weight, f.shape, "alpha_weight")
    alpha = forward_stencil_lower_envelope(raw_alpha)
    hx, hy, ht, kappa = config.hx, config.hy, config.ht, config.kappa
    tau, sigma_tv, sigma_transport = balanced_u_steps(v, u.shape, config)
    return pdhg_block(
        u, (np.zeros((*u.shape, 2)), np.zeros(v.shape[:-1])),
        forward=lambda x: (spatial_gradient(x, hx, hy), transport_operator(x, v, ht, hx, hy)),
        adjoint=lambda p: (spatial_gradient_adjoint(p[0], hx, hy)
                           + transport_adjoint(p[1], v, f.shape[0], ht, hx, hy)),
        prox_primal=lambda z, t: prox_l32_fidelity(z, f, t),
        prox_duals=lambda p: (project_scalar_tv_ball(p[0], alpha), np.clip(p[1], -kappa, kappa)),
        tau=tau, sigmas=(sigma_tv, sigma_transport),
        primal_scale=max(_rms(f), 0.1), dual_scales=(alpha[..., None], kappa),
        objective=lambda x: weighted_u_block_objective(x, f, v, raw_alpha, kappa, ht, hx, hy),
        max_iterations=config.max_iterations, config=config)


def solve_frames_tv(f, alpha, config):
    """TV denoising of every frame with the 3/2 fidelity, started at f: the image block without transport."""
    a = forward_stencil_lower_envelope(alpha)
    h, tau = config.hx, config.balanced_u_step
    # A single dual block takes the whole step budget: tau sigma ||grad||^2 = step_safety^2 < 1.
    sigma = config.step_safety**2 / (tau * spatial_norm_squared(f.shape[1], f.shape[2], config.hx, config.hy))

    def objective(x):  # h^2 [ (2/3) sum |x - f|^{3/2} + sum a |grad x| ], ht = 1
        g = spatial_gradient(x, config.hx, config.hy)
        return h * h * (2 / 3 * np.sum(np.abs(x - f) ** 1.5) + np.sum(a * np.hypot(g[..., 0], g[..., 1])))

    return pdhg_block(
        f, (np.zeros((*f.shape, 2)),),
        forward=lambda x: (spatial_gradient(x, config.hx, config.hy),),
        adjoint=lambda p: spatial_gradient_adjoint(p[0], config.hx, config.hy),
        prox_primal=lambda z, t: prox_l32_fidelity(z, f, t),
        prox_duals=lambda p: (project_scalar_tv_ball(p[0], a),),
        tau=tau, sigmas=(sigma,), primal_scale=max(float(np.sqrt(np.mean(f * f))), .1),
        dual_scales=(a[..., None],), objective=objective,
        max_iterations=config.max_iterations, config=config)
