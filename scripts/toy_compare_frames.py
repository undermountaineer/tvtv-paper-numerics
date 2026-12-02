#!/usr/bin/env python3
"""TV-TV against frame-by-frame TV on the toy scene: same data, 3/2 fidelity and training loss.

frames  each frame denoised on its own (TV + 3/2 fidelity, no transport term): the DFFI-style
        baseline. Solved tightly (residual 1e-6) with the solver's own PDHG block.
tvtv    the joint image/motion model at the protocol tolerances ("local" block of
        configs/synthetic_256.json), started from the observation-only global fit v0.
For each model: scan a constant alpha, pick the best alpha for each half from those same solves,
then solve once with that two-valued map. Alpha is constant in time: the noise is stationary in
time, so a per-frame choice would pick the same values. Outputs in
results/toy_compare_frames/<motion>[_blur<s>]/.

    python -u scripts/toy_compare_frames.py          # translation: v0 is reliable here
"""
from __future__ import annotations

# First: sets one BLAS thread, the Agg backend, and puts src/ on sys.path.
from toy_heterogeneous_noise import ALPHAS, FRAMES, MOTIONS, ROOT, losses, render, solve

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import repeat
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np

from tvtv_numerics.data import add_noise, estimate_translation
from tvtv_numerics.operators import spatial_gradient, spatial_gradient_adjoint
from tvtv_numerics.proximal import project_scalar_tv_ball, prox_l32_fidelity
# _pdhg_block is private, but it is exactly the PDHG and stopping rule the u-block uses.
from tvtv_numerics.weighted_solver import WeightedTVTVConfig, _pdhg_block, spatial_norm_squared
from tvtv_numerics.weights import forward_stencil_lower_envelope


def solve_frames(alpha, f, v0, beta, cfg):
    """Frame-by-frame TV denoising with the 3/2 fidelity: the u-block without the transport term.
    Same call and return as toy_heterogeneous_noise.solve; v0 is returned unchanged (unused)."""
    start = time.perf_counter()
    h = cfg.hx
    a = forward_stencil_lower_envelope(np.broadcast_to(alpha, f.shape).copy())
    tau = cfg.balanced_u_step
    # One dual block, so it gets the whole step budget: tau * sigma * ||grad||^2 = step_safety^2 < 1.
    sigma = cfg.step_safety**2 / (tau * spatial_norm_squared(f.shape[1], f.shape[2], cfg.hx, cfg.hy))

    def objective(x):  # h_x h_y h_t [ (2/3) sum |u-f|^{3/2} + sum alpha |grad^+ u| ], h_t = 1
        g = spatial_gradient(x, cfg.hx, cfg.hy)
        return h * h * (2 / 3 * np.sum(np.abs(x - f) ** 1.5) + np.sum(a * np.hypot(g[..., 0], g[..., 1])))

    r = _pdhg_block(f, (np.zeros((*f.shape, 2)),),
                    forward=lambda x: (spatial_gradient(x, cfg.hx, cfg.hy),),
                    adjoint=lambda p: spatial_gradient_adjoint(p[0], cfg.hx, cfg.hy),
                    prox_primal=lambda z, t: prox_l32_fidelity(z, f, t),
                    prox_duals=lambda p: (project_scalar_tv_ball(p[0], a),),
                    tau=tau, sigmas=(sigma,), primal_scale=max(float(np.sqrt(np.mean(f * f))), .1),
                    dual_scales=(a[..., None],), objective=objective,
                    max_iterations=cfg.max_inner_u_iterations, config=cfg)
    return r.value, v0, dict(outer=r.iterations, converged=r.converged, energy=float(r.objective_after),
                             seconds=time.perf_counter() - start)


def run(model, f, v0, beta, cfg, ref, h, left, workers):
    """Constant-alpha scan, best alpha per half from the same solves, then one solve with that map."""
    with ProcessPoolExecutor(workers) as pool:
        scan = list(pool.map(model, ALPHAS, repeat(f), repeat(v0), repeat(beta), repeat(cfg)))
    rows = [dict(alpha=float(al), **losses(u, v, ref, h), **info) for al, (u, v, info) in zip(ALPHAS, scan)]
    best = {k: int(np.argmin([r[k] for r in rows])) for k in ("J", "J_left", "J_right")}
    a_left, a_right = ALPHAS[best["J_left"]], ALPHAS[best["J_right"]]
    alpha_map = np.where(left, a_left, a_right) * np.ones((len(left), 1))
    u_map, v_map, info = model(alpha_map, f, v0, beta, cfg)
    mapped = dict(alpha_left=float(a_left), alpha_right=float(a_right), **losses(u_map, v_map, ref, h), **info)
    return dict(rows=rows, best=best, constant=rows[best["J"]], map=mapped,
                u_constant=scan[best["J"]][0], u_map=u_map)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motion", choices=MOTIONS, default="translation")
    p.add_argument("--blur", type=float, default=0., help="Gaussian std of the clean frames, in pixels")
    p.add_argument("--resolution", type=int, default=64)
    p.add_argument("--sigma-left", type=float, default=.05)
    p.add_argument("--sigma-right", type=float, default=.2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    a = p.parse_args()
    n = a.resolution
    if n < 32 or n % 2 or a.blur < 0 or min(a.sigma_left, a.sigma_right) < 0:
        p.error("use an even resolution >= 32 and nonnegative blur and noise levels")

    h = 1 / n
    settings = json.loads((ROOT / "configs/synthetic_256.json").read_text())
    cfg = WeightedTVTVConfig(**dict(settings["solver"]["local"], hx=h, hy=h))
    tight = replace(cfg, inner_tolerance=1e-6, inner_absolute_tolerance=1e-9, max_inner_u_iterations=20000)
    beta = settings["model"]["beta"]

    ref = render(n, np.array(MOTIONS[a.motion]), a.blur)
    left = np.arange(n) < n // 2
    sigma = np.where(left, a.sigma_left, a.sigma_right) * np.ones((n, 1))
    f = add_noise(ref, sigma, a.seed)
    v0, _ = estimate_translation(f, h, h, 1.)

    print(f"{n}x{n}, motion '{a.motion}', blur {a.blur:g} px, sigma {a.sigma_left} / {a.sigma_right}", flush=True)
    results = {}
    for name, model, c in (("frames", solve_frames, tight), ("tvtv", solve, cfg)):
        print(f"{name}: {len(ALPHAS)} constant-alpha solves on {a.workers} workers, then the map...", flush=True)
        results[name] = run(model, f, v0, beta, c, ref, h, left, a.workers)

    fr, tv = results["frames"], results["tvtv"]
    print(f"\n{'alpha':>10} {'J frames':>11} {'J tvtv':>11} {'iters frames':>13} {'outer tvtv':>11}")
    for rf, rt in zip(fr["rows"], tv["rows"]):
        print(f"{rf['alpha']:10.3e} {rf['J']:11.5e} {rt['J']:11.5e} {rf['outer']:13d} {rt['outer']:11d}")
    for name, r in results.items():
        if not all(row["converged"] for row in r["rows"]) or not r["map"]["converged"]:
            print(f"WARNING: some {name} solves did not converge; their losses are partial.")
        if any(i in (0, len(ALPHAS) - 1) for i in r["best"].values()):
            print(f"WARNING: a best alpha for {name} is at the end of the scan; widen ALPHAS.")

    print(f"\n{'model':<7} {'const alpha':>11} {'J':>11} {'J_left':>11} {'J_right':>11}   "
          f"{'map alpha L / R':>19} {'J':>11} {'J_left':>11} {'J_right':>11} {'map gain':>9}")
    for name, r in results.items():
        c, m = r["constant"], r["map"]
        print(f"{name:<7} {c['alpha']:11.3e} {c['J']:11.5e} {c['J_left']:11.5e} {c['J_right']:11.5e}   "
              f"{m['alpha_left']:9.2e}/{m['alpha_right']:9.2e} {m['J']:11.5e} {m['J_left']:11.5e} "
              f"{m['J_right']:11.5e} {100 * (1 - m['J'] / c['J']):8.2f}%")
    for key in ("J", "J_left", "J_right"):
        print(f"TV-TV against frame by frame, learned maps, {key}: {100 * (1 - tv['map'][key] / fr['map'][key]):+.2f}%"
              " (positive: TV-TV is better)")

    m = FRAMES // 2
    err = {name: np.abs(r["u_map"] - ref) for name, r in results.items()}
    err_max = float(np.percentile(np.stack(list(err.values())), 99.5))
    fig, ax = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    panels = [(f[m], f"f, frame {m}", "gray", 0, 1), (ref[m], "clean reference", "gray", 0, 1),
              (fr["u_map"][m], "frame by frame, alpha map", "gray", 0, 1),
              (tv["u_map"][m], "TV-TV, alpha map", "gray", 0, 1),
              (err["frames"][m], "|u - ref|, frame by frame", "magma", 0, err_max),
              (err["tvtv"][m], "|u - ref|, TV-TV", "magma", 0, err_max)]
    for axis, (img, title, cmap, lo, hi) in zip(ax.flat, panels):
        im = axis.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
        axis.set_title(title)
        axis.axis("off")
        fig.colorbar(im, ax=axis, shrink=.8)
    for axis, key in ((ax[1, 2], "J_left"), (ax[1, 3], "J_right")):
        for name, style in (("frames", "-o"), ("tvtv", "--s")):
            axis.loglog(ALPHAS, [row[key] for row in results[name]["rows"]], style, ms=3, label=name)
        axis.set(xlabel="alpha", ylabel=key, title=f"{key} for constant alpha")
        axis.legend()

    out = ROOT / "results/toy_compare_frames" / (a.motion + (f"_blur{a.blur:g}" if a.blur else ""))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "toy_compare.png", dpi=110)
    plt.close(fig)
    np.savez_compressed(out / "arrays.npz", f=f, reference=ref, u_frames=fr["u_map"], u_tvtv=tv["u_map"])
    (out / "summary.json").write_text(json.dumps(dict(
        resolution=n, motion=a.motion, blur_px=a.blur, sigma=[a.sigma_left, a.sigma_right], seed=a.seed,
        **{name: {k: r[k] for k in ("rows", "best", "constant", "map")} for name, r in results.items()}),
        indent=2))
    print(f"outputs in {out}")


if __name__ == "__main__":
    main()
