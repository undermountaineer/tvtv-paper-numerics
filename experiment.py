#!/usr/bin/env python3
"""Learning the TV weight alpha on one sequence made by sequences.py: one alpha against dyadic partitions.

Models: tvtv (TV + kappa |D_t u + grad u . v| with the true motion v) and frames (TV on each frame).
Loss J: 3/2 power of the error, trapezoidal in time. Methods, each evaluated on three fresh noise draws:
  bilevel          one alpha for the whole sequence;
  trilevel-local   Level 3 on each cell, split breadth first when the children's local costs are lower;
  trilevel-global  the same, split when the Level 2 reconstruction lowers J (the paper's Level 1);
  trilevel-scaled  tvtv, Level 3 with weight c_Q alpha, c_Q = (frames of the root / frames of Q)^p, depth 2;
  trilevel-pruned  tvtv, the scaled Level 3 on all cells to depth 2, merged from the finest level up
                   while J does not increase;
  transfer-frames  tvtv on the partition learned by frames, alphas scaled by the ratio of the single alphas.
Results in out/<sequence>/exp_<crop>x<frames>/: summary.json, the reconstructions u_<model>_<method>.npy
(design noise) and tasks.jsonl, the finished solves; a rerun resumes from it.

    python experiment.py RubberWhale-spotlight --workers 6
    python experiment.py RubberWhale --crop 64 --frames 5 --depth 1 --alphas 5 --tol 1e-4 --workers 2  # quick test
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"  # one BLAS thread per worker process

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np
from scipy.ndimage import gaussian_filter

from sequences import ROOT, zones
from tvtv_numerics.dyadic import DyadicCell, assemble_weight_map
from tvtv_numerics.weighted_solver import SolverConfig, solve_frames_tv, solve_weighted_u_block

MODELS = ("tvtv", "frames")
ACCEPTS = ("local", "global")
METHODS = ("bilevel", "trilevel-local", "trilevel-global")
VALIDATION_SEEDS = (101, 102, 103)
DATA = {}  # per worker process, filled by init_worker


# ---------------------------------------------------------------- solves (in the workers)

def init_worker(path, crop, frames, cfg):
    with np.load(path) as z:
        u, sigma, v, h = z["u"], z["sigma"], z["v"], float(z["hx"])
    n, o = u.shape[1], (u.shape[1] - crop) // 2
    s = np.s_[:frames, o:o + crop, o:o + crop]
    zone_s, borders = zones(n)
    DATA.update(u_full=u, sigma_full=sigma, s=s, u=u[s], v=v[:frames - 1, o:o + crop, o:o + crop], h=h,
                zone=np.digitize(zone_s, borders)[o:o + crop, o:o + crop], cfg=SolverConfig(**cfg))


def noisy(seed):
    """Noise drawn on the full sequence, as in sequences.py, then cropped: the design seed gives its data."""
    d = DATA
    return (d["u_full"] + d["sigma_full"] * np.random.default_rng(seed).normal(size=d["u_full"].shape))[d["s"]]


def cell_loss(u, ref, cell, h):
    """J on a cell: h^2 sum_t w_t sum_x |u - ref|^{3/2}."""
    return float(h * h * np.einsum("t,tij->", cell.image_time_weights(), np.abs(u - ref) ** 1.5))


def part_losses(u, ref, zone, h):
    """J by noise zone and half of the sequence; the six parts add up to J."""
    nt, c = u.shape[0], (u.shape[0] - 1) // 2
    err = np.abs(u - ref) ** 1.5
    parts = {}
    for half, (t0, t1) in (("first", (0, c)), ("second", (c, nt - 1))):
        w = np.zeros(nt)
        w[t0:t1 + 1] = 1
        w[[t0, t1]] = .5
        for z in range(3):
            parts[f"zone{z + 1}_{half}"] = float(h * h * np.einsum("t,tij->", w, err * (zone == z)))
    return parts


def ssim(a, b):
    """Mean SSIM over pixels and frames (Gaussian window of std 1.5 px, data range 1)."""
    c1, c2 = .01**2, .03**2

    def g(z):
        return gaussian_filter(z, (0, 1.5, 1.5))

    ma, mb = g(a), g(b)
    va, vb, cab = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    return float(np.mean((2 * ma * mb + c1) * (2 * cab + c2) / ((ma * ma + mb * mb + c1) * (va + vb + c2))))


def run_task(task):
    d = DATA
    cell = DyadicCell(*task["cell"])
    f, ref, v = noisy(task["seed"])[cell.u_slices], d["u"][cell.u_slices], d["v"][cell.v_slices]
    alpha = task["alpha"]
    if task["leaves"] is not None:
        alpha = assemble_weight_map(d["u"].shape, {DyadicCell(*c): a for c, a in task["leaves"]})[cell.u_slices]
    alpha = np.broadcast_to(alpha, f.shape).astype(float)
    start = time.perf_counter()
    r = solve_weighted_u_block(f, v, alpha, f, d["cfg"]) if task["model"] == "tvtv" else solve_frames_tv(f, alpha, d["cfg"])
    result = dict(task, loss=cell_loss(r.value, ref, cell, d["h"]), seconds=time.perf_counter() - start,
                  iterations=int(r.iterations), converged=bool(r.converged))
    if task["kind"] == "global":
        result.update(psnr=float(-10 * np.log10(np.mean((r.value - ref) ** 2))), ssim=ssim(r.value, ref),
                      parts=part_losses(r.value, ref, d["zone"], d["h"]))
        if task["save"]:
            np.save(task["save"], r.value)
    return result


# ---------------------------------------------------------------- learning (main process)

def task(kind, model, cell, seed, alpha=None, leaves=None, save=None, method=None):
    return dict(kind=kind, model=model, cell=list(vars(cell).values()), seed=seed,
                alpha=None if alpha is None else float(alpha), leaves=leaves, save=save, method=method)


def key(t):
    """Identity of a solve. "beta" (always None) stays so that the keys of existing tasks.jsonl files match."""
    return json.dumps({k: t.get(k) for k in ("kind", "model", "cell", "seed", "alpha", "leaves", "beta", "method")},
                      sort_keys=True)


class Runner:
    """Runs tasks in the pool, skipping those already in tasks.jsonl and appending the new ones."""

    def __init__(self, pool, path):
        self.pool, self.path, self.done = pool, path, {}
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a line cut by an interruption: that solve is redone
                    continue
                self.done[key(r)] = r

    def __call__(self, tasks, label):
        todo = {key(t): t for t in tasks if key(t) not in self.done}
        print(f"{label}: {len(todo)} solves ({len(tasks) - len(todo)} cached)", flush=True)
        start = time.perf_counter()
        with self.path.open("a") as stream:
            for r in self.pool.map(run_task, todo.values()):
                self.done[key(r)] = r
                stream.write(json.dumps(r) + "\n")
                stream.flush()
        if todo:
            print(f"  done in {time.perf_counter() - start:.0f} s", flush=True)
        return [self.done[key(t)] for t in tasks]


def children(cell):
    """Eight space-time children (four once the cell spans a single time interval)."""
    tm, ym, xm = (cell.t0 + cell.t1) // 2, (cell.y0 + cell.y1) // 2, (cell.x0 + cell.x1) // 2
    times = [(cell.t0, cell.t1)] if cell.temporal_intervals < 2 else [(cell.t0, tm), (tm, cell.t1)]
    return [DyadicCell(cell.level + 1, a, b, ya, yb, xa, xb) for a, b in times
            for ya, yb in ((cell.y0, ym), (ym, cell.y1)) for xa, xb in ((cell.x0, xm), (xm, cell.x1))]


def level3(run, model, cells, grid, seed, label):
    """Local alpha and cost of each cell: the grid, then the geometric midpoints around the best value."""
    rows = {c: [] for c in cells}
    first = run([task("cell", model, c, seed, alpha=a) for c in cells for a in grid], f"{label}, alpha grid")
    for r in first:
        rows[DyadicCell(*r["cell"])].append(r)
    second = []
    for c in cells:
        rs = sorted(rows[c], key=lambda r: r["alpha"])
        i = int(np.argmin([r["loss"] for r in rs]))
        second += [task("cell", model, c, seed, alpha=np.sqrt(rs[j]["alpha"] * rs[i]["alpha"]))
                   for j in (i - 1, i + 1) if 0 <= j < len(rs)]
    for r in run(second, f"{label}, refinement"):
        rows[DyadicCell(*r["cell"])].append(r)
    result = {}
    for c in cells:
        best = min(rows[c], key=lambda r: (r["loss"], r["alpha"]))
        result[c] = dict(alpha=best["alpha"], loss=best["loss"], boundary=best["alpha"] in (grid[0], grid[-1]),
                         converged=all(r["converged"] for r in rows[c]))
    return result


def leaf_alphas(cells, local, root, grid, scale_p):
    """[[cell, alpha], ...]: the local alpha of each cell divided by c_Q, kept in the grid range."""
    def alpha(c):
        c_q = ((root.t1 - root.t0 + 1) / (c.t1 - c.t0 + 1)) ** scale_p
        return min(max(local[c]["alpha"] / c_q, grid[0]), grid[-1])

    return [[list(vars(c).values()), alpha(c)] for c in cells]


def learn(run, model, root, depth, rho, grid, seed, accept, scale_p=0.):
    """Level 3 on the root, then splits breadth first (Level 1).

    accept="local": a split is accepted when the children's local costs add up to less than rho times
    the parent's. accept="global": when the global solve with the cell replaced by its children gives a
    J below rho times the J of the current partition. Splits of one level are judged against the same base.
    """
    local = level3(run, model, [root], grid, seed, f"{model}, level 0")

    def as_leaves(cells):
        return leaf_alphas(cells, local, root, grid, scale_p)

    leaves, decisions, frontier = [], [], [root]
    while frontier:
        leaves += [c for c in frontier if c.level >= depth]
        parents = [c for c in frontier if c.level < depth]
        if not parents:
            break
        level = parents[0].level + 1
        kids = {c: children(c) for c in parents}
        local.update(level3(run, model, [k for c in parents for k in kids[c]], grid, seed, f"{model}, level {level}"))
        if accept == "global":
            base = leaves + parents
            scored = run([task("global", model, root, seed, leaves=as_leaves(base))]
                         + [task("global", model, root, seed, leaves=as_leaves([x for x in base if x != c] + kids[c]))
                            for c in parents], f"{model}, level {level}, global acceptance")
            before = {c: scored[0]["loss"] for c in parents}
            after = {c: r["loss"] for c, r in zip(parents, scored[1:])}
        else:
            before = {c: local[c]["loss"] for c in parents}
            after = {c: sum(local[k]["loss"] for k in kids[c]) for c in parents}
        frontier = []
        for c in parents:
            accepted = after[c] < rho * before[c]
            decisions.append(dict(cell=list(vars(c).values()), before=before[c], after=after[c], accepted=accepted))
            if accepted:
                frontier += kids[c]
            else:
                leaves.append(c)
    return dict(root=local[root], leaves=as_leaves(leaves), decisions=decisions, scale_p=scale_p,
                boundary_cells=sum(local[c]["boundary"] for c in leaves),
                unconverged_cells=sum(not local[c]["converged"] for c in leaves))


def prune(run, model, root, depth, rho, grid, seed, scale_p=0.):
    """Level 1 bottom up: Level 3 on every cell to depth, then, for the levels depth-1, ..., 0, the
    subdivision of a cell is kept when the global J is below rho times the J with the cell merged.
    Decisions: "before" is J with the cell as one leaf, "after" J with it subdivided."""
    tree = [[root]]
    for _ in range(depth):
        tree.append([k for c in tree[-1] for k in children(c)])
    local = level3(run, model, [c for cells in tree for c in cells], grid, seed, f"{model}, levels 0-{depth}")

    def inside(q, c):
        return c.t0 <= q.t0 and q.t1 <= c.t1 and c.y0 <= q.y0 and q.y1 <= c.y1 and c.x0 <= q.x0 and q.x1 <= c.x1

    def merged(cells, c):
        return sorted([q for q in cells if not inside(q, c)] + [c])  # sorted: the same partition, the same key

    leaves, decisions = sorted(tree[-1]), []
    for level in range(depth - 1, -1, -1):
        scored = run([task("global", model, root, seed, leaves=leaf_alphas(leaves, local, root, grid, scale_p))]
                     + [task("global", model, root, seed, leaves=leaf_alphas(merged(leaves, c), local, root, grid, scale_p))
                        for c in tree[level]], f"{model}, pruning level {level}, global acceptance")
        for c, r in zip(tree[level], scored[1:]):
            kept = scored[0]["loss"] < rho * r["loss"]
            decisions.append(dict(cell=list(vars(c).values()), before=r["loss"], after=scored[0]["loss"], accepted=kept))
            if not kept:
                leaves = merged(leaves, c)
    return dict(root=local[root], leaves=leaf_alphas(leaves, local, root, grid, scale_p), decisions=decisions,
                scale_p=scale_p, boundary_cells=sum(local[c]["boundary"] for c in leaves),
                unconverged_cells=sum(not local[c]["converged"] for c in leaves))


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sequence", help="a folder of out/ made by sequences.py")
    p.add_argument("--crop", type=int, default=256, help="centred crop of the sequence")
    p.add_argument("--frames", type=int, default=9, help="first frames used; frames-1 a power of two")
    p.add_argument("--depth", type=int, default=3, help="depth of trilevel-local and trilevel-global")
    p.add_argument("--rho", type=float, default=1.)
    p.add_argument("--alpha-min", type=float, default=5e-5)
    p.add_argument("--alpha-max", type=float, default=1.28e-2)
    p.add_argument("--alphas", type=int, default=9, help="log-spaced grid points (9: ratio 2 by default)")
    p.add_argument("--tol", type=float, default=1e-5, help="scaled PDHG residual limit")
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--scale-p", type=float, default=.63, help="exponent p of c_Q")
    p.add_argument("--scale-depth", type=int, default=2, help="depth of trilevel-scaled and trilevel-pruned")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    a = p.parse_args()

    path = ROOT / "out" / a.sequence / "sequence.npz"
    if not path.exists():
        p.error(f"{path} not found: run sequences.py first")
    with np.load(path) as z:
        n, nt_full, design_seed = z["u"].shape[1], z["u"].shape[0], int(z["seed"])
        h = float(z["hx"])
    crop, nt = a.crop, a.frames
    if (a.depth < 0 or crop > n or crop & (crop - 1) or crop >> max(a.depth, a.scale_depth) < 8 or not 2 <= nt <= nt_full
            or (nt - 1) & (nt - 2)):
        p.error("use a power-of-two crop with cells of at least 8 px at the final depth, and 2^k+1 frames")
    grid = [float(x) for x in np.geomspace(a.alpha_min, a.alpha_max, a.alphas)]

    out = ROOT / "out" / a.sequence / f"exp_{crop}x{nt}"
    out.mkdir(parents=True, exist_ok=True)
    solver = dict(tol=a.tol, max_iter=a.max_iter, kappa=1.)  # these change the solves themselves
    settings_path = out / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != solver:
        p.error(f"{out} holds solves with other solver settings ({settings_path.read_text()}); move it or keep them")
    settings_path.write_text(json.dumps(solver))
    cfg = dict(kappa=1., hx=h, hy=h, ht=1., max_iterations=a.max_iter, min_iterations=10,
               tolerance=a.tol, absolute_tolerance=a.tol * 1e-3)
    root = DyadicCell.root((nt, crop, crop))
    print(f"{a.sequence}: {crop}x{crop}, {nt} frames, depth {a.depth}, alpha grid {grid[0]:.2e}..{grid[-1]:.2e} "
          f"({len(grid)}), tol {a.tol:g}, p {a.scale_p:g}, {a.workers} workers -> {out}", flush=True)

    with ProcessPoolExecutor(a.workers, initializer=init_worker, initargs=(str(path), crop, nt, cfg)) as pool:
        run = Runner(pool, out / "tasks.jsonl")
        learned = {m: {acc: learn(run, m, root, a.depth, a.rho, grid, design_seed, acc) for acc in ACCEPTS}
                   for m in MODELS}
        learned["tvtv"]["scaled"] = learn(run, "tvtv", root, a.scale_depth, a.rho, grid, design_seed, "global",
                                          scale_p=a.scale_p)
        learned["tvtv"]["pruned"] = prune(run, "tvtv", root, a.scale_depth, a.rho, grid, design_seed,
                                          scale_p=a.scale_p)

        def specs(m):  # (method, task arguments); the root alpha is the same for every rule
            return ([("bilevel", dict(alpha=learned[m]["local"]["root"]["alpha"]))]
                    + [(f"trilevel-{acc}", dict(leaves=lm["leaves"])) for acc, lm in learned[m].items()])

        scale = learned["tvtv"]["local"]["root"]["alpha"] / learned["frames"]["local"]["root"]["alpha"]
        transfer = [[c, al * scale] for c, al in learned["frames"]["global"]["leaves"]]
        evals = []
        for m in MODELS:
            for seed in (design_seed, *VALIDATION_SEEDS):
                for method, kw in specs(m):
                    save = str(out / f"u_{m}_{method}.npy") if seed == design_seed else None
                    evals.append(task("global", m, root, seed, save=save, method=method, **kw))
        for seed in (design_seed, *VALIDATION_SEEDS):
            save = str(out / "u_tvtv_transfer-frames.npy") if seed == design_seed else None
            evals.append(task("global", "tvtv", root, seed, leaves=transfer, save=save, method="transfer-frames"))
        results = run(evals, "evaluation")

    (out / "summary.json").write_text(json.dumps(dict(
        sequence=a.sequence, crop=crop, frames=nt, depth=a.depth, rho=a.rho, grid=grid, solver=solver,
        design_seed=design_seed, validation_seeds=VALIDATION_SEEDS, learned=learned,
        evaluation=[{k: v for k, v in r.items() if k not in ("leaves", "save")} for r in results]), indent=1))

    # ---------------------------------------------------------------- report
    for m in MODELS:
        print(f"\n{m}: root (bilevel) alpha {learned[m]['local']['root']['alpha']:.3e}")
        for acc, lm in learned[m].items():
            print(f"  {acc}: {len(lm['leaves'])} leaves, {sum(d['accepted'] for d in lm['decisions'])}"
                  f"/{len(lm['decisions'])} splits accepted; leaves with alpha at the grid end: {lm['boundary_cells']}, "
                  f"with unconverged solves: {lm['unconverged_cells']}")
    print(f"\n{'model':<7} {'method':<16} {'seed':>5} {'J':>11} {'PSNR':>7} {'SSIM':>7} {'iters':>6} {'conv':>5}")
    for r in results:
        print(f"{r['model']:<7} {r['method']:<16} {r['seed']:>5} {r['loss']:11.5e} {r['psnr']:7.2f} {r['ssim']:7.4f} "
              f"{r['iterations']:6d} {str(r['converged']):>5}")

    def mean(model, method, field="loss"):
        vals = [r[field] for r in results
                if r["model"] == model and r["method"] == method and r["seed"] in VALIDATION_SEEDS]
        return vals if field == "parts" else float(np.mean(vals))

    def methods(model):  # evaluated methods in order, bilevel first
        return list(dict.fromkeys(r["method"] for r in results if r["model"] == model))

    print("\nvalidation means (fresh noise); percentages: change of J against bilevel, positive = better:")
    for m in MODELS:
        b = mean(m, "bilevel")
        for method in methods(m):
            t = mean(m, method)
            print(f"  {m:<7} {method:<16} J {t:.5e} ({100 * (1 - t / b):+.2f}%), PSNR {mean(m, method, 'psnr'):.2f}, "
                  f"SSIM {mean(m, method, 'ssim'):.4f}")
    for method in METHODS:
        print(f"  tvtv against frames, {method}: J {100 * (1 - mean('tvtv', method) / mean('frames', method)):+.2f}%")
    print("  J by zone and half against bilevel (positive: better):")
    for m in MODELS:
        bp = mean(m, "bilevel", "parts")
        for method in methods(m)[1:]:
            tp = mean(m, method, "parts")
            gains = {k: 100 * (1 - np.mean([x[k] for x in tp]) / np.mean([x[k] for x in bp])) for k in bp[0]}
            print(f"    {m:<7} {method:<16} " + ", ".join(f"{k} {g:+.1f}%" for k, g in gains.items()))
    print(f"\noutputs in {out}: summary.json, u_*.npy, tasks.jsonl")


if __name__ == "__main__":
    main()
