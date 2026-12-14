#!/usr/bin/env python3
"""The figures and tables of the numerical section of the paper, from the results in out/; nothing is solved.

    python paper_figures.py           # RubberWhale, as in the paper
    python paper_figures.py Urban2    # the two figures for another sequence (the tables do not change)

Writes out/fig_spotlight_partition.pdf (sigma, the learned alpha and the partition at the first and last
frames) and out/fig_spotlight_frame.pdf (middle frame: data, ground truth, and reconstruction and error with
a single alpha and with the learned partition), and prints the rows of the two tables in LaTeX.
Gains: change of J against the single alpha of the same model, mean over the three fresh noise draws.
The figures need out/<sequence>-spotlight/sequence.npz, made by sequences.py.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
OWN = "trilevel-pruned"  # the own partition of the paper: scaled Level 3 with p = 0.63, pruning, depth 2
SEQUENCES = ("RubberWhale", "Grove2", "Urban2", "Dimetrodon", "Hydrangea")
SCENARIOS = (  # (row label, folder in out/); None: \hline
    ("spotlight", "RubberWhale-spotlight"),
    ("spread: $(0.02,0.02,0.2)\\to(0.02,0.2,0.2)$", "RubberWhale-spread"),
    None,
    ("contrast: $(0.02,0.04,0.2)\\to(0.02,0.2,0.04)$", "RubberWhale-contrast"),
    ("sectors: $(0.02,0.06,0.16)\\to(0.02,0.16,0.06)$", "RubberWhale"),
    None,
    ("constant, RMS of spotlight", "RubberWhale-spotlight-flat"),
    ("constant, $\\sigma=0.1$", "RubberWhale-homogeneous"),
)


def load(folder):
    """summary.json of the p = 0.63 run (exp_256x9_p0.5 holds the p = 1/2 runs)."""
    s = json.loads((ROOT / "out" / folder / "exp_256x9" / "summary.json").read_text())
    assert s["learned"]["tvtv"]["pruned"]["scale_p"] == 0.63, f"{folder}: not the p = 0.63 run"
    return s


def means(s, model, method):
    rows = [r for r in s["evaluation"]
            if r["model"] == model and r["method"] == method and r["seed"] in s["validation_seeds"]]
    assert len(rows) == len(s["validation_seeds"]), f"{s['sequence']}: {model} {method} not evaluated"
    return {k: float(np.mean([r[k] for r in rows])) for k in ("loss", "psnr", "ssim")}


def gain(s, model, method):
    g = 100 * (1 - means(s, model, method)["loss"] / means(s, model, "bilevel")["loss"])
    return f"${round(g, 1) + 0.0:.1f}\\%$"  # + 0.0 turns -0.0 into 0.0


def table_sequences():
    for name in SEQUENCES:
        s = load(f"{name}-spotlight")
        b, t = means(s, "tvtv", "bilevel"), means(s, "tvtv", OWN)
        print(f"{name} & {gain(s, 'tvtv', OWN)} & {gain(s, 'tvtv', 'transfer-frames')} & "
              f"{gain(s, 'frames', 'trilevel-global')} & ${b['psnr']:.2f}\\to{t['psnr']:.2f}$ & "
              f"${b['ssim']:.3f}\\to{t['ssim']:.3f}$ \\\\")


def table_scenarios():
    for row in SCENARIOS:
        if row is None:
            print("\\hline")
            continue
        label, folder = row
        s = load(folder)
        local, glob = gain(s, "tvtv", "trilevel-local"), gain(s, "tvtv", "trilevel-global")
        stated = local if local == glob else f"{local} / {glob}"  # one column for both rules
        print(f"{label} & {stated} & {gain(s, 'tvtv', 'trilevel-scaled')} & {gain(s, 'tvtv', OWN)} & "
              f"{gain(s, 'tvtv', 'transfer-frames')} & {gain(s, 'frames', 'trilevel-global')} \\\\")


def sequence(folder, s):
    """Clean frames, sigma and the design data, drawn and cropped exactly as noisy() in experiment.py."""
    with np.load(ROOT / "out" / folder / "sequence.npz") as z:
        u, sigma = z["u"], z["sigma"]
    crop, o = s["crop"], (u.shape[1] - s["crop"]) // 2
    window = np.s_[:s["frames"], o:o + crop, o:o + crop]
    f = u + sigma * np.random.default_rng(s["design_seed"]).normal(size=u.shape)
    return u[window], sigma[window], f[window]


def leaves_on(leaves, k, nt):
    """(alpha, y0, y1, x0, x1) of the leaves on frame k. A leaf [level, t0, t1, y0, y1, x0, x1] spans the
    intervals t0..t1-1, interval j joining frames j and j+1; frame k is taken on interval k (the last
    frame on the last interval), which is exact at the first and last frames."""
    j = min(k, nt - 2)
    return [(a, y0, y1, x0, x1) for (_, t0, t1, y0, y1, x0, x1), a in leaves if t0 <= j < t1]


def figure_partition(s, sigma):
    nt, crop, frames = s["frames"], s["crop"], (0, s["frames"] - 1)
    leaves = s["learned"]["tvtv"]["pruned"]["leaves"]
    alphas = [a for _, a in leaves]
    fig, ax = plt.subplots(2, 2, figsize=(5.2, 4.8), constrained_layout=True)
    for i, k in enumerate(frames):
        cells = leaves_on(leaves, k, nt)
        amap = np.zeros((crop, crop))
        for a, y0, y1, x0, x1 in cells:
            amap[y0:y1, x0:x1] = a
        assert (amap > 0).all(), f"the leaves do not cover frame {k}"
        im_s = ax[i, 0].imshow(sigma[k], cmap="magma", vmin=sigma[list(frames)].min(), vmax=sigma[list(frames)].max())
        im_a = ax[i, 1].imshow(amap, cmap="viridis", norm=LogNorm(min(alphas), max(alphas)), interpolation="nearest")
        for _, y0, y1, x0, x1 in cells:
            ax[i, 1].add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, edgecolor="white", lw=.6))
        ax[i, 0].set_ylabel(f"frame {k}")
    ax[0, 0].set_title(r"noise level $\sigma$")
    ax[0, 1].set_title(r"learned $\alpha$ and partition")
    for a in ax.flat:
        a.set(xticks=[], yticks=[])
    fig.colorbar(im_s, ax=ax[:, 0], shrink=.8)
    fig.colorbar(im_a, ax=ax[:, 1], shrink=.8)
    fig.savefig(OUT / "fig_spotlight_partition.pdf")
    plt.close(fig)


def figure_frame(s, folder, clean, f):
    k = (s["frames"] - 1) // 2
    u = {}
    for m in ("bilevel", OWN):
        x = np.load(ROOT / "out" / folder / "exp_256x9" / f"u_tvtv_{m}.npy")
        assert x.shape == clean.shape, f"u_tvtv_{m}.npy: shape {x.shape}, expected {clean.shape}"
        u[m] = x[k]
    err = {m: np.abs(x - clean[k]) for m, x in u.items()}
    vmax = max(float(np.percentile(e, 99.5)) for e in err.values())  # as reconstructions.png of experiment.py
    gray = dict(cmap="gray", vmin=0, vmax=1)
    fig, ax = plt.subplots(2, 3, figsize=(6.6, 4.6), constrained_layout=True)
    ax[0, 0].imshow(f[k], **gray)
    ax[0, 0].set_title(f"data, frame {k}")
    ax[1, 0].imshow(clean[k], **gray)
    ax[1, 0].set_title("ground truth")
    for j, (m, title) in enumerate((("bilevel", r"single $\alpha$"), (OWN, "learned partition")), start=1):
        ax[0, j].imshow(u[m], **gray)
        ax[0, j].set_title(title)
        im = ax[1, j].imshow(err[m], cmap="magma", vmin=0, vmax=vmax)
        ax[1, j].set_title(f"error, {title}")
    for a in ax.flat:
        a.set(xticks=[], yticks=[])
    fig.colorbar(im, ax=ax[1, 1:], shrink=.8)
    fig.savefig(OUT / "fig_spotlight_frame.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8})
    folder = f"{sys.argv[1] if len(sys.argv) > 1 else 'RubberWhale'}-spotlight"
    s = load(folder)
    clean, sigma, f = sequence(folder, s)
    figure_partition(s, sigma)
    figure_frame(s, folder, clean, f)
    print(f"{folder}: figures in {OUT}\n\ntab: sequences")
    table_sequences()
    print("\ntab: scenarios")
    table_scenarios()
