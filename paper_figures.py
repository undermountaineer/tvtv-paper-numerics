#!/usr/bin/env python3
"""The figures and tables of the numerical section of the paper, from the results in out/; nothing is solved.

    python paper_figures.py                # Urban2, as in the paper
    python paper_figures.py RubberWhale    # the figure for another sequence (the tables do not change)

Writes out/fig_spotlight_partition.pdf (sigma, the learned alpha and the partition at the first and last
frames) and prints the rows of the two tables in LaTeX.
Each row: for TV-TV, J with the single alpha and with the own partition (units of 1e-2), the gain of the own
partition and of the partition transferred from frames; for frames, the same without the transfer.
J: mean over the three fresh noise draws. Gains: change of J against the single alpha of the same model.
The PSNR of TV-TV, quoted in the text, is printed as LaTeX comments after the rows of tab: sequences.
The figure needs out/<sequence>-spotlight/sequence.npz, made by sequences.py.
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
OWN = "trilevel-pruned"  # the own partition of the paper: scaled Level 3 with p = 0.63, depth 2, merged
#                          bottom up ("merging" in the paper, "pruned" in the code)
SEQUENCES = ("RubberWhale", "Grove2", "Urban2", "Dimetrodon", "Hydrangea")
SCENARIOS = (  # (row label, folder in out/); None: \hline. The levels of sigma are in the text, not the table.
    ("spotlight", "RubberWhale-spotlight"),
    ("spread", "RubberWhale-spread"),
    None,
    ("contrast", "RubberWhale-contrast"),
    ("sectors", "RubberWhale"),
    None,
    ("constant, RMS", "RubberWhale-spotlight-flat"),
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


def loss(s, model, method):
    return f"{100 * means(s, model, method)['loss']:.3f}"  # J in units of 1e-2


def row(label, s):
    return (f"{label} & {loss(s, 'tvtv', 'bilevel')} & {loss(s, 'tvtv', OWN)} & {gain(s, 'tvtv', OWN)} & "
            f"{gain(s, 'tvtv', 'transfer-frames')} & & {loss(s, 'frames', 'bilevel')} & "
            f"{loss(s, 'frames', 'trilevel-global')} & {gain(s, 'frames', 'trilevel-global')} \\\\")


def table_sequences():
    psnr = []
    for name in SEQUENCES:
        s = load(f"{name}-spotlight")
        print(row(name, s))
        b, t = means(s, "tvtv", "bilevel"), means(s, "tvtv", OWN)
        psnr.append(f"% {name}: PSNR of TV-TV {b['psnr']:.2f} -> {t['psnr']:.2f} ({t['psnr'] - b['psnr']:+.2f} dB)")
    print("\n".join(psnr))


def table_scenarios():
    for r in SCENARIOS:
        print("\\hline" if r is None else row(r[0], load(r[1])))


def noise_level(folder, s):
    """sigma, cropped exactly as noisy() in experiment.py."""
    with np.load(ROOT / "out" / folder / "sequence.npz") as z:
        sigma = z["sigma"]
    crop, o = s["crop"], (sigma.shape[1] - s["crop"]) // 2
    return sigma[:s["frames"], o:o + crop, o:o + crop]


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


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8})
    folder = f"{sys.argv[1] if len(sys.argv) > 1 else 'Urban2'}-spotlight"
    s = load(folder)
    figure_partition(s, noise_level(folder, s))
    print(f"{folder}: figure in {OUT}\n\ntab: sequences")
    table_sequences()
    print("\ntab: scenarios")
    table_scenarios()
