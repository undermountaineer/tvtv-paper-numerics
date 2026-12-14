#!/usr/bin/env python3
"""Middlebury test sequences in the protocol of Burger, Dirks, Schönlieb (2018, section 5.2), with noise
that varies in space and time.

A real frame and its ground-truth flow, scaled to at most 1 px/frame, give the sequence by cubic
interpolation: frame k is I(x - (k - c) v(x)), with the real frame in the middle (c = (frames-1)/2). The
full image is warped and then cropped to a centred n x n square.

Noise (--noise): Gaussian with a std sigma(t, x) that changes around the middle frame.
  sectors, homogeneous, contrast, spread: three zones (a disc, a ring and the outside) with the levels
      of SCENARIOS, blended smoothly across the borders and in time;
  spotlight: shot noise under a Gaussian spotlight plus ambient light, divided by the illumination;
      the spot shrinks around the middle frame;
  spotlight-flat: the constant std with the same root mean square as spotlight.
The zones also split the loss by region in experiment.py.

    python sequences.py                                             # the five sequences -> out/<sequence>/
    python sequences.py --sequences RubberWhale --noise spotlight   # -> out/RubberWhale-spotlight/
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/middlebury"
BDS_SEQUENCES = ("Dimetrodon", "Grove2", "Hydrangea", "RubberWhale", "Urban2")  # BDS, Table 2
# Std of zones 1, 2, 3 before and after the change in time. "sectors" goes to out/<sequence>, the others to
# out/<sequence>-<scenario>.
SCENARIOS = {
    "sectors": ((.02, .06, .16), (.02, .16, .06)),
    "homogeneous": ((.10,) * 3, (.10,) * 3),
    "contrast": ((.02, .04, .20), (.02, .20, .04)),
    "spread": ((.02, .02, .20), (.02, .20, .20)),
}
# spotlight: std at the centre and far from it, and the radius (fraction of n) where the std is their
# geometric mean, before and after the change: first the borders of the ring, then those of the disc.
SPOTLIGHT_SIGMA, SPOTLIGHT_RADIUS = (.02, .20), (.45, .24)
ZONE_WIDTH_PX = 32.             # 10-90% width of the transition between zones
TIME_WIDTH = 1.5                # 10-90% width of the change in time, in frames
STEP = 2.197                    # 2 atanh(0.8): tanh goes from 10% to 90% over this many units
CENTRE, BORDERS = (.37, .41), (.24, .45)  # centre (x, y) and the radii of the disc and the ring, fractions of n


def read_flo(path):
    """Middlebury .flo: 'PIEH', int32 width and height, then (u, v) float32 pairs row by row."""
    with open(path, "rb") as stream:
        if stream.read(4) != b"PIEH":
            raise ValueError(f"{path} is not a Middlebury .flo file")
        w, h = np.fromfile(stream, "<i4", 2)
        return np.fromfile(stream, "<f4", 2 * w * h).reshape(h, w, 2).astype(float)


def load(name):
    """Frames 10 and 11 in [0, 1], the flow (x, y) in pixels, and the mask of unknown flow, which takes the
    nearest known value."""
    i1, i2 = (np.asarray(Image.open(DATA / "other-data-gray" / name / f"frame{k}.png").convert("L"), float) / 255
              for k in (10, 11))
    flow = read_flo(DATA / "other-gt-flow" / name / "flow10.flo")
    unknown = ~(np.abs(flow) < 1e9).all(-1)
    if unknown.any():
        nearest = distance_transform_edt(unknown, return_distances=False, return_indices=True)
        flow = flow[tuple(nearest)]
    return i1, i2, flow, unknown


def warp(image, flow, k):
    """image(x - k flow(x)) by cubic interpolation, edges replicated."""
    rows, cols = np.mgrid[:image.shape[0], :image.shape[1]].astype(float)
    return map_coordinates(image, (rows - k * flow[..., 1], cols - k * flow[..., 0]), order=3, mode="nearest")


def make_sequence(name, n=256, frames=9):
    """Clean sequence u (frames, n, n) and its constant motion v_px (n, n, 2) in px/frame."""
    i1, i2, flow, unknown = load(name)
    h, w = i1.shape
    if n > min(h, w):
        raise ValueError(f"{name} is {w}x{h}; the crop must fit")
    # Sign check with the unscaled flow: frame11 should match frame10 moved along +flow.
    inner = ~unknown
    inner[:16], inner[-16:], inner[:, :16], inner[:, -16:] = False, False, False, False
    err_plus = np.abs(warp(i1, flow, 1) - i2)[inner].mean()
    err_minus = np.abs(warp(i1, flow, -1) - i2)[inner].mean()
    assert err_plus < err_minus, f"{name}: flow sign check failed ({err_plus:.4f} vs {err_minus:.4f})"

    r0, c0 = (h - n) // 2, (w - n) // 2
    crop = np.s_[r0:r0 + n, c0:c0 + n]
    scale = 1 / np.linalg.norm(flow[crop][~unknown[crop]], axis=-1).max()
    v_px = flow * scale
    centre = (frames - 1) / 2
    u = np.stack([np.clip(warp(i1, v_px, k - centre), 0, 1)[crop] for k in range(frames)])
    return dict(u=u, v_px=v_px[crop], scale=scale, crop=(r0, c0), unknown=unknown[crop])


def step(z, centre, width):
    return .5 * (1 + np.tanh((z - centre) * STEP / width))


def zones(n):
    """Distance s (n, n) to the centre, in pixels, and the borders of the zones: zone 1 is s < first border."""
    c = np.arange(n) + .5
    x, y = np.meshgrid(c, c)
    return np.hypot(x - CENTRE[0] * n, y - CENTRE[1] * n), [b * n for b in BORDERS]


def sigma_field(n, frames, start, end, width_px=ZONE_WIDTH_PX, time_width=TIME_WIDTH):
    """Std (frames, n, n): the three zone levels blended across the borders, from start to end in time."""
    s, (b1, b2) = zones(n)
    s1, s2 = step(s, b1, width_px), step(s, b2, width_px)
    weights = np.stack((1 - s1, s1 - s2, s2))                    # (3, n, n), a partition of unity
    st = step(np.arange(frames), (frames - 1) / 2, time_width)[:, None]
    levels = (1 - st) * np.array(start) + st * np.array(end)     # (frames, 3)
    return np.einsum("tk,kij->tij", levels, weights)


def spotlight_sigma(n, frames, sigma=SPOTLIGHT_SIGMA, radius=SPOTLIGHT_RADIUS, time_width=TIME_WIDTH):
    """Std (frames, n, n) sigma_min / sqrt(I), with the illumination I = q^2 + (1 - q^2) exp(-r^2 / (2 w^2)),
    q = sigma_min / sigma_max and r the distance to the centre. The width w makes the std sqrt(sigma_min
    sigma_max) at the radius R: w = R / sqrt(2 ln((1 + q) / q)); R goes from radius[0] to radius[1]."""
    s_min, s_max = sigma
    q = s_min / s_max
    r, _ = zones(n)
    st = step(np.arange(frames), (frames - 1) / 2, time_width)[:, None, None]
    w = ((1 - st) * radius[0] + st * radius[1]) * n / np.sqrt(2 * np.log((1 + q) / q))
    light = q * q + (1 - q * q) * np.exp(-r ** 2 / (2 * w ** 2))
    return s_min / np.sqrt(light)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sequences", nargs="+", default=BDS_SEQUENCES)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--frames", type=int, default=9, help="9 frames = 8 intervals (dyadic in time)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--noise", choices=[*SCENARIOS, "spotlight", "spotlight-flat"], default="sectors")
    p.add_argument("--force", action="store_true", help="overwrite a sequence that has experiment results")
    a = p.parse_args()
    n, nt = a.size, a.frames

    if a.noise.startswith("spotlight"):
        sigma = spotlight_sigma(n, nt)
        if a.noise == "spotlight-flat":
            sigma = np.full_like(sigma, np.sqrt(np.mean(sigma ** 2)))
    else:
        sigma = sigma_field(n, nt, *SCENARIOS[a.noise])

    for name in a.sequences:
        out = ROOT / "out" / (name if a.noise == "sectors" else f"{name}-{a.noise}")
        # experiment.py caches its solves by task, not by data: new data under old results would mix them.
        if (out / "sequence.npz").exists() and any(out.glob("exp_*")) and not a.force:
            p.error(f"{out} has experiment results (exp_*) computed on its sequence.npz; move them or pass --force")
        seq = make_sequence(name, n, nt)
        u, v_px = seq["u"], seq["v_px"]
        f = u + sigma * np.random.default_rng(a.seed).normal(size=u.shape)
        speed = np.linalg.norm(v_px, axis=-1)
        print(f"{name}: crop {n}x{n} at row/col {seq['crop']}, flow x{seq['scale']:.3f}; motion median "
              f"{np.median(speed):.2f}, max {speed.max():.2f} px/frame; unknown flow {seq['unknown'].mean():.1%}")
        out.mkdir(parents=True, exist_ok=True)
        # Solver units: hx = hy = 1/n, ht = 1; v is constant in time.
        np.savez_compressed(out / "sequence.npz", u=u, f=f, sigma=sigma, v_px=v_px,
                            v=np.broadcast_to(v_px / n, (nt - 1, n, n, 2)).copy(), hx=1 / n, hy=1 / n, ht=1.,
                            scale=seq["scale"], crop=np.array(seq["crop"]), seed=a.seed, noise=a.noise)
        print(f"  -> {out / 'sequence.npz'}")


if __name__ == "__main__":
    main()
