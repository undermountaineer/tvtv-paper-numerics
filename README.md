# tvtv-paper-numerics

Code for the numerical experiments of the paper

> V. Pallardó-Julià, T. Unterberger, *Optimal dyadic partitions for parameter learning in motion-compensated
> denoising and inpainting*, 2026 (arXiv: to be added).

It denoises image sequences with TV–TV: a spatial total variation weighted by a parameter α(t, x), an L¹
penalty on the optical-flow equation with the known motion, and a fidelity term with power 3/2. α is learned
from one noisy training sequence, either as a single value (bilevel) or piecewise constant on a dyadic
partition of space-time (the three-level scheme of the paper: Level 3 learns α on each cell, Level 2
reconstructs with the assembled weight, Level 1 chooses the partition), and the two are compared on fresh
noise. TV on each frame separately is the baseline. The data are five Middlebury sequences, built as in Burger,
Dirks and Schönlieb (2018), with Gaussian noise whose level varies in space and time.

## Requirements

Python 3.12 with numpy, scipy, matplotlib and pillow, at the versions of the computations in the paper:

```
pip install -r requirements.txt
```

The test sequences come from the [Middlebury optical flow data](https://vision.middlebury.edu/flow/data/),
which are not redistributed here. Download `other-gray-twoframes.zip` (gray-level images, two frames) and
`other-gt-flow.zip` (ground-truth flow) and unpack them:

```
unzip other-gray-twoframes.zip -d data/middlebury
unzip other-gt-flow.zip -d data/middlebury
```

## Files

- `tvtv_numerics/`: the solvers. PDHG for TV–TV with known motion and for TV on each frame, with a weight map
  α; dyadic space-time cells.
- `sequences.py`: the test sequences and their noise, in `out/<sequence>[-<noise>]/sequence.npz`.
- `experiment.py`: learning α with one value and with dyadic partitions, for both models, and the evaluation
  on fresh noise. Results in `out/<run>/exp_256x9/`.
- `paper_figures.py`: the figures and the rows of the tables of the paper, from `out/`, in seconds.
- `tests/`: `python -m unittest discover -s tests -v`.
- `out/`: the results used in the paper: `summary.json` of each run (learned partitions and α, losses, PSNR
  and SSIM on fresh noise), and the two reconstructions shown in the figure of the middle frame.

## Reproducing the paper

| Paper (section «Numerical experiments») | Runs (`experiment.py`) | Time |
|---|---|---|
| Table: spotlight noise on the five sequences | `RubberWhale-spotlight`, `Grove2-spotlight`, `Urban2-spotlight`, `Dimetrodon-spotlight`, `Hydrangea-spotlight` | 12–18 hours each |
| Table: noise scenarios on RubberWhale | `RubberWhale-spotlight`, `RubberWhale-spread`, `RubberWhale-contrast`, `RubberWhale` (sectors), `RubberWhale-spotlight-flat`, `RubberWhale-homogeneous` | 12–18 hours each |
| Figure: spotlight noise, learned α and partition (`fig_spotlight_partition.pdf`) | `RubberWhale-spotlight` | |
| Figure: the middle frame (`fig_spotlight_frame.pdf`) | `RubberWhale-spotlight` | |

```
python sequences.py --noise spotlight                       # the five sequences with spotlight noise
python sequences.py --sequences RubberWhale                 # sectors noise, in out/RubberWhale
python sequences.py --sequences RubberWhale --noise spread  # likewise contrast, homogeneous, spotlight-flat
python experiment.py RubberWhale-spotlight --workers 6      # one run
python paper_figures.py                                     # figures and table rows from out/
```

The figures need only `sequences.py --sequences RubberWhale --noise spotlight` and the results in `out/`;
the tables need only `out/`. Times are those of a 6-core desktop computer running four sequences at once.
`experiment.py` keeps every finished solve in `tasks.jsonl` and resumes from it when run again. The
variant p = 1/2 is `--scale-p 0.5`, which writes to the same folder: its results are in
`out/RubberWhale-spotlight/exp_256x9_p0.5/`. A quick test, in minutes:

```
python experiment.py RubberWhale --crop 64 --frames 5 --depth 1 --alphas 5 --tol 1e-4 --workers 2
```

## Citation

```bibtex
@misc{PalUnt26,
  author = {Pallard\'o-Juli\`a, Vicent and Unterberger, Tobias},
  title  = {Optimal dyadic partitions for parameter learning in motion-compensated denoising and inpainting},
  year   = {2026},
  note   = {In preparation},
}
```

## License

MIT, see `LICENSE`.
