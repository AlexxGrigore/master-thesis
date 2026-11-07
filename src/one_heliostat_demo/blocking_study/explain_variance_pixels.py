"""Explainer: what x is in 'mean of (x - centre)^2' -- every pixel, weighted by its brightness.

  6_variance_from_pixels.png   left: 7-pixel toy row with the arithmetic; right: a real simulated BA72 photo,
                               its brightness, and each pixel's contribution to width^2
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
import blockmix_ba72 as bm  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
import sunblock_pipeline_ba72 as sp  # noqa: E402

OUT = gen._ROOT / "new_outputs" / "BA72" / "sun_size_explained"
PHOTO = 3


def main() -> None:
    fig = plt.figure(figsize=(19, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1])

    # toy row of 7 pixels
    ax = fig.add_subplot(gs[0])
    x = np.arange(-3, 4, dtype=float)
    b = np.array([1, 3, 6, 8, 6, 3, 1], dtype=float)
    w = b / b.sum()
    mu = (w * x).sum()
    contrib = w * (x - mu) ** 2
    ax.bar(x, b, color="#E69F00", width=0.8, label="brightness of each pixel")
    ax.axvline(mu, color="k", lw=1.5, ls="--")
    ax.text(mu + 0.08, 8.6, "centre", fontsize=10)
    for xi, bi, ci in zip(x, b, contrib):
        ax.text(xi, bi + 0.15, f"{bi:.0f}", ha="center", fontsize=10)
        ax.text(xi, -1.3, f"{xi - mu:+.0f}", ha="center", fontsize=10)
        ax.text(xi, -2.5, f"{ci:.2f}", ha="center", fontsize=10, color="#0072B2")
    ax.text(-4.1, -1.3, "x - centre", ha="right", fontsize=10)
    ax.text(-4.1, -2.5, "weight·(x-centre)²", ha="right", fontsize=10, color="#0072B2")
    ax.set_xlim(-4.3, 3.6)
    ax.set_ylim(-3.2, 9.5)
    ax.set_xticks(x, [f"x={v:+.0f}" for v in x])
    ax.set_yticks([])
    ax.set_title(f"a row of 7 pixels.  weight = brightness / total brightness ({b.sum():.0f})\n"
                 f"width² = sum of the blue numbers = {contrib.sum():.2f}   ->   width = {np.sqrt(contrib.sum()):.2f} "
                 f"pixels", fontsize=10)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)

    # a real photo
    d = sp.data_dir() / "dataset" / "train" / bm.HID / f"{PHOTO:04d}"
    img = np.flipud(np.asarray(Image.open(d / "flux_image.png"), dtype=float) / 255.0)
    h, wd = img.shape
    width_m, height_m = 8.0 * (wd - 1) / (wd - 1), 8.0 * (h - 1) / (wd - 1)  # plate scale for display only
    xs = (np.arange(wd) / (wd - 1) - 0.5) * width_m
    ys = (np.arange(h) / (h - 1) - 0.5) * height_m
    X, Y = np.meshgrid(xs, ys)
    W = img / img.sum()
    mx = (W * X).sum()
    C = W * (X - mx) ** 2
    ext = (xs[0], xs[-1], ys[0], ys[-1])
    ax = fig.add_subplot(gs[1])
    ax.imshow(W, origin="lower", extent=ext, cmap="inferno")
    ax.axvline(mx, color="w", ls="--", lw=1)
    ax.set_title("real photo: weight of every pixel (brightness)\nbrightest in the middle", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax = fig.add_subplot(gs[2])
    ax.imshow(C, origin="lower", extent=ext, cmap="Blues")
    ax.axvline(mx, color="k", ls="--", lw=1)
    ax.set_title("each pixel's share of width² = weight · (x - centre)²\nthe middle adds ~0, the flanks carry "
                 "it", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "6_variance_from_pixels.png", dpi=140)


if __name__ == "__main__":
    main()
