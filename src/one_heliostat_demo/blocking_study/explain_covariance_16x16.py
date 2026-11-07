"""Explainer: covariance of a tiny 16x16 flux image, computed by hand, pixel by pixel.

  9_covariance_16x16.png   the intensities, and each pixel's contribution to width^2, height^2 and cross
  (the numbers are also printed to stdout as a table)
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
import gen_kr_dataset as gen  # noqa: E402

OUT = gen._ROOT / "new_outputs" / "BA72" / "sun_size_explained"
# (x, y): intensity; x = column (right), y = row (up); a small spot leaning up-right
SPOT = {(7, 7): 9, (6, 7): 5, (8, 7): 6, (7, 8): 5, (7, 6): 4, (8, 8): 6, (6, 6): 5, (9, 8): 3, (5, 6): 2,
        (8, 9): 2, (6, 5): 2, (9, 9): 2, (5, 5): 1, (6, 8): 2, (8, 6): 2}


def main() -> None:
    img = np.zeros((16, 16))
    for (x, y), v in SPOT.items():
        img[y, x] = v
    ys, xs = np.indices(img.shape)
    total = img.sum()
    w = img / total
    cx, cy = (w * xs).sum(), (w * ys).sum()
    dx, dy = xs - cx, ys - cy
    parts = {"xx": w * dx * dx, "yy": w * dy * dy, "xy": w * dx * dy}

    print(f"total intensity {total:.0f}; centroid cx = {cx:.3f}, cy = {cy:.3f}")
    print(f"{'x':>3} {'y':>3} {'I':>3} {'w=I/total':>9} {'x-cx':>7} {'y-cy':>7} {'w(x-cx)^2':>10} {'w(y-cy)^2':>10} "
          f"{'w(x-cx)(y-cy)':>14}")
    for (x, y), v in sorted(SPOT.items(), key=lambda kv: (-kv[0][1], kv[0][0])):
        print(f"{x:3d} {y:3d} {v:3d} {w[y, x]:9.4f} {dx[y, x]:+7.3f} {dy[y, x]:+7.3f} {parts['xx'][y, x]:10.4f} "
              f"{parts['yy'][y, x]:10.4f} {parts['xy'][y, x]:+14.4f}")
    print(f"sums: width^2 {parts['xx'].sum():.4f}  height^2 {parts['yy'].sum():.4f}  cross {parts['xy'].sum():+.4f}  "
          f"variance {parts['xx'].sum() + parts['yy'].sum():.4f} (pixel^2)")

    fig, axes = plt.subplots(2, 2, figsize=(15, 15))
    axes = axes.ravel()
    panels = [(img, "1. intensity I of each pixel\n"
                    f"total = {total:.0f}; centroid (+) cx = {cx:.2f}, cy = {cy:.2f}", "inferno", "{:.0f}", False),
              (parts["xx"], f"2. w·(x - cx)²  per pixel\nsum = width² = {parts['xx'].sum():.3f} px²", "viridis",
               "{:.2f}", False),
              (parts["yy"], f"3. w·(y - cy)²  per pixel\nsum = height² = {parts['yy'].sum():.3f} px²", "viridis",
               "{:.2f}", False),
              (parts["xy"], f"4. w·(x - cx)·(y - cy)  per pixel\nsum = cross = {parts['xy'].sum():+.3f} px²",
               "RdBu_r", "{:+.2f}", True)]
    for ax, (m, title, cmap, fmt, signed) in zip(axes, panels):
        mask = img > 0
        if signed:
            lim = np.abs(m).max()
            ax.imshow(np.where(mask, m, np.nan), origin="lower", cmap=cmap, vmin=-lim, vmax=lim)
        else:
            ax.imshow(np.where(mask, m, np.nan), origin="lower", cmap=cmap, vmin=0)
        for (x, y) in SPOT:
            val = m[y, x]
            dark = (not signed) and val < 0.55 * m.max()
            ax.text(x, y, fmt.format(val), ha="center", va="center", fontsize=11,
                    color="w" if dark and cmap == "viridis" else ("w" if cmap == "inferno" and val < 6 else "k"))
        ax.plot(cx, cy, "+", color="c", ms=16, mew=2.5)
        ax.axvline(cx, color="c", lw=0.8, ls="--")
        ax.axhline(cy, color="c", lw=0.8, ls="--")
        ax.set_xticks(range(16))
        ax.set_yticks(range(16))
        ax.set_xticks(np.arange(-0.5, 16), minor=True)
        ax.set_yticks(np.arange(-0.5, 16), minor=True)
        ax.grid(which="minor", color="0.85", lw=0.5)
        ax.tick_params(which="minor", length=0, labelsize=7)
        ax.tick_params(labelsize=10)
        ax.set_facecolor("black" if cmap == "inferno" else "white")
        ax.set_xlabel("x = column (right)")
        ax.set_xlim(2.5, 12.5)
        ax.set_ylim(2.5, 12.5)
        ax.set_ylabel("y = row (up)")
        ax.set_title(title, fontsize=12)
    fig.text(0.5, 0.005, "zoomed on rows/columns 3-12 of the 16x16 image; all other pixels have I = 0 and add nothing",
             ha="center", fontsize=11)
    c = np.array([[parts["xx"].sum(), parts["xy"].sum()], [parts["xy"].sum(), parts["yy"].sum()]])
    fig.suptitle(f"16x16 example.   w = I / {total:.0f}.   Covariance = [[width², cross], [cross, height²]] = "
                 f"[[{c[0, 0]:.3f}, {c[0, 1]:+.3f}], [{c[1, 0]:+.3f}, {c[1, 1]:.3f}]] px²\n"
                 f"variance = {c[0, 0]:.3f} + {c[1, 1]:.3f} = {np.trace(c):.3f} px²",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(OUT / "9_covariance_16x16.png", dpi=130)


if __name__ == "__main__":
    main()
