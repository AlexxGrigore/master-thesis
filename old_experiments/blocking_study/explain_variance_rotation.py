"""Explainer: the same spot at 0 and 45 degrees; width^2, height^2, cross change, the variance does not.

  8_variance_rotation.png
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
from blocking_detection_features import ShapeDescriptor  # noqa: E402
from explain_sun_variance_ba72 import _ellipse  # noqa: E402

OUT = gen._ROOT / "new_outputs" / "BA72" / "sun_size_explained"
W, H = 8.0, 8.0
SX, SY = 1.0, 0.7  # standard deviations of the unrotated spot [m]


def spot(theta_deg: float) -> np.ndarray:
    x, y = np.meshgrid(np.linspace(-W / 2, W / 2, 161), np.linspace(-H / 2, H / 2, 161))
    t = np.radians(theta_deg)
    u, v = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)  # coordinates along the spot's own axes
    return np.exp(-0.5 * ((u / SX) ** 2 + (v / SY) ** 2))


def main() -> None:
    fig, axes = plt.subplots(2, 5, figsize=(22, 9.6), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.15]})
    ext = (-W / 2, W / 2, -H / 2, H / 2)
    vmax = None
    for row, theta in enumerate((0, 45)):
        d = ShapeDescriptor(spot(theta), W, H)
        dx, dy = d.x - d.mu[0], d.y - d.mu[1]
        maps = [d.img * dx * dx, d.img * dy * dy, d.img * dx * dy]
        vmax = vmax or max(maps[0].max(), maps[1].max())
        lim = vmax / 2
        ax = axes[row, 0]
        ax.imshow(d.img, origin="lower", extent=ext, cmap="inferno")
        _ellipse(ax, d, "w")
        ax.set_title(f"flux, spot rotated {theta}°\n(weights: intensity / total intensity)", fontsize=11)
        ax.set_ylabel("up [m]")
        names = ["weight · (x - cx)²\nsum = width²", "weight · (y - cy)²\nsum = height²",
                 "weight · (x - cx)(y - cy)\nsum = cross"]
        for k in range(3):
            ax = axes[row, k + 1]
            if k < 2:
                ax.imshow(maps[k], origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=vmax)
            else:
                ax.imshow(maps[k], origin="lower", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_title(f"{names[k]} = {maps[k].sum():.3f} m²", fontsize=11)
        for ax in axes[row, :4]:
            if row == 1:
                ax.set_xlabel("right [m]")
        c = d.cov
        ax = axes[row, 4]
        ax.axis("off")
        ev = np.sqrt(np.linalg.eigvalsh(c))[::-1]
        ax.text(0.0, 0.95,
                f"rotated {theta}°\n\n"
                f"1. weights  w = I / sum(I)          (sum w = 1)\n"
                f"2. centroid cx = sum w·x = {d.mu[0]:+.2f} m\n"
                f"            cy = sum w·y = {d.mu[1]:+.2f} m\n"
                f"3. width²   = sum w·(x-cx)²      = {c[0, 0]:.3f} m²\n"
                f"   height²  = sum w·(y-cy)²      = {c[1, 1]:.3f} m²\n"
                f"   cross    = sum w·(x-cx)(y-cy) = {c[0, 1]:+.3f} m²\n\n"
                f"4. VARIANCE = width² + height²\n"
                f"            = {c[0, 0]:.3f} + {c[1, 1]:.3f} = {c[0, 0] + c[1, 1]:.3f} m²\n\n"
                f"   ellipse's own axes: {ev[0]:.2f} m and {ev[1]:.2f} m",
                transform=ax.transAxes, va="top", family="monospace", fontsize=11)
    fig.suptitle("The same spot, rotated: width², height² and cross change, the variance (their size sum) "
                 "does not", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "8_variance_rotation.png", dpi=130)


if __name__ == "__main__":
    main()
