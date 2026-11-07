"""Explainer: the covariance is a 2x2 matrix; each of its entries is the SUM of a per-pixel map.

  7_covariance_maps.png   a simulated BA72 photo, the three per-pixel contribution maps
                          (weight*(x-cx)^2, weight*(y-cy)^2, weight*(x-cx)*(y-cy)) and the 2x2 matrix they sum to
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
import gen_study_dataset as gsd  # noqa: E402
import sunblock_pipeline_ba72 as sp  # noqa: E402
from blocking_detection_features import ShapeDescriptor  # noqa: E402
from blocking_detection_flux_ladder import LadderRenderer  # noqa: E402
from explain_sun_variance_ba72 import _ellipse  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402

OUT = gen._ROOT / "new_outputs" / "BA72" / "sun_size_explained"
PHOTO = 3


def main() -> None:
    d = sp.data_dir() / "dataset" / "train" / bm.HID / f"{PHOTO:04d}"
    cal = json.loads((d / "calibration_properties.json").read_text())
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    w, h = target_plate_dimensions(r.scenario, int(cal["target_area_index"]))
    photo = np.flipud(np.asarray(Image.open(d / "flux_image.png"), dtype=float) / 255.0).copy()
    s = ShapeDescriptor(photo, w, h)
    dx, dy = s.x - s.mu[0], s.y - s.mu[1]
    maps = {"xx": s.img * dx * dx, "yy": s.img * dy * dy, "xy": s.img * dx * dy}
    ext = (-w / 2, w / 2, -h / 2, h / 2)

    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(2, 6)
    slots = [gs[0, 0:3], gs[1, 0:2], gs[1, 2:4], gs[1, 4:6], gs[0, 3:6]]
    ax = fig.add_subplot(slots[0])
    ax.imshow(s.img, origin="lower", extent=ext, cmap="inferno")
    _ellipse(ax, s, "w")
    ax.set_title(f"photo #{PHOTO}: weight of each pixel\n(brightness, all weights sum to 1)", fontsize=10)
    ax.set_xlabel("right [m]")
    ax.set_ylabel("up [m]")
    vmax = max(maps["xx"].max(), maps["yy"].max())
    titles = {"xx": "weight · (x - cx)²\nsums to width²", "yy": "weight · (y - cy)²\nsums to height²",
              "xy": "weight · (x - cx) · (y - cy)\nsums to cross   (red +, blue -)"}
    for k, key in enumerate(("xx", "yy", "xy"), start=1):
        ax = fig.add_subplot(slots[k])
        if key == "xy":
            lim = np.abs(maps[key]).max()
            im = ax.imshow(maps[key], origin="lower", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim)
        else:
            im = ax.imshow(maps[key], origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=vmax)
        ax.axvline(s.mu[0], color="w", lw=0.8, ls="--")
        ax.axhline(s.mu[1], color="w", lw=0.8, ls="--")
        ax.set_title(f"{titles[key]} = {maps[key].sum():+.3f} m²", fontsize=11)
        ax.set_xlabel("right [m]")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="m² per pixel")
    ax = fig.add_subplot(slots[4])
    c = s.cov
    ax.imshow(c, cmap="viridis", vmin=0, vmax=c.max())
    for i in range(2):
        for j in range(2):
            name = [["width²", "cross"], ["cross", "height²"]][i][j]
            ax.text(j, i, f"{name}\n{c[i, j]:.3f} m²", ha="center", va="center", fontsize=12,
                    color="w" if c[i, j] < 0.6 * c.max() else "k")
    ax.set_xticks([0, 1], ["x (right)", "y (up)"])
    ax.set_yticks([0, 1], ["x (right)", "y (up)"])
    ax.set_title("the covariance matrix: 4 numbers\n(3 different ones), one per image", fontsize=10)
    ax.text(0.5, -0.2, f"variance (size) = width² + height² = {c[0, 0] + c[1, 1]:.3f} m²\n"
                        f"= the sum of the two diagonal entries (one number)", transform=ax.transAxes,
            ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "7_covariance_maps.png", dpi=140)


if __name__ == "__main__":
    main()
