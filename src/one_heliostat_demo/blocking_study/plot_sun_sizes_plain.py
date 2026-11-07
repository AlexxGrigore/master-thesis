"""Slide figure: the same simulated BA72 photo (no blocking) rendered with sun sizes 2.4, 3.4 and 4.4 mrad.

Photo #25 of the 3-tilt world, draw 0, true kinematics; mean of 4 renders, training smoothing, then each image
scaled to the same total light and shown on one colour scale (a bigger sun spreads the same light wider).
Output: new_outputs/BA72/blockmix/presentation/fig10_sun_sizes.png
"""

import logging
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
for _p in (str(_here), str(_here.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import blockmix_ba72 as bm  # noqa: E402
import sunblock_pipeline_ba72 as sp  # noqa: E402
from fine_error_learning.pipeline import preprocess_predicted_flux  # noqa: E402

PHOTO, SUNS, SEEDS = 25, (2.4, 3.4, 4.4), 4
# sampling: surface points per facet x rays per point (default 25 x 100, as the datasets); "--fine" = 100 x 20
FINE = "--fine" in sys.argv


def main() -> None:
    logging.disable(logging.WARNING)
    if FINE:
        import gen_kr_dataset as gen
        import gen_study_dataset as gsd
        gen.SURFACE_POINTS_PER_FACET, gsd.N_RAYS = 100, 20
    world = sp.SunVarWorld(0, torch.device("cpu"))
    print("surface points", tuple(world.hg.surface_points.shape), "rays",
          world.scenario.light_sources.light_source_list[0].number_of_rays)
    i = world.boundaries["train"][0] + PHOTO
    imgs = []
    for s in SUNS:
        world.set_sun(s)
        f = np.mean([world.render_tilts(i, None, seed=500 + k)[0] for k in range(SEEDS)], axis=0)
        f = preprocess_predicted_flux(torch.tensor(f).unsqueeze(0), 4.5, 2)[0].numpy()
        imgs.append(f / f.sum())
    for name, own_scale in (("fig10_sun_sizes.png", False), ("fig10_sun_sizes_own_scale.png", True)):
        save(imgs, name.replace(".png", "_100x100_20rays.png") if FINE else name, own_scale)


def save(imgs, name: str, own_scale: bool) -> None:
    """own_scale: each image on its own peak (all equally bright, only the width differs)."""
    vmax = max(im.max() for im in imgs)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6))
    for ax, im, s in zip(axes, imgs, SUNS):
        ax.imshow(im, cmap="inferno", vmin=0, vmax=im.max() if own_scale else vmax)
        ax.set_axis_off()
        ax.text(0.5, -0.05, f"sun size {s} mrad", transform=ax.transAxes, ha="center", va="top", fontsize=15)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.11, wspace=0.05)
    out = bm.gen._ROOT / "new_outputs" / "BA72" / "blockmix" / "presentation" / name
    fig.savefig(out, dpi=150, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
