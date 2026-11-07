"""Explainer: the same simulated BA72 photo at 0, 10, 20 and 30 % blocking (all three neighbours tilted together).

  new_outputs/BA72/blockmix/presentation/fig5_blocking_levels.png
    row 1: flux images, same colour scale, centroid (+) and covariance ellipse; clean ellipse dashed for reference
    row 2: blocked minus clean (the light that is missing), same colour scale
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
import blockmix_ba72 as bm  # noqa: E402
import sunblock_pipeline_ba72 as sp  # noqa: E402
from blocking_detection_features import ShapeDescriptor  # noqa: E402
from explain_sun_variance_ba72 import _ellipse  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402

OUT = bm.gen._ROOT / "new_outputs" / "BA72" / "blockmix" / "presentation" / "fig5_blocking_levels.png"
PHOTO = 25
LEVELS = (0.0, 10.0, 20.0, 30.0)
SEEDS = 4


def plain(imgs, ext) -> None:
    """Clean version for slides: the four images only, same colour scale, blocking level underneath."""
    vmax = max((d.img * (1 - b / 100)).max() for d, b in imgs)
    fig, axes = plt.subplots(1, len(imgs), figsize=(4 * len(imgs), 3.9))
    for ax, (d, b) in zip(axes, imgs):
        ax.imshow(d.img * (1 - b / 100), origin="lower", extent=ext, cmap="inferno", vmin=0, vmax=vmax)
        ax.set_axis_off()
        ax.text(0.5, -0.06, f"{b:.0f} % blocked", transform=ax.transAxes, ha="center", va="top", fontsize=14)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.1, wspace=0.04)
    fig.savefig(OUT.with_name("fig5_blocking_levels_plain.png"), dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    import logging
    logging.disable(logging.WARNING)
    world = sp.SunVarWorld(0, torch.device("cpu"))
    i = world.boundaries["train"][0] + PHOTO
    rows = world.real_blockers(i)
    sun = json.loads((sp.data_dir() / "truth.json").read_text())[PHOTO]["sun_mrad"]
    world.set_sun(sun)
    w, h = target_plate_dimensions(world.scenario, int(world.targets[i].item()))

    def render(t):
        tilts = None if t is None else {r: t for r in rows}
        out = [world.render_tilts(i, tilts, seed=900 + k) for k in range(SEEDS)]
        return np.flipud(np.mean([o[0] for o in out], axis=0)), float(np.mean([o[1] for o in out])) * 100

    def tilt_for(pct):  # bisection on the common tilt: 1 = stowed (0 %), lower = more blocking
        lo, hi = 0.0, 1.0
        for _ in range(12):
            mid = (lo + hi) / 2
            b = world.render_tilts(i, {r: mid for r in rows}, seed=900)[1] * 100
            lo, hi = (mid, hi) if b > pct else (lo, mid)
        return (lo + hi) / 2

    imgs = []
    for pct in LEVELS:
        f, b = render(None) if pct == 0 else render(tilt_for(pct))
        imgs.append((ShapeDescriptor(f, w, h), b))
    clean = imgs[0][0]
    ext = (-w / 2, w / 2, -h / 2, h / 2)
    plain(imgs, ext)
    vmax = max(d.img.max() for d, _ in imgs)
    fig, axes = plt.subplots(2, 4, figsize=(19, 9.8))
    for k, (d, b) in enumerate(imgs):
        ax = axes[0, k]
        # absolute scale: the blocked images keep their lost light missing (unit sum of the CLEAN image)
        ax.imshow(d.img * (1 - b / 100), origin="lower", extent=ext, cmap="inferno", vmin=0, vmax=vmax)
        _ellipse(ax, d, "w")
        if k:
            _ellipse(ax, clean, "c")
        shift = np.linalg.norm(d.mu - clean.mu) * 100
        tilt = d.cov[0, 1] / np.sqrt(d.cov[0, 0] * d.cov[1, 1])
        ax.set_title(f"{b:.0f} % blocked\ncentroid moved {shift:.0f} cm, size {np.trace(d.cov):.2f} m², "
                     f"lean {tilt:+.2f}", fontsize=11)
        ax = axes[1, k]
        diff = d.img * (1 - b / 100) - clean.img
        lim = vmax * 0.35
        ax.imshow(diff, origin="lower", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title("missing light vs clean (blue)" if k else "missing light: none (clean)", fontsize=11)
        ax.set_xlabel("right [m]")
    axes[0, 0].set_ylabel("up [m]")
    axes[1, 0].set_ylabel("up [m]")
    fig.suptitle(f"Simulated BA72 photo #{PHOTO} (sun {sun:.2f} mrad), AZ70 / AZ71 / BA71 tilted together to reach "
                 "each level.  White ellipse: this spot; cyan: the clean spot.  Lean = cross / (width · height)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=130)
    print([round(b, 1) for _, b in imgs])


if __name__ == "__main__":
    main()
