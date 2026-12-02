"""Sanity check of the blocking model: is the even dimming physical or a bug?

Simulated BA72 photo #25, AZ70 / AZ71 / BA71 tilted together to 30 % blocked.
  1. shadow on BA72's mirror: blocked fraction per mirror surface point (should be one connected patch)
  2. flux with an almost point-like sun (0.2 mrad): clean, blocked, missing light (should show a bite)
  3. the same at the photo's real sun (3.27 mrad)

Output: new_outputs/BA72/blockmix/presentation/check_blocking_physics.png
"""

from __future__ import annotations

import json
import logging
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
from brute_blocking import capture_blocking_mask  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402

OUT = bm.gen._ROOT / "new_outputs" / "BA72" / "blockmix" / "presentation" / "check_blocking_physics.png"
PHOTO = 25
TARGET_PCT = 30.0


def main() -> None:
    logging.disable(logging.WARNING)
    world = sp.SunVarWorld(0, torch.device("cpu"))
    i = world.boundaries["train"][0] + PHOTO
    rows = world.real_blockers(i)
    sun_real = json.loads((sp.data_dir() / "truth.json").read_text())[PHOTO]["sun_mrad"]
    w, h = target_plate_dimensions(world.scenario, int(world.targets[i].item()))
    ext = (-w / 2, w / 2, -h / 2, h / 2)

    world.set_sun(sun_real)
    lo, hi = 0.0, 1.0
    for _ in range(12):  # common tilt for 30 % at the real sun
        mid = (lo + hi) / 2
        b = world.render_tilts(i, {r: mid for r in rows}, seed=900)[1] * 100
        lo, hi = (mid, hi) if b > TARGET_PCT else (lo, mid)
    tilts = {r: (lo + hi) / 2 for r in rows}

    with capture_blocking_mask() as cap:
        world.render_tilts(i, tilts, seed=900)
    mask = cap["blocked"][0].float().mean(dim=0).cpu().numpy()  # per mirror point, averaged over rays
    pts = world.hg.surface_points[world.hel_idx][:, :2].cpu().numpy()  # local mirror coords (width, height)

    def flux(sun_mrad, t):
        world.set_sun(sun_mrad)
        out = [world.render_tilts(i, t, seed=900 + k) for k in range(4)]
        return np.flipud(np.mean([o[0] for o in out], axis=0)), float(np.mean([o[1] for o in out])) * 100

    rows_out = []
    for s in (0.2, sun_real):
        clean, _ = flux(s, None)
        blocked, pct = flux(s, tilts)
        rows_out.append((s, clean, blocked, pct))

    fig = plt.figure(figsize=(17, 9.5))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.1, 1, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=mask, s=6, cmap="Greys", vmin=0, vmax=1)
    ax.set_aspect("equal")
    ax.set_title(f"1. shadow on BA72's mirror\n(black = blocked; {mask.mean() * 100:.0f} % of the mirror)",
                 fontsize=11)
    ax.set_xlabel("mirror width [m]")
    ax.set_ylabel("mirror height [m]")
    fig.colorbar(sc, ax=ax, fraction=0.05, label="blocked fraction")
    for r, (s, clean, blocked, pct) in enumerate(rows_out):
        vmax = clean.max()
        for c, (img, title) in enumerate(((clean, "clean"), (blocked, f"{pct:.0f} % blocked"),
                                          (clean - blocked, "missing light"))):
            ax = fig.add_subplot(gs[r, c + 1])
            ax.imshow(img, origin="lower", extent=ext, cmap="inferno" if c < 2 else "Blues", vmin=0, vmax=vmax)
            ax.set_title(f"{'2' if r == 0 else '3'}. sun {s:.1f} mrad: {title}", fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=130)
    print(f"mirror blocked {mask.mean() * 100:.1f} %; flux blocked: "
          + ", ".join(f"sun {s:.1f} -> {p:.1f} %" for s, _, _, p in rows_out))


if __name__ == "__main__":
    main()
