"""Is the sun-width curve straight up to 5 mrad, or does the spot run off the plate?

The sun estimate reads a photo's spot variance off the line V = a s^2 + b through renders at
1, 2, 3, 4 and 5 mrad. A wide spot that runs off the target plate loses its outer light, so
its variance grows less than the line predicts. For heliostats from near to far, several
photos each (clean, nominal kinematics, aimed at the measured centroid), this reports:

* ``bend_5``   variance at 5 mrad relative to the line through 1-4 mrad, minus 1
* ``loss_5``   light on the plate at 5 mrad relative to 1 mrad, minus 1 (cut-off light)
* ``edge_5``   share of the 5 mrad flux within 3 pixels of the plate edge
* ``fit_rmse`` relative rms residual of the line through all five points

Rendering only. Usage (from ``src/``)::  python -m simulated.curve_check [ids...]
"""

from __future__ import annotations

import json
import sys

import numpy as np

import config as paths

WIDTHS = (1.0, 2.0, 3.0, 4.0, 5.0)
SEEDS = 4
PHOTOS = 8
EDGE_PX = 3
OUT = paths.REPO_ROOT / "new_outputs" / "port_check"


def main() -> None:
    import logging

    from artist.util import get_device

    from blocking_study.score import Shape, physical_up
    from blocking_study.world import PhotoWorld

    for noisy in ("artist", "artist.scene.sun", "artist.field.kinematics_rigid_body"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    ids = sys.argv[1:] or ["AA32", "AM38", "AX39", "BF39", "BA72", "BG65", "BH65"]
    dev = get_device()
    rows = []
    for hid in ids:
        world = PhotoWorld(hid, dev, surface_points=100, rays=10)
        dist = float(np.linalg.norm(world.hel_pos.numpy() - world.spots[0, :3].cpu().numpy()))
        for i in np.linspace(0, world.n_photos - 1, PHOTOS).astype(int):
            w, h = world.plate_size(i)
            var, tot, edge = [], [], []
            for s in WIDTHS:
                world.set_sun(s)
                imgs = [physical_up(world.render(int(i), seed=1000 + k)[0]) for k in range(SEEDS)]
                var.append(np.mean([np.trace(Shape(f, w, h).cov) for f in imgs]))
                m = np.mean(imgs, axis=0)
                tot.append(m.sum())
                inner = m[EDGE_PX:-EDGE_PX, EDGE_PX:-EDGE_PX].sum()
                edge.append(1 - inner / max(m.sum(), 1e-30))
            s2 = np.square(WIDTHS)
            a4, b4 = np.polyfit(s2[:4], var[:4], 1)
            a5, b5 = np.polyfit(s2, var, 1)
            rows.append(dict(heliostat=hid, distance_m=round(dist, 1), photo=int(i), split=world.split_of[i],
                             bend_5=float(var[4] / (a4 * 25 + b4) - 1), loss_5=float(tot[4] / tot[0] - 1),
                             edge_5=float(edge[4]), edge_1=float(edge[0]),
                             fit_rmse=float(np.sqrt(np.mean(((a5 * s2 + b5) / np.array(var) - 1) ** 2)))))
            r = rows[-1]
            print(f"{hid} {dist:5.0f} m photo {i:2d}: bend_5 {r['bend_5']:+.3f} loss_5 {r['loss_5']:+.3f} "
                  f"edge_5 {r['edge_5']:.3f} fit_rmse {r['fit_rmse']:.3f}", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "sun_curve_check.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
