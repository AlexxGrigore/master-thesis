"""Port check: does the new tilt fit (blocking_study/score.py) reproduce the old BA72 fits?

Runs ``fit_photo`` on photos of the old BA72 study (draw 0, datasets/synthetic/ba72_hr_s0) with
the old run's sun width, and compares with the old "score" fit records
(new_outputs/BA72/modelall/fits): distance unblocked, best distance, fitted blocked share and
tilts. Also reports the new sun estimate next to the old one. Rendering only, no training.

Usage (from ``src/``)::  python -m simulated.port_check [n_photos]
"""

from __future__ import annotations

import glob
import json
import sys
import time

import numpy as np
import torch
from PIL import Image

import config as paths

OLD_DATA = paths.REPO_ROOT / "datasets" / "synthetic" / "ba72_hr_s0"
OLD_FITS = paths.REPO_ROOT / "new_outputs" / "BA72" / "modelall" / "fits"
OUT = paths.REPO_ROOT / "new_outputs" / "port_check"


def main() -> None:
    import logging

    from artist.util import get_device

    from blocking_study.score import fit_photo
    from blocking_study.world import PhotoWorld

    for noisy in ("artist", "artist.scene.sun", "artist.field.kinematics_rigid_body"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    old = [x for p in sorted(glob.glob(str(OLD_FITS / "shard*.json"))) for x in json.load(open(p)) if x["draw"] == 0]
    picks = []
    for src in ("clean", "p90", "pmax90"):  # a mix of unblocked, random-tilt and maximum-blocking photos
        picks += [x for x in old if x["src"] == src][: max(1, n // 3)]
    world = PhotoWorld("BA72", get_device(), surface_points=100, rays=10)
    real_rows = [world.hg.names.index(b) for b in ("AZ70", "AZ71", "BA71")]
    OUT.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for x in picks:
        folder = OLD_DATA / x["src"] / "dataset" / "train" / "BA72" / f"{x['k']:04d}"
        cal = json.loads((folder / "calibration_properties.json").read_text())
        img = np.flipud(np.asarray(Image.open(folder / "flux_image.png"), dtype=np.float64) / 255.0).copy()
        sun = torch.tensor(cal["incident_ray_direction"])
        i = int(torch.argmin((world.rays.cpu()[:, :3] - sun[:3]).norm(dim=1)))
        rows = [r for r in real_rows if r in world.blockers(i)]
        t0 = time.time()
        rec = fit_photo(world, i, img, torch.tensor(cal["focal_spot_enu"]), rows, sun_mrad=x["sun_mrad"])
        o = x["score"]
        row = {"src": x["src"], "k": x["k"], "true_pct": x["true_pct"],
               "old_blockers": x["blockers"], "new_blockers": rec["blockers"],
               "dist_unblocked_old": o["noblock"], "dist_unblocked_new": rec["dist_unblocked"],
               "dist_best_old": o["best"], "dist_best_new": rec["dist_best"],
               "pct_old": o["best_pct"], "pct_new": rec["blocked_pct"],
               "tilts_old": o["best_tilts"], "tilts_new": rec["tilts"],
               "sun_old": x["sun_mrad"], "sun_estimate_new": rec["sun_estimate_mrad"],
               "seconds": round(time.time() - t0, 1)}
        rows_out.append(row)
        print(json.dumps(row), flush=True)
        (OUT / "score_port_check.json").write_text(json.dumps(rows_out, indent=1))


if __name__ == "__main__":
    main()
