"""Does dropping the sun-direction removal from the covariance feature change detection? (no training)

For every draw 0-7: rescore (same seeds, so the current feature is reproduced exactly) the clean calibration
set (defl_free), the 1-tilt world (mix50) and the 3-tilt world (sunvar), writing detector_scores_check.json
next to the originals. Per draw, the flag limit is the 99th percentile of the score on the OTHER draws'
clean sets (as in the pipeline), separately for each version:
  current : z_max = max(z covariance with sun direction removed, z registered L1)
  full    : z_max = max(z covariance full magnitude,            z registered L1)
  full-only / current-only: the covariance feature alone (without L1)
Output: new_outputs/BA72/blockmix/no_sun_projection_check.md
"""

from __future__ import annotations

import json
import logging
import pathlib
import sys

import numpy as np

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here))

import blockmix_ba72 as bm  # noqa: E402
import blockmix_train as bt  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
from blocking_detection_flux_ladder import LadderRenderer  # noqa: E402

DRAWS = range(8)
SETS = ("defl_free", "mix50", "sunvar")
NAME = "detector_scores_check.json"
VERSIONS = {"current (sun direction removed) + L1": ("covariance_sun_proj", "registered_l1"),
            "full magnitude + L1": ("covariance_full", "registered_l1"),
            "current covariance alone": ("covariance_sun_proj",),
            "full magnitude alone": ("covariance_full",)}


def main() -> None:
    logging.disable(logging.WARNING)
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    data = {}
    for d in DRAWS:
        for v in SETS:
            path = bm.root(d) / v / NAME
            data[(d, v)] = json.loads(path.read_text()) if path.exists() else bm.score(d, v, r, out_name=NAME)
            print(f"scored s{d} {v}", flush=True)
    truth = {}
    for d in DRAWS:
        truth[(d, "mix50")] = {x["train_index"] for x in json.loads((bm.root(d) / "mix50" / "blocking_report.json")
                                                                   .read_text())["samples"]}
        truth[(d, "sunvar")] = {t["train_index"] for t in json.loads((bm.root(d) / "sunvar" / "truth.json").read_text())
                                if t["blocked"]}
    # the rescore must reproduce the stored current scores
    old = json.loads((bm.root(0) / "sunvar" / "detector_scores.json").read_text())
    dev = max(abs(a["z_max"] - b["z_max"]) for a, b in zip(old, data[(0, "sunvar")]))
    lines = ["# Covariance feature with vs without the sun-direction removal (no training)", "",
             f"Rescore reproduces the stored pipeline scores (max z difference {dev:.2e}).", "",
             "Per draw: flag limit = 99th percentile of the score on the other 7 draws' clean sets (defl_free, 49 each).",
             "Caught = flagged truly blocked photos; false alarms = flagged clean photos, summed over 8 draws.", "",
             "| version | world | caught | false alarms | typical limit |", "|---|---|---|---|---|"]
    zs = lambda x, keys: max(x["z"][k] for k in keys)  # noqa: E731
    for name, keys in VERSIONS.items():
        for world, label in (("mix50", "1 tilt, fixed sun"), ("sunvar", "3 tilts, sun per photo")):
            caught = fa = nb = nc = 0
            limits = []
            for d in DRAWS:
                clean_other = [zs(x, keys) for o in DRAWS if o != d for x in data[(o, "defl_free")]]
                lim = float(np.quantile(clean_other, 1 - bm.CALIB_FPR))
                limits.append(lim)
                for x in data[(d, world)]:
                    b = x["train_index"] in truth[(d, world)]
                    f = zs(x, keys) > lim
                    nb += b
                    nc += not b
                    caught += b and f
                    fa += (not b) and f
            lines.append(f"| {name} | {label} | {caught}/{nb} | {fa}/{nc} | {np.median(limits):.1f} |")
    along = {w: [x["covariance_along_sun"] * 100 for d in DRAWS for x in data[(d, w)]] for w in SETS}
    lines += ["", "Sun-direction part of the photo-minus-prediction change (removed in the current version), "
              "median [% of spot size]: " + ", ".join(f"{w} {np.median(v):+.2f}" for w, v in along.items()), ""]
    out = bt.RESULTS / "no_sun_projection_check.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
