"""Real photos on the paper's detector score: the same bm.score as the simulated photos, only the image is real.

Each real benchmark photo (same photos and sun positions as the simulated dataset) is stored like a dataset sample
(8-bit, stored orientation, measured centroid as focal spot) in a variant "real_photos" and scored by bm.score with
the pipeline's settings (100x100 x 10 rays, covariance score with the sun direction removed, nominal kinematics).
BA72 is the study heliostat; AA49, AE32, AO32 can never be blocked (0 % in the worst case), so their scores show
what a real unblocked photo gets. BA28, BE35, BE25 are far like BA72; their photos with under 4 % possible blocking
(realdata_controls.py) are the distance-matched controls.

Output: datasets/synthetic/<hid>_real_s0/real_photos/scores_<split>.json (BA72: ba72_hr_s0/real_photos).

Usage
-----
    python real_on_paper_score.py one          # one heliostat (BLOCKMIX_HID, BLOCKMIX_TAG)
    python real_on_paper_score.py all          # BA72 and the controls, 3 in parallel
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

_here = pathlib.Path(__file__).resolve().parent
HELIOSTATS = ("BA72", "AA49", "AE32", "AO32", "BA28", "BE35", "BE25")
VARIANT = "real_photos"
SPLIT_FOLDER = {"train": "train", "validation": "test", "test": "val"}  # the loader's names -> dataset folders


def one() -> None:
    import logging

    import numpy as np
    from PIL import Image

    sys.path.insert(0, str(_here))
    import hr_draft_ba72 as hd  # sets 100x100 x 10 rays
    import realdata_controls as rc
    bm = hd.bm
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    r = hd.renderer()
    root = bm.root(0) / VARIANT
    counts: dict[str, int] = {}
    for x in rc.load_samples(bm.HID, r):
        folder = SPLIT_FOLDER[x["split"]]
        k = counts.get(folder, 0)
        counts[folder] = k + 1
        d = root / "dataset" / folder / bm.HID / f"{k:04d}"
        d.mkdir(parents=True, exist_ok=True)
        f = np.flipud(x["flux"])  # load_samples gives physical up; bm.score flips the stored image back
        Image.fromarray((f / f.max() * 255).clip(0, 255).astype(np.uint8), mode="L").save(d / "flux_image.png")
        (d / "calibration_properties.json").write_text(json.dumps({
            "target_area_index": x["target"], "incident_ray_direction": x["sun"].view(-1).tolist(),
            "focal_spot_enu": x["centroid"].view(-1).tolist()}, indent=2))
    for folder in counts:
        hd.scores(0, VARIANT, folder, r)
    bm.log.info(f"{bm.HID}: {counts} real photos scored")


def run_all() -> None:
    def launch(hid: str) -> int:
        tag = "ba72_hr" if hid == "BA72" else f"{hid.lower()}_real"
        env = {**os.environ, "BLOCKMIX_HID": hid, "BLOCKMIX_TAG": tag, "BLOCKMIX_SCREEN": "1" if hid != "BA72" else ""}
        log = _here.parents[2] / "new_outputs" / "realdata_controls" / f"paper_score_{hid}.log"
        with open(log, "w") as fh:
            return subprocess.call([sys.executable, __file__, "one"], stdout=fh, stderr=subprocess.STDOUT,
                                   cwd=str(_here), env=env)

    todo = [h for h in HELIOSTATS if not list((_here.parents[2] / "datasets" / "synthetic").glob(
        f"{'ba72_hr' if h == 'BA72' else h.lower() + '_real'}_s0/{VARIANT}/scores_val.json"))]
    with ThreadPoolExecutor(3) as pool:
        codes = dict(zip(todo, pool.map(launch, todo)))
    print(codes)


if __name__ == "__main__":
    {"one": one, "all": run_all}[sys.argv[1]]()
