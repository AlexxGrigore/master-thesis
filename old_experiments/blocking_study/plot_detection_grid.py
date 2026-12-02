"""Slide figure: 12 simulated BA72 calibration photos; a red X marks the ones the detector flags as blocked.

3-tilt world (sunvar), draw 0, train photos 0-11. Detector = covariance shape change (sun-size direction
removed), flag limit = 99th percentile on the other draws' clean photos (covariance only, no L1).
Images get the training preprocessing (2 up/down rounds, Gaussian sigma 4.5, peak-normalised).
Output: new_outputs/BA72/blockmix/presentation/fig7_detection_grid.png
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
for _p in (str(_here), str(_here.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import blockmix_ba72 as bm  # noqa: E402
from fine_error_learning.pipeline import preprocess_predicted_flux  # noqa: E402

DRAW, N_FLAGGED, N_KEPT = 0, 4, 12  # 4x4 grid: 4 flagged + 12 kept, mixed in a fixed order
TARGET = 1  # solar_tower_juelich_lower: all photos on the same plate


def main() -> None:
    clean = [x for o in range(8) if o != DRAW for x in json.loads((bm.root(o) / "defl_free" / "detector_scores.json")
                                                               .read_text())]
    limit = np.quantile([x["z"]["covariance_sun_proj"] for x in clean], 1 - bm.CALIB_FPR)
    scores = {x["train_index"]: x for x in json.loads((bm.root(DRAW) / "sunvar" / "detector_scores.json").read_text())}
    truth = json.loads((bm.root(DRAW) / "sunvar" / "truth.json").read_text())
    def target(k):
        return json.loads((bm.root(DRAW) / "sunvar" / "dataset" / "train" / bm.HID / f"{k:04d}" /
                           "calibration_properties.json").read_text())["target_area_index"]

    same = [k for k in sorted(scores) if target(k) == TARGET]
    flagged = [k for k in same if scores[k]["z"]["covariance_sun_proj"] > limit][:N_FLAGGED]
    kept = [k for k in same if scores[k]["z"]["covariance_sun_proj"] <= limit][:N_KEPT]
    photos = list(np.random.default_rng(3).permutation(flagged + kept))
    fig, axes = plt.subplots(4, 4, figsize=(9, 9))
    for ax, k in zip(axes.flat, photos):
        img = np.asarray(Image.open(bm.root(DRAW) / "sunvar" / "dataset" / "train" / bm.HID / f"{k:04d}" /
                                    "flux_image.png"), dtype=np.float32) / 255.0
        img = preprocess_predicted_flux(torch.tensor(img).unsqueeze(0), 4.5, 2)[0].numpy()
        ax.imshow(img, cmap="inferno", vmin=0, vmax=1)
        if scores[k]["z"]["covariance_sun_proj"] > limit:
            h, w = img.shape
            m = 0.12
            ax.plot([w * m, w * (1 - m)], [h * m, h * (1 - m)], color="red", lw=5)
            ax.plot([w * m, w * (1 - m)], [h * (1 - m), h * m], color="red", lw=5)
        ax.set_axis_off()
        print(k, "flagged" if scores[k]["z"]["covariance_sun_proj"] > limit else "kept",
              f"{truth[k]['blocked_pct']:.0f} %" if truth[k]["blocked"] else "clean")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01, wspace=0.04, hspace=0.04)
    out = bm.gen._ROOT / "new_outputs" / "BA72" / "blockmix" / "presentation" / "fig7_detection_grid.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
