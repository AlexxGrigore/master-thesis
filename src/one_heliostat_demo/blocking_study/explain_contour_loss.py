"""Clean explainer figure for the upper-contour loss (for slides).

  new_outputs/kr_loss_study/figures/contour_loss_explained.png
    1) measured spot (simulated BA72 photo) with its upper contour
    2) predicted spot (same photo rendered with a small pointing error) with its upper contour
    3) both upper contours: the loss pulls the predicted edge onto the measured one

Both images get the training preprocessing (peak-normalise, 2 bilinear up/down rounds, Gaussian
sigma 4.5, peak-normalise); contours come from the loss's own ContourExtractor.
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
from PIL import Image  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
for _p in (str(_here), str(_here.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import blockmix_ba72 as bm  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
import sunblock_pipeline_ba72 as sp  # noqa: E402
from artist_extensions.contour_loss import ContourExtractor  # noqa: E402
from blocking_detection_flux_ladder import LadderRenderer  # noqa: E402
from fine_error_learning.pipeline import preprocess_predicted_flux  # noqa: E402

PHOTO = 25
AIM_OFFSET_M = (0.5, -0.9)  # east, up: the prediction's pointing error, for illustration
OUT = gen._ROOT / "new_outputs" / "kr_loss_study" / "figures" / "contour_loss_explained.png"
COL = {"meas": "#35C2F0", "pred": "#FF9F40"}


def prep(img: np.ndarray) -> np.ndarray:
    t = torch.tensor(img.copy(), dtype=torch.float32).unsqueeze(0)
    return preprocess_predicted_flux(t, 4.5, 2)[0].numpy()


def edge(img: np.ndarray, extractor: ContourExtractor) -> tuple[np.ndarray, np.ndarray]:
    """Upper contour as a line: per column, the row of the strongest upper-edge response."""
    c = extractor(torch.tensor(img, dtype=torch.float32).unsqueeze(0))[0].numpy()
    cols = np.where(c.max(axis=0) > 0.25 * c.max())[0]
    return cols, c[:, cols].argmax(axis=0)


def main() -> None:
    logging.disable(logging.WARNING)
    d = sp.data_dir() / "dataset" / "train" / bm.HID / f"{PHOTO:04d}"
    cal = json.loads((d / "calibration_properties.json").read_text())
    meas = np.asarray(Image.open(d / "flux_image.png"), dtype=np.float32) / 255.0  # row 0 = top, like PAINT

    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    truth = json.loads((sp.data_dir() / "truth.json").read_text())[PHOTO]
    r.set_sunshape(truth["sun_mrad"])
    aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float).view(1, 4)
    aim[0, 0] += AIM_OFFSET_M[0]
    aim[0, 2] += AIM_OFFSET_M[1]
    sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float).view(1, 4)
    f, _ = r.render(sun, [], None, False, seed=11, blur_sigma=0, aim_point=aim,
                    target_index=int(cal["target_area_index"]))
    pred = np.flipud(f).copy()  # renderer returns physical-up; back to image rows (row 0 = top)

    meas_p, pred_p = prep(meas), prep(pred)
    ex = ContourExtractor()
    (cm, rm), (cp, rp) = edge(meas_p, ex), edge(pred_p, ex)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9))
    for ax, img, (c, rr), col, label in ((axes[0], meas_p, (cm, rm), COL["meas"], "measured (GT)"),
                                         (axes[1], pred_p, (cp, rp), COL["pred"], "predicted")):
        ax.imshow(img, cmap="inferno", vmin=0, vmax=1)
        ax.plot(c, rr, color=col, lw=3.5)
        ax.text(0.5, -0.05, label, transform=ax.transAxes, ha="center", va="top", fontsize=15)
    ax = axes[2]
    ax.imshow(meas_p * 0.35, cmap="inferno", vmin=0, vmax=1)  # dimmed measured spot on black
    ax.plot(cm, rm, color=COL["meas"], lw=3.5)
    ax.plot(cp, rp, color=COL["pred"], lw=3.5)
    shared = np.intersect1d(cm, cp)
    for col in shared[np.linspace(len(shared) * 0.2, len(shared) * 0.8, 3).astype(int)]:
        y0, y1 = rp[cp == col][0], rm[cm == col][0]
        ax.annotate("", (col, y1 + 3), (col, y0 - 3),
                    arrowprops=dict(arrowstyle="-|>", color="white", lw=2.2, mutation_scale=18))
    ax.text(0.5, -0.05, "loss: move the predicted upper edge\nonto the measured (GT) one", transform=ax.transAxes,
            ha="center", va="top", fontsize=15)
    for ax in axes:
        ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.14, wspace=0.05)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor="white")
    print(OUT)


if __name__ == "__main__":
    main()
