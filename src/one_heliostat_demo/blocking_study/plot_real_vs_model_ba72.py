"""Side-by-side: BA72 real PAINT flux photos vs the model's blocking-free prediction for the same photo.

Prediction = what the pipeline compares against: Stage-1 kinematics, deflectometry surface, sun size
estimated for this photo (variance method, from sunblock_real_ba72.py), camera blur 1.25 px, mean of 8
renders, then shifted so its centroid sits on the photo's centroid (the aiming step). Both images are
scaled to the same total light. Rows: photo, prediction, photo - prediction, cuts through the centre.

Output: new_outputs/BA72/real_vs_model/real_vs_model.png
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
from scipy.ndimage import shift as nd_shift  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
from blocking_detection_flux_ladder import LadderRenderer  # noqa: E402
from blocking_realdata_ba72 import load_real_samples  # noqa: E402

OUT = gen._ROOT / "new_outputs" / "BA72" / "real_vs_model"
RECORDS = gen._ROOT / "new_outputs" / "BA72" / "sunblock_real" / "records.json"
TARGETS = {0: "multi-focus tower", 1: "lower receiver", 2: "upper receiver"}
N_RENDERS = 8


def unit(f: np.ndarray) -> np.ndarray:
    f = np.clip(f, 0, None)
    return f / f.sum()


def centroid(f: np.ndarray) -> np.ndarray:
    r, c = np.indices(f.shape)
    return np.array([(r * f).sum(), (c * f).sum()]) / f.sum()


def main() -> None:
    logging.disable(logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    recs = json.loads(RECORDS.read_text())
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=True)
    samples = load_real_samples(r)
    picks = []
    for t in (0, 1, 2):  # per target: the least and the most blockable photo
        idx = sorted([i for i, x in enumerate(recs) if x["target"] == t], key=lambda i: recs[i]["max_possible_pct"])
        picks += [idx[0], idx[-1]]
    fig, axes = plt.subplots(4, len(picks), figsize=(3.1 * len(picks), 13.2), squeeze=False)
    for j, i in enumerate(picks):
        smp, rec = samples[i], recs[i]
        photo = unit(smp["flux"].astype(float))
        r.set_sunshape(rec["sun_fit"])
        pred = np.mean([r.render(smp["sun"].view(1, 4), [], None, False, seed=2000 + k,
                                 aim_point=smp["centroid"].view(1, 4).float(), target_index=smp["target"])[0]
                        for k in range(N_RENDERS)], axis=0)
        pred = unit(pred)
        pred = unit(nd_shift(pred, centroid(photo) - centroid(pred), order=1))
        misplaced = 50 * np.abs(photo - pred).sum()
        c = np.round(centroid(photo)).astype(int)
        half = 70
        sl = (slice(max(c[0] - half, 0), c[0] + half), slice(max(c[1] - half, 0), c[1] + half))
        vmax = max(photo[sl].max(), pred[sl].max())
        for row, (img, cmap, lo, hi) in enumerate(((photo, "inferno", 0, vmax), (pred, "inferno", 0, vmax),
                                                   (photo - pred, "RdBu_r", -0.5 * vmax, 0.5 * vmax))):
            ax = axes[row, j]
            ax.imshow(img[sl], cmap=cmap, origin="lower", vmin=lo, vmax=hi)
            ax.set_xticks([]), ax.set_yticks([])
        ax = axes[3, j]
        x = np.arange(-half, half)
        rows = np.clip(c[0] + x, 0, photo.shape[0] - 1)
        cols = np.clip(c[1] + x, 0, photo.shape[1] - 1)
        ax.plot(x, photo[c[0], cols] / vmax, color="#D55E00", lw=1.8, label="photo, horizontal")
        ax.plot(x, pred[c[0], cols] / vmax, color="#D55E00", lw=1.4, ls="--", label="model, horizontal")
        ax.plot(x, photo[rows, c[1]] / vmax, color="#0072B2", lw=1.8, label="photo, vertical")
        ax.plot(x, pred[rows, c[1]] / vmax, color="#0072B2", lw=1.4, ls="--", label="model, vertical")
        ax.set_xlabel("pixels from the centre", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        axes[0, j].set_title(f"{smp['split']} #{smp['index']} - {TARGETS[smp['target']]}\n"
                             f"az {rec['sun_azimuth_deg']:.0f}, el {rec['sun_elevation_deg']:.0f} deg; "
                             f"blocking possible {rec['max_possible_pct']:.0f} %\n"
                             f"sun {rec['sun_fit']:.2f} mrad; misplaced flux {misplaced:.1f} %", fontsize=8.5)
    for row, lab in enumerate(("real photo", "model prediction\n(no blocking)", "photo - model",
                               "cuts through the centre\n(relative brightness)")):
        axes[row, 0].set_ylabel(lab, fontsize=10)
    axes[3, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("BA72: real PAINT flux photos vs what the model predicts for the same photo "
                 "(aimed at the photo's centre, sun size fitted per photo)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "real_vs_model.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
