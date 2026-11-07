"""Explainer plots: what the spot's centre, variance and covariance describe, and how the detector
compares a photo with its blocking-free prediction through them.

  4_numbers_to_shape.png     toy spots: each number changes one visible property of the spot
  5_detector_comparison.png  real simulated BA72 photos (one blocked, one clean): photo vs prediction
                             ellipses, and the shape change split into "sun size" and "everything else",
                             against the spread of clean renders with random kinematic error

Usage
-----
    python explain_covariance_ba72.py
"""

from __future__ import annotations

import json
import sys
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import blockmix_ba72 as bm  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
import sunblock_pipeline_ba72 as sp  # noqa: E402
from blocking_detection_features import ShapeDescriptor  # noqa: E402
from blocking_detection_flux_ladder import CALIBRATED_SUNSHAPE_STD_MRAD, LadderRenderer  # noqa: E402
from blocking_detection_sunsize import stat_variance  # noqa: E402
from explain_sun_variance_ba72 import _ellipse  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402

OUT = gen._ROOT / "new_outputs" / "BA72" / "sun_size_explained"
COL = {"pred": "#56B4E9", "photo": "#FFFFFF", "null": "#8C8C8C", "blocked": "#D55E00", "clean": "#009E73"}


# --------------------------------------------------------------------------------------------- #
# 1. Toy spots                                                                                   #
# --------------------------------------------------------------------------------------------- #
def _gauss(x, y, mx, my, sx, sy, rho, amp=1.0):
    zx, zy = (x - mx) / sx, (y - my) / sy
    return amp * np.exp(-(zx ** 2 - 2 * rho * zx * zy + zy ** 2) / (2 * (1 - rho ** 2)))


def plot_toy() -> None:
    w, h = 8.0, 6.0
    x, y = np.meshgrid(np.linspace(-w / 2, w / 2, 161), np.linspace(-h / 2, h / 2, 121))
    base = dict(mx=0.0, my=0.0, sx=1.0, sy=0.7, rho=0.0)
    cases = [("reference spot", base, None),
             ("moved: centre changes,\nwidth/height/tilt do not", {**base, "mx": 1.2, "my": 0.6}, None),
             ("dimmer: nothing changes\n(each image is scaled to total light 1)", {**base, "amp": 0.4}, None),
             ("wider: width² grows", {**base, "sx": 1.4}, None),
             ("taller: height² grows", {**base, "sy": 1.0}, None),
             ("tilted: the cross term appears", {**base, "sy": 1.0, "rho": 0.6}, None),
             ("bigger sun: everything grows together\n(size = width² + height²)", {**base, "sx": 1.3, "sy": 1.0}, None),
             ("top edge cut off:\ncentre drops, height² shrinks", base, "cut")]
    fig, axes = plt.subplots(2, 4, figsize=(18, 9.6))
    ref = None
    for ax, (title, p, mod) in zip(axes.flat, cases):
        img = _gauss(x, y, **p)
        if mod == "cut":
            img = np.where(y > 0.5, 0.0, img)
        d = ShapeDescriptor(img, w, h)
        ref = ref or d
        ax.imshow(d.img, origin="lower", extent=(-w / 2, w / 2, -h / 2, h / 2), cmap="inferno",
                  vmin=0, vmax=ref.img.max() * 1.05 * (1 if mod != "dim" else 1))
        _ellipse(ax, d, "w")
        c = d.cov
        ax.set_title(title, fontsize=10)
        ax.text(0.02, 0.02, f"centre ({d.mu[0]:+.2f}, {d.mu[1]:+.2f}) m\n"
                            f"width² {c[0, 0]:.2f}   height² {c[1, 1]:.2f}\n"
                            f"cross {c[0, 1]:+.2f}   size {c[0, 0] + c[1, 1]:.2f} m²",
                transform=ax.transAxes, color="w", fontsize=9, family="monospace", va="bottom",
                bbox=dict(facecolor="black", alpha=0.6, edgecolor="none"))
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("What each number describes.  Flux image = a cloud of light; every pixel is a point weighted by its "
                 "brightness (weights sum to 1).\n"
                 "centre = weighted mean position     width² = mean of (x - centre)²     height² = mean of "
                 "(y - centre)²     cross = mean of (x - centre)(y - centre)\n"
                 "The ellipse (1 and 2 standard deviations) is these three numbers drawn: its width, height and tilt.",
                 fontsize=11)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.84, wspace=0.06, hspace=0.25)
    fig.savefig(OUT / "4_numbers_to_shape.png", dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------------------------- #
# 2. The detector's comparison on real simulated photos                                          #
# --------------------------------------------------------------------------------------------- #
def detector_pieces(r: LadderRenderer, k: int) -> dict:
    """The covariance part of blockmix_ba72.score for one photo, keeping the pieces for plotting."""
    d = sp.data_dir() / "dataset" / "train" / bm.HID / f"{k:04d}"
    cal = json.loads((d / "calibration_properties.json").read_text())
    photo = np.flipud(np.asarray(Image.open(d / "flux_image.png"), dtype=np.float32) / 255.0).copy()
    tt = int(cal["target_area_index"])
    sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=r.device).view(1, 4)
    aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=r.device).view(1, 4)
    w, h = target_plate_dimensions(r.scenario, tt)
    seed = [800_000]
    rng = np.random.default_rng(bm.NULL_SEED)

    def desc(f):
        return ShapeDescriptor(f, w, h)

    def renders(n, prior_error=False):
        out = []
        for i in range(n):
            if prior_error:
                with bm._PriorPerturbation(r, rng):
                    f, _ = r.render(sun, [], None, False, seed=seed[0] + i, blur_sigma=0, aim_point=aim,
                                    target_index=tt)
            else:
                f, _ = r.render(sun, [], None, False, seed=seed[0] + i, blur_sigma=0, aim_point=aim, target_index=tt)
            out.append(np.round(f / f.max() * 255) / 255)
        seed[0] += n
        return out

    gt = desc(photo)
    r.set_sunshape(CALIBRATED_SUNSHAPE_STD_MRAD)
    for _ in range(3):  # prediction centre onto the photo centre
        base = desc(np.mean(renders(bm.DET_PRED_SEEDS), axis=0)).mu
        cols = []
        for axis in (0, 2):
            aim[0, axis] += bm.AIM_STEP_M
            cols.append((desc(np.mean(renders(bm.DET_PRED_SEEDS), axis=0)).mu - base) / bm.AIM_STEP_M)
            aim[0, axis] -= bm.AIM_STEP_M
        step = np.linalg.inv(np.column_stack(cols)) @ (gt.mu - base)
        aim[0, 0] += float(step[0])
        aim[0, 2] += float(step[1])
    curve, curve_cov = [], []
    for s in bm.DET_CURVE_SUNS:
        r.set_sunshape(s)
        imgs = renders(bm.DET_PRED_SEEDS)
        curve.append(np.mean([stat_variance(desc(f)) for f in imgs]))
        curve_cov.append(desc(np.mean(imgs, axis=0)).cov)
    sun_dir = bm._vec(curve_cov[-1] - curve_cov[0])
    sun_dir /= np.linalg.norm(sun_dir)
    k_fit, a_fit = np.polyfit(np.square(bm.DET_CURVE_SUNS), curve, 1)
    r.set_sunshape(float(np.sqrt(max((stat_variance(gt) - a_fit) / k_fit, 1.0))))
    pred = desc(np.mean(renders(bm.DET_PRED_SEEDS), axis=0))
    scale = np.linalg.norm(pred.cov)

    def split(dd):  # (along the sun-size direction, the rest), relative to the prediction's size
        v = bm._vec(dd.cov - pred.cov)
        along = float(v @ sun_dir)
        return along / scale, float(np.linalg.norm(v - along * sun_dir)) / scale

    null = [split(desc(f)) for f in renders(bm.N_NULL, prior_error=True)]
    return {"gt": gt, "pred": pred, "photo": split(gt), "null": null, "w": w, "h": h, "sun_dir": sun_dir}


def plot_detector(r: LadderRenderer) -> None:
    truth = json.loads((sp.data_dir() / "truth.json").read_text())
    blocked = max((t for t in truth if t["blocked"]), key=lambda t: t["blocked_pct"])
    clean = next(t for t in truth if not t["blocked"])
    cases = [(blocked, COL["blocked"]), (clean, COL["clean"])]
    pieces = [detector_pieces(r, t["train_index"]) for t, _ in cases]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, (t, col), p in zip(axes[:2], cases, pieces):
        w, h = p["w"], p["h"]
        ax.imshow(p["gt"].img, origin="lower", extent=(-w / 2, w / 2, -h / 2, h / 2), cmap="inferno")
        _ellipse(ax, p["pred"], COL["pred"])
        _ellipse(ax, p["gt"], COL["photo"])
        cg, cp = p["gt"].cov, p["pred"].cov
        ax.set_title(f"photo #{t['train_index']}: {'%.0f %% blocked' % t['blocked_pct'] if t['blocked'] else 'clean'}"
                     f"\nwhite = photo, blue = blocking-free prediction (same centre, fitted sun)", fontsize=10)
        ax.text(0.02, 0.02, f"             photo  prediction\nwidth²  {cg[0, 0]:8.3f}  {cp[0, 0]:8.3f}\n"
                            f"height² {cg[1, 1]:8.3f}  {cp[1, 1]:8.3f}\ncross   {cg[0, 1]:+8.3f}  {cp[0, 1]:+8.3f}",
                transform=ax.transAxes, color="w", fontsize=9, family="monospace", va="bottom")
        m = p["gt"].mu
        ax.set_xlim(m[0] - 3.2, m[0] + 3.2)
        ax.set_ylim(m[1] - 2.4, m[1] + 2.4)
        ax.set_xlabel("right [m]")
    axes[0].set_ylabel("up [m]")
    ax = axes[2]
    for (t, col), p in zip(cases, pieces):
        nx, ny = np.array(p["null"]).T
        label = "photo #%d" % t["train_index"]
        ax.scatter(nx * 100, ny * 100, s=30, color=col, alpha=0.35, edgecolor="none",
                   label=f"{label}: 20 clean renders, random kinematic error")
        ax.plot(p["photo"][0] * 100, p["photo"][1] * 100, "*", ms=20, color=col, mec="k",
                label=f"{label}: the photo ({'blocked' if t['blocked'] else 'clean'})")
        z = (p["photo"][1] - ny.mean()) / ny.std()
        ax.annotate(f"z = {z:.0f}", (p["photo"][0] * 100, p["photo"][1] * 100), xytext=(8, 4),
                    textcoords="offset points", fontsize=11, color=col)
    ax.set_xlabel("shape change along the sun-size direction [% of spot size]\n(ignored: a slightly wrong sun "
                  "size moves only this)")
    ax.set_ylabel("shape change in every other direction [% of spot size]\n(the detector's covariance score)")
    ax.set_title("photo minus prediction, as a change of (width², height², cross)", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "5_detector_comparison.png", dpi=140)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plot_toy()
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    plot_detector(r)


if __name__ == "__main__":
    main()
