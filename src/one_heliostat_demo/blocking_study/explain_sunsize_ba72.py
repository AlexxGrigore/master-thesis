"""Explainer figure: how step 1 (sun size from the spot's spread) works, on ONE simulated BA72 photo.

Photo: train #0 of the varying-sun dataset (datasets/synthetic/ba72_blockmix_s0/sunvar): true sun
3.68 mrad, 25 % blocked by AZ70 + AZ71. Same procedure as blockmix_ba72.score (nominal kinematics):

  1. render the blocking-free prediction and move its aim until its centroid sits on the photo's
  2. render it at 2.4 / 3.4 / 4.4 mrad and measure the spread (trace of the covariance)
  3. spread = a + k * sigma^2 (convolution: variances add); invert for the photo's spread
Also shown: the SAME photo rendered by the truth world without blocking, to see how much the
25 % blocking changes the spread (and so the estimate).

Output: new_outputs/BA72/explain/step1_sun_size_one_photo.png

Usage
-----
    python explain_sunsize_ba72.py [--photo 0]
"""

from __future__ import annotations

import argparse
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
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import get_device, set_logger_config  # noqa: E402

import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
import sunblock_pipeline_ba72 as sp  # noqa: E402
from blocking_detection_features import ShapeDescriptor  # noqa: E402
from blocking_detection_flux_ladder import CALIBRATED_SUNSHAPE_STD_MRAD, LadderRenderer  # noqa: E402
from blocking_detection_sunsize import stat_variance  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402

OUT = gen._ROOT / "new_outputs" / "BA72" / "explain"
CURVE_SUNS = (2.4, 3.4, 4.4)
SEEDS = 4
AIM_STEP_M = 0.3
CROP = 115


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photo", type=int, default=0)
    args = ap.parse_args()
    set_logger_config()
    for noisy in ("artist", "PIL", "matplotlib", "gen_study"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    OUT.mkdir(parents=True, exist_ok=True)
    k = args.photo
    truth = json.loads((sp.data_dir() / "truth.json").read_text())[k]
    d = sp.data_dir() / "dataset" / "train" / "BA72" / f"{k:04d}"
    cal = json.loads((d / "calibration_properties.json").read_text())
    photo = np.flipud(np.asarray(Image.open(d / "flux_image.png"), dtype=np.float64) / 255.0).copy()

    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    dev = r.device
    tt = int(cal["target_area_index"])
    sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=dev).view(1, 4)
    aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=dev).view(1, 4)
    w, h = target_plate_dimensions(r.scenario, tt)
    desc = lambda f: ShapeDescriptor(f, w, h)  # noqa: E731
    seed = [300_000]

    def mean_render() -> np.ndarray:
        out = []
        for i in range(SEEDS):
            f, _ = r.render(sun, [], None, False, seed=seed[0] + i, blur_sigma=0, aim_point=aim, target_index=tt)
            out.append(np.round(f / f.max() * 255) / 255)
        seed[0] += SEEDS
        return np.mean(out, axis=0)

    gt = desc(photo)
    # 1. aim refinement (the prediction's centroid onto the photo's)
    r.set_sunshape(CALIBRATED_SUNSHAPE_STD_MRAD)
    before = mean_render()
    base = desc(before).mu
    cols = []
    for axis in (0, 2):
        saved = aim.clone()
        aim[0, axis] += AIM_STEP_M
        cols.append((desc(mean_render()).mu - base) / AIM_STEP_M)
        aim = saved
    jac = np.linalg.inv(np.column_stack(cols))
    for _ in range(2):
        step = jac @ (gt.mu - desc(mean_render()).mu)
        aim[0, 0] += float(step[0])
        aim[0, 2] += float(step[1])
    after = mean_render()

    # 2. calibration curve
    renders, spread = [], []
    for s in CURVE_SUNS:
        r.set_sunshape(s)
        img = mean_render()
        renders.append(img)
        spread.append(stat_variance(desc(img)))
    k_fit, a_fit = np.polyfit(np.square(CURVE_SUNS), spread, 1)
    s_hat = float(np.sqrt(max((stat_variance(gt) - a_fit) / k_fit, 1.0)))
    r.set_sunshape(s_hat)
    at_hat = mean_render()

    # the same photo from the truth world WITHOUT blocking
    world = sp.SunVarWorld(sp.DRAW, get_device())
    s0, _ = world.boundaries["train"]
    world.set_sun(truth["sun_mrad"])
    clean = np.flipud(world.render_tilts(s0 + k, None)[0]).copy()
    clean = np.round(clean / clean.max() * 255) / 255
    s_clean = float(np.sqrt(max((stat_variance(desc(clean)) - a_fit) / k_fit, 1.0)))

    # ---------------------------------------------------------------- figure
    cm2 = 1.0  # spreads shown in m^2
    fig = plt.figure(figsize=(15, 14))
    outer = fig.add_gridspec(2, 1, height_ratios=[2, 1.25], hspace=0.22)
    gs = outer[0].subgridspec(2, 4, hspace=0.3, wspace=0.12)
    gb = outer[1].subgridspec(1, 2, wspace=0.25)
    rows_c = int(round((gt.mu[1] / h + 0.5) * (photo.shape[0] - 1)))
    cols_c = int(round((gt.mu[0] / w + 0.5) * (photo.shape[1] - 1)))
    rows_c, cols_c = int(np.clip(rows_c, CROP, photo.shape[0] - CROP)), int(np.clip(cols_c, CROP, photo.shape[1] - CROP))
    sl = (slice(rows_c - CROP, rows_c + CROP), slice(cols_c - CROP, cols_c + CROP))

    def show(ax, img, title, mark=None):
        ax.imshow(img[sl], cmap="inferno", origin="lower")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(title, fontsize=10)
        ax.plot((gt.mu[0] / w + 0.5) * (photo.shape[1] - 1) - (cols_c - CROP),
                (gt.mu[1] / h + 0.5) * (photo.shape[0] - 1) - (rows_c - CROP), "+", color="white", ms=14, mew=2)
        if mark is not None:
            c = desc(mark).mu
            ax.plot((c[0] / w + 0.5) * (photo.shape[1] - 1) - (cols_c - CROP),
                    (c[1] / h + 0.5) * (photo.shape[0] - 1) - (rows_c - CROP), "x", color="#56B4E9", ms=11, mew=2.5)

    show(fig.add_subplot(gs[0, 0]), photo, f"(a) simulated photo #{k}\ntrue sun {truth['sun_mrad']:.2f} mrad, "
         f"{truth['blocked_pct']:.0f} % blocked")
    show(fig.add_subplot(gs[0, 1]), clean, "(b) same photo WITHOUT blocking\n(truth world, for reference only)")
    show(fig.add_subplot(gs[0, 2]), before, f"(c) model aimed at the photo's centre\nits own centre (blue x) misses by {np.linalg.norm(desc(before).mu - gt.mu) * 100:.1f} cm", before)
    show(fig.add_subplot(gs[0, 3]), after, f"(d) after moving the aim point:\nmiss {np.linalg.norm(desc(after).mu - gt.mu) * 100:.2f} cm", after)
    for j, (s, img, v) in enumerate(zip(CURVE_SUNS, renders, spread)):
        show(fig.add_subplot(gs[1, j]), img, f"(e{j + 1}) model at sun {s:.1f} mrad\nspread {v:.2f} m$^2$")
    show(fig.add_subplot(gs[1, 3]), at_hat, f"(f) model at the estimate {s_hat:.2f} mrad\nspread "
         f"{stat_variance(desc(at_hat)):.2f} m$^2$ (photo {stat_variance(gt):.2f})")

    ax = fig.add_subplot(gb[0])
    ss = np.linspace(2.0, 4.8, 100)
    ax.plot(ss, (a_fit + k_fit * ss ** 2) * cm2, color="black", lw=1.5, label="fit: spread = a + k $\\sigma^2$")
    ax.plot(CURVE_SUNS, np.array(spread) * cm2, "o", color="#0072B2", ms=9, label="model renders (e1-e3)")
    ax.axhline(stat_variance(gt) * cm2, color="#D55E00", lw=1.5, label="photo's spread (25 % blocked)")
    ax.axhline(stat_variance(desc(clean)) * cm2, color="#D55E00", lw=1.2, ls=":",
               label="same photo without blocking")
    ax.axvline(s_hat, color="#D55E00", lw=1.5, ls="--")
    ax.axvline(truth["sun_mrad"], color="#009E73", lw=2, label=f"true sun {truth['sun_mrad']:.2f} mrad")
    ax.text(s_hat - 0.04, ax.get_ylim()[0] + 0.03 * np.ptp(ax.get_ylim()), f"estimate {s_hat:.2f}", rotation=90,
            ha="right", va="bottom", color="#D55E00", fontsize=10)
    ax.set_xlabel("sun size $\\sigma$ [mrad]")
    ax.set_ylabel("spot spread (var$_x$ + var$_y$) [m$^2$]")
    ax.set_title(f"(g) read the sun size off the curve: estimate {s_hat:.2f} mrad (true {truth['sun_mrad']:.2f})\n"
                 f"the same photo without blocking would read {s_clean:.2f}", fontsize=10)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gb[1])
    for img, lab, c, ls in ((photo, "photo (25 % blocked)", "#D55E00", "-"), (clean, "photo without blocking", "#D55E00", ":"),
                            (renders[0], "model 2.4 mrad", "#56B4E9", "-"), (at_hat, f"model {s_hat:.2f} mrad", "black", "-"),
                            (renders[2], "model 4.4 mrad", "#0072B2", "-")):
        dsc = desc(img)
        rad = np.hypot(dsc.x - dsc.mu[0], dsc.y - dsc.mu[1])
        bins = np.linspace(0, 2.5, 51)
        idx = np.digitize(rad.ravel(), bins)
        prof = np.array([dsc.img.ravel()[idx == b].mean() if np.any(idx == b) else np.nan for b in range(1, len(bins))])
        ax.plot(0.5 * (bins[1:] + bins[:-1]), prof / np.nanmax(prof), color=c, ls=ls, lw=2 if c == "black" else 1.5,
                label=lab)
    ax.set_xlabel("distance from the spot centre [m]")
    ax.set_ylabel("average brightness (normalised to peak)")
    ax.set_title("(h) radial profile: the sun size sets how fast the spot fades", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.suptitle("Step 1: sun size from the spot's spread (one simulated BA72 photo; white + = the photo's centre)",
                 fontsize=13)
    fig.savefig(OUT / "step1_sun_size_one_photo.png", dpi=140, bbox_inches="tight")
    print(json.dumps({"photo": k, "true_sun": truth["sun_mrad"], "estimate": s_hat, "estimate_if_clean": s_clean,
                      "a_cm2": a_fit * cm2, "k_cm2_per_mrad2": k_fit * cm2, "spread_photo_cm2": stat_variance(gt) * cm2,
                      "spread_clean_cm2": stat_variance(desc(clean)) * cm2,
                      "centroid_miss_before_cm": float(np.linalg.norm(desc(before).mu - gt.mu) * 100),
                      "centroid_miss_after_cm": float(np.linalg.norm(desc(after).mu - gt.mu) * 100)}, indent=1))


if __name__ == "__main__":
    main()
