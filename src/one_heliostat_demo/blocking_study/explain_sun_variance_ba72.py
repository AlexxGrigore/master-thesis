"""Explainer plots for step 1 of the BA72 pipeline: the sun size of a photo from its spot spread.

Uses the same steps as blockmix_ba72.score (nominal kinematics, prediction aimed at the photo's
centroid, blocking-free renders at 2.4 / 3.4 / 4.4 mrad, straight line spread vs sun size squared,
inverted for the photo), on photos of the simulated sunvar dataset where the true sun size is known.

Plots (new_outputs/BA72/sun_size_explained/):
  1_bigger_sun_wider_spot.png   the same photo rendered with three sun sizes
  2_reading_the_sun_size.png    the photo, the calibration line and the read-off; all 49 photos
  3_blocking_barely_matters.png clean vs blocked render of the same photo at the same sun size

Usage
-----
    python explain_sun_variance_ba72.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402
from PIL import Image  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import get_device  # noqa: E402

import blockmix_ba72 as bm  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
import sunblock_pipeline_ba72 as sp  # noqa: E402
from blocking_detection_features import ShapeDescriptor  # noqa: E402
from blocking_detection_flux_ladder import CALIBRATED_SUNSHAPE_STD_MRAD, LadderRenderer  # noqa: E402
from blocking_detection_sunsize import stat_variance  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402

OUT = gen._ROOT / "new_outputs" / "BA72" / "sun_size_explained"
SUNS = bm.DET_CURVE_SUNS
PHOTO = 0          # train index of the example photo (blocked in the dataset)
SEEDS = bm.DET_PRED_SEEDS
COL = {"clean": "#8C8C8C", "blocked": "#D55E00", "line": "#0072B2", "photo": "#000000"}


def _ellipse(ax, d: ShapeDescriptor, color: str) -> None:
    """Draw the 1-sigma and 2-sigma spread ellipse of a spot (plate metres)."""
    vals, vecs = np.linalg.eigh(d.cov)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    for k in (1, 2):
        ax.add_patch(Ellipse(d.mu, 2 * k * np.sqrt(vals[1]), 2 * k * np.sqrt(vals[0]), angle=angle,
                             fill=False, color=color, lw=1.5, ls="-" if k == 1 else "--"))
    ax.plot(*d.mu, "+", color=color, ms=10, mew=2)


def _show(ax, d: ShapeDescriptor, w: float, h: float, vmax: float, title: str, color: str = "w") -> None:
    ax.imshow(d.img, origin="lower", extent=(-w / 2, w / 2, -h / 2, h / 2), cmap="inferno", vmin=0, vmax=vmax)
    _ellipse(ax, d, color)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("right [m]")


def step1(r: LadderRenderer, k: int) -> dict:
    """Step 1 of blockmix_ba72.score for one photo, keeping the pieces for plotting."""
    d = sp.data_dir() / "dataset" / "train" / bm.HID / f"{k:04d}"
    cal = json.loads((d / "calibration_properties.json").read_text())
    photo = np.flipud(np.asarray(Image.open(d / "flux_image.png"), dtype=np.float32) / 255.0).copy()
    tt = int(cal["target_area_index"])
    sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=r.device).view(1, 4)
    aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=r.device).view(1, 4)
    w, h = target_plate_dimensions(r.scenario, tt)
    seed = [500_000]

    def renders() -> list[np.ndarray]:
        out = []
        for i in range(SEEDS):
            f, _ = r.render(sun, [], None, False, seed=seed[0] + i, blur_sigma=0, aim_point=aim, target_index=tt)
            out.append(np.round(f / f.max() * 255) / 255)
        seed[0] += SEEDS
        return out

    gt = ShapeDescriptor(photo, w, h)
    r.set_sunshape(CALIBRATED_SUNSHAPE_STD_MRAD)
    for _ in range(3):  # aim the prediction so its centre lands on the photo's centre
        base = ShapeDescriptor(np.mean(renders(), axis=0), w, h).mu
        cols = []
        for axis in (0, 2):
            aim[0, axis] += bm.AIM_STEP_M
            cols.append((ShapeDescriptor(np.mean(renders(), axis=0), w, h).mu - base) / bm.AIM_STEP_M)
            aim[0, axis] -= bm.AIM_STEP_M
        step = np.linalg.inv(np.column_stack(cols)) @ (gt.mu - base)
        aim[0, 0] += float(step[0])
        aim[0, 2] += float(step[1])
    imgs, var = {}, {}
    for s in SUNS:
        r.set_sunshape(s)
        rr = renders()
        imgs[s] = ShapeDescriptor(np.mean(rr, axis=0), w, h)
        var[s] = float(np.mean([stat_variance(ShapeDescriptor(f, w, h)) for f in rr]))
    k_fit, a_fit = np.polyfit(np.square(SUNS), [var[s] for s in SUNS], 1)
    s_hat = float(np.sqrt(max((stat_variance(gt) - a_fit) / k_fit, 1.0)))
    return {"gt": gt, "imgs": imgs, "var": var, "k": k_fit, "a": a_fit, "s_hat": s_hat, "w": w, "h": h}


def plot_idea(p: dict, truth: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    vmax = max(d.img.max() for d in p["imgs"].values())
    for ax, s in zip(axes, SUNS):
        d = p["imgs"][s]
        sx, sy = np.sqrt(np.diag(d.cov))
        _show(ax, d, p["w"], p["h"], vmax, f"sun size {s} mrad\nspread: {sx:.2f} m wide, {sy:.2f} m tall")
    axes[0].set_ylabel("up [m]")
    fig.suptitle("Same heliostat, same moment, no blocking: only the sun size changes.  A bigger sun gives a wider spot"
                 "\n(ellipses: 1 and 2 standard deviations of the flux around its centre +)", fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT / "1_bigger_sun_wider_spot.png", dpi=150)
    plt.close(fig)


def plot_method(p: dict, truth: dict, records: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1.25, 1]})
    gt = p["gt"]
    _show(axes[0], gt, p["w"], p["h"], gt.img.max(), f"A. the photo (true sun {truth['sun_mrad']:.2f} mrad, "
          f"{truth['blocked_pct']:.0f} % blocked)\nspread = {stat_variance(gt):.3f} m²")
    axes[0].set_ylabel("up [m]")

    ax = axes[1]
    x = np.linspace(0, 5.0, 200)
    ax.plot(x, p["a"] + p["k"] * x ** 2, color=COL["line"], lw=2, label="fitted line: spread = a + k · sun²")
    ax.plot(SUNS, [p["var"][s] for s in SUNS], "o", color=COL["line"], ms=9, label="blocking-free renders")
    v = stat_variance(gt)
    ax.hlines(v, 0, p["s_hat"], color=COL["photo"], ls="--", lw=1.5)
    ax.vlines(p["s_hat"], 0, v, color=COL["photo"], ls="--", lw=1.5)
    ax.plot(p["s_hat"], v, "*", color=COL["photo"], ms=16, label="the photo's spread")
    ax.annotate(f"estimated sun\n{p['s_hat']:.2f} mrad\n(true {truth['sun_mrad']:.2f})", (p["s_hat"], 0),
                xytext=(p["s_hat"] - 1.6, v * 0.25), fontsize=10, arrowprops=dict(arrowstyle="->"))
    ax.annotate(f"a = {p['a']:.3f} m²: spread the spot\nwould have with a point sun\n(mirror shape, canting, focus)",
                (0, p["a"]), xytext=(0.25, p["a"] + 0.35 * (v - p["a"]) + 0.02), fontsize=9,
                arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(0, 5)
    ax.set_ylim(0, None)
    ax.set_xlabel("sun size [mrad]")
    ax.set_ylabel("spread of the spot [m²]")
    ax.set_title("B. calibrate spread vs sun size for THIS photo, then read it off", fontsize=10)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[2]
    for group, blocked in (("clean", False), ("blocked", True)):
        rs = [x for x in records if x["truly_blocked"] == blocked]
        ax.plot([x["sun_true"] for x in rs], [x["sun_fit"] for x in rs], "o", color=COL[group], ms=7,
                label=f"{group} ({len(rs)}), median error "
                      f"{np.median([x['sun_fit'] - x['sun_true'] for x in rs]):+.2f} mrad")
    ax.plot([2.9, 4.1], [2.9, 4.1], color="k", lw=1)
    ax.set_xlabel("true sun size [mrad]")
    ax.set_ylabel("estimated sun size [mrad]")
    ax.set_title("C. all 49 simulated photos (sun random 3-4 mrad)", fontsize=10)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "2_reading_the_sun_size.png", dpi=150)
    plt.close(fig)


def plot_blocking(device, k: int, truth: dict) -> dict:
    """Same photo, same sun: clean vs blocked (true tilts); compared with a 0.5 mrad sun change."""
    world = sp.SunVarWorld(sp.DRAW, device)
    i = world.boundaries["train"][0] + k
    w, h = target_plate_dimensions(world.scenario, int(world.targets[i].item()))
    rows = {world.hg.names[x]: x for x in world.real_blockers(i)}
    tilts = {rows[n]: t for n, t in truth["tilts"].items()}
    s0 = truth["sun_mrad"]
    desc = {}
    for name, sun, tl in (("clean", s0, None), ("blocked", s0, tilts), ("sun -0.5", s0 - 0.5, None),
                          ("sun +0.5", s0 + 0.5, None)):
        world.set_sun(sun)
        f = np.mean([world.render_tilts(i, tl, seed=700_000 + j)[0] for j in range(SEEDS)], axis=0)
        desc[name] = ShapeDescriptor(np.flipud(f), w, h)
    v = {n: stat_variance(d) for n, d in desc.items()}
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8), gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})
    vmax = max(desc["clean"].img.max(), desc["blocked"].img.max())
    shift_cm = 100 * np.linalg.norm(desc["blocked"].mu - desc["clean"].mu)
    _show(axes[0], desc["clean"], w, h, vmax, f"clean, sun {s0:.2f} mrad\nspread {v['clean']:.3f} m²")
    _show(axes[1], desc["blocked"], w, h, vmax, f"{truth['blocked_pct']:.0f} % of the light blocked, same sun\n"
          f"spread {v['blocked']:.3f} m², centre moved {shift_cm:.0f} cm")
    diff = desc["blocked"].img * (1 - truth["blocked_pct"] / 100) - desc["clean"].img  # in the clean spot's units
    lim = np.abs(diff).max()
    axes[2].imshow(diff, origin="lower", extent=(-w / 2, w / 2, -h / 2, h / 2), cmap="RdBu", vmin=-lim, vmax=lim)
    axes[2].set_title("where the light went missing (blocked - clean)\nred = light lost: spread over the whole spot, no hole", fontsize=10)
    axes[2].set_xlabel("right [m]")
    axes[0].set_ylabel("up [m]")
    ax = axes[3]
    names = ["sun -0.5", "blocked", "sun +0.5"]
    diffs = [v[n] - v["clean"] for n in names]
    colors = [COL["line"], COL["blocked"], COL["line"]]
    ax.bar(range(3), diffs, color=colors, width=0.6)
    for j, dv in enumerate(diffs):
        ax.text(j, dv, f"{dv:+.3f}", ha="center", va="bottom" if dv > 0 else "top", fontsize=10)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(range(3), ["sun 0.5 mrad\nsmaller", f"{truth['blocked_pct']:.0f} % blocked", "sun 0.5 mrad\nlarger"])
    ax.set_ylabel("change in spread vs the clean spot [m²]")
    k_slope = 2 * s0 * (v["sun +0.5"] - v["sun -0.5"]) / ((s0 + 0.5) ** 2 - (s0 - 0.5) ** 2)
    ax.set_title(f"what blocking does to the spread, in sun-size terms:\n"
                 f"about {(v['blocked'] - v['clean']) / k_slope:+.2f} mrad", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "3_blocking_barely_matters.png", dpi=150)
    plt.close(fig)
    return v


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = get_device()
    truth = json.loads((sp.data_dir() / "truth.json").read_text())
    records = json.loads((sp.OUT / "records.json").read_text())
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    p = step1(r, PHOTO)
    print(f"photo {PHOTO}: a={p['a']:.4f} k={p['k']:.4f} var={stat_variance(p['gt']):.4f} "
          f"s_hat={p['s_hat']:.3f} true={truth[PHOTO]['sun_mrad']:.3f} vars={p['var']}")
    plot_idea(p, truth[PHOTO])
    plot_method(p, truth[PHOTO], records)
    heavy = max((t for t in truth if t["blocked"]), key=lambda t: t["blocked_pct"])
    v = plot_blocking(device, heavy["train_index"], heavy)
    print(f"blocking example photo {heavy['train_index']} ({heavy['blocked_pct']:.1f} %): {v}")


if __name__ == "__main__":
    main()
