"""How far is the flux centroid from the true aim? One GIF per target, sunrise to sunset.

With the TRUE kinematics theta*, the heliostat is aimed so its true reflection axis hits the aim
point; the dataset image rendered there has its centroid slightly off that point. Every sample of
the dataset (train, val and test) is shown, split by target. Left: the whole target with the true
aim (green x) and the image centroid (blue dot); right: a zoom around the true aim with the offset
between the two in mrad (pointing angle at the mirror) and cm (on the target). Images get the
training preprocessing (2 bilinear up/down rounds, sigma 4.5, normalize); the centroid is the
raw image's, as the dataset stores it.

Usage
-----
    python make_aim_offset_gif.py AA30              # no blocking (defl_free)
        # -> new_outputs/AA30/dataset_flux/aa30_aim_offset_<target>.gif
"""
from __future__ import annotations

import json
import logging
import sys

HELIOSTAT = sys.argv[1] if len(sys.argv) > 1 else "AA30"
VARIANT = sys.argv[2] if len(sys.argv) > 2 else "defl_free"
sys.argv = [sys.argv[0], HELIOSTAT, VARIANT]         # module constants of make_dataset_flux_gif

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402

import centroid_scatter_same_aim as csa  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
import make_dataset_flux_gif as mdf  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402
from fine_error_learning.pipeline import preprocess_predicted_flux  # noqa: E402
from make_convergence_gif import gif_palette  # noqa: E402

SPLITS = ("train", "val", "test")
TOTAL_S = 20.0
BG, INK, MUTED = "#111418", "#C8CDD4", "#8C939E"
TRUE_STYLE = dict(marker="x", ls="none", color="#5CE68A", mew=3.0)
CEN_STYLE = dict(marker="o", ls="none", color="#7FB8E0", mec="white")
SHORT = {"solar_tower_juelich_lower": "lower", "solar_tower_juelich_upper": "upper",
         "multi_focus_tower": "multifocus"}
log = logging.getLogger("aim_offset_gif")
TOWER: list = []        # set by collect(), reused for the scale bar
DEV: list = []


def collect(device) -> list[dict]:
    gen.DATASET_ROOT = mdf.DATASET
    csa.VARIANT = VARIANT
    tower = mdf.csa_scenario_tower(device)
    TOWER.append(tower)
    DEV.append(device)
    frames = []
    for sp in SPLITS:
        recs = csa.measure(HELIOSTAT, device, sp)
        dirs = sorted((mdf.DATASET / VARIANT / "dataset" / sp / HELIOSTAT).glob("[0-9]*"))
        assert len(dirs) == len(recs), (sp, len(dirs), len(recs))
        for d, r in zip(dirs, recs):
            raw = np.asarray(Image.open(d / "flux_image.png"), dtype=np.float32) / 255.0
            props = json.loads((d / "calibration_properties.json").read_text())
            cx, cy = mdf.centre_of_mass(raw)
            ti = props["target_area_index"]
            ax_, ay_ = mdf.enu_to_pixel(tower, ti, raw.shape,
                                        np.array(props["aim_point_enu"][:3], np.float64), device)
            fcx, fcy = mdf.enu_to_pixel(tower, ti, raw.shape,
                                        np.array(props["focal_spot_enu"][:3], np.float64), device)
            frames.append({**r, "raw": raw, "cx": cx, "cy": cy, "ax": ax_, "ay": ay_, "ti": ti,
                           "aim": np.array(props["aim_point_enu"][:3], np.float64),
                           "split": sp, "sample": d.name,
                           "inv_check_px": float(np.hypot(fcx - cx, fcy - cy))})
    worst = max(f["inv_check_px"] for f in frames)
    log.info(f"inverse mapping check: max {worst:.2f} px")
    if worst > 0.5:
        raise SystemExit("bitmap inverse mapping disagrees with the stored centroids")
    return frames


def make_gif(target: str, frames: list[dict]) -> dict:
    frames = sorted(frames, key=lambda f: f["sun_az"])        # east -> west along the day
    h, w = frames[0]["raw"].shape
    gaps_px = np.array([np.hypot(f["cx"] - f["ax"], f["cy"] - f["ay"]) for f in frames])
    # zoom window half-size [px]: wide enough to keep the spot's shape, the markers still apart
    half = max(12.0, float(np.percentile(gaps_px, 90)) * 5.0)

    fig, (ax, zx) = plt.subplots(1, 2, figsize=(12.0, 6.9), gridspec_kw={"wspace": 0.06})
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(top=0.83, bottom=0.17, left=0.02, right=0.98)
    for a in (ax, zx):
        a.set_xticks([])
        a.set_yticks([])
    ax.axis("off")
    for s_ in zx.spines.values():
        s_.set_color(INK)
        s_.set_linewidth(1.2)
    img = ax.imshow(np.zeros((h, w)), cmap="inferno", origin="upper", vmin=0, vmax=1)
    zimg = zx.imshow(np.zeros((h, w)), cmap="inferno", origin="upper", vmin=0, vmax=1,
                     interpolation="bilinear")
    cross, = ax.plot([], [], **TRUE_STYLE, ms=13, zorder=8)
    dot, = ax.plot([], [], **CEN_STYLE, ms=8, mew=1.0, zorder=9)
    zcross, = zx.plot([], [], **TRUE_STYLE, ms=16, zorder=8)
    zdot, = zx.plot([], [], **CEN_STYLE, ms=10, mew=1.5, zorder=9)
    # 5 cm scale bar; px per cm from the target's pixel size (same inverse mapping as the markers)
    p0 = np.array(mdf.enu_to_pixel(TOWER[0], frames[0]["ti"], (h, w), frames[0]["aim"], DEV[0]))
    p1 = np.array(mdf.enu_to_pixel(TOWER[0], frames[0]["ti"], (h, w),       # 5 cm east
                                   frames[0]["aim"] + np.array([0.05, 0.0, 0.0]), DEV[0]))
    p2 = np.array(mdf.enu_to_pixel(TOWER[0], frames[0]["ti"], (h, w),       # 5 cm up
                                   frames[0]["aim"] + np.array([0.0, 0.0, 0.05]), DEV[0]))
    px_5cm = float(np.linalg.norm(p1 - p0))              # pixels need not be square:
    py_5cm = float(np.linalg.norm(p2 - p0))              # separate horizontal / vertical scale
    zbar, = zx.plot([], [], "-", color="white", lw=3, solid_capstyle="butt", zorder=9)
    zbar_txt = zx.text(0, 0, "5 cm", color="white", fontsize=11, fontweight="bold",
                       ha="left", va="center", zorder=9)
    zlink, = zx.plot([], [], "-", color="white", lw=1.6, alpha=0.9, zorder=7)
    window = ax.add_patch(plt.Rectangle((0, 0), 2 * half, 2 * half, fill=False, ec="white", lw=1.6,
                                        zorder=6))
    zoom = w / (2 * half)
    ax.set_title("whole target", color=INK, fontsize=11.5, pad=6)
    zx.set_title(f"zoom x{zoom:.0f} around the true aim (white box on the left)", color=INK,
                 fontsize=11.5, pad=6)
    ztxt = zx.text(0.5, -0.035, "", transform=zx.transAxes, ha="center", va="top",
                   fontsize=14, color="white", fontweight="bold")
    title = fig.suptitle("", fontsize=14, color="white", fontweight="semibold", y=0.97)
    sub = fig.text(0.5, 0.885, "", ha="center", fontsize=11, color="#AEB5C0")
    fig.legend(handles=[Line2D([], [], **TRUE_STYLE, ms=13,
                               label="true aim (where the true reflection axis hits)"),
                        Line2D([], [], **CEN_STYLE, ms=9, mew=1.2,
                               label="centroid of the flux image")],
               loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=2, frameon=False,
               fontsize=11, labelcolor=INK, columnspacing=3.0)
    fig.text(0.5, 0.015, "true kinematics theta*, recorded motor positions, no blocking;  "
             "view from the heliostat towards the tower", ha="center", fontsize=9,
             color="#6E7684", style="italic")

    images = []
    n = len(frames)
    for k, f in enumerate(frames):
        shown = preprocess_predicted_flux(torch.from_numpy(f["raw"]).unsqueeze(0), mdf.SIGMA,
                                          mdf.ROUNDS)[0].numpy()
        img.set_data(shown)
        zimg.set_data(shown)
        cross.set_data([f["ax"]], [f["ay"]])
        dot.set_data([f["cx"]], [f["cy"]])
        zcross.set_data([f["ax"]], [f["ay"]])
        zdot.set_data([f["cx"]], [f["cy"]])
        zlink.set_data([f["ax"], f["cx"]], [f["ay"], f["cy"]])
        zx.set_xlim(f["ax"] - half, f["ax"] + half)
        zx.set_ylim(f["ay"] + half, f["ay"] - half)
        window.set_xy((f["ax"] - half, f["ay"] - half))
        bx, by = f["ax"] - half * 0.9, f["ay"] + half * 0.85
        zbar.set_data([bx, bx, bx + px_5cm], [by - py_5cm, by, by])        # L: up and right
        zbar_txt.set_position((bx + px_5cm / 2 + half * 0.08, by - py_5cm / 2))
        ztxt.set_text(f"centroid is {f['gap_mrad']:.2f} mrad = {f['gap_cm']:.1f} cm "
                      f"off the true aim")
        title.set_text(f"{HELIOSTAT}, {mdf.TARGET_LABELS[target]}: flux centroid vs true aim"
                       f"   {k + 1}/{n}")
        sub.set_text(f"sun azimuth {f['sun_az']:.0f}°, elevation {f['sun_el']:.0f}°   |   "
                     f"{f['split']} sample")
        fig.canvas.draw()
        images.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(),
                                       fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1)
                      .convert("RGB"))
    plt.close(fig)

    base = gif_palette()
    images = [im.quantize(palette=base, dither=Image.NONE) for im in images]
    per = int(round(TOTAL_S * 1000 / n / 10)) * 10
    ms = [per] * n
    ms[-1] += int(TOTAL_S * 1000) - sum(ms)
    out = (gen._ROOT / "new_outputs" / HELIOSTAT / "dataset_flux"
           / f"{HELIOSTAT.lower()}_aim_offset_{SHORT[target]}.gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=ms, loop=0,
                   optimize=True)
    mr = np.array([f["gap_mrad"] for f in frames])
    cm = np.array([f["gap_cm"] for f in frames])
    stats = {"target": target, "n": n, "gif": str(out),
             "gap_mrad_median": float(np.median(mr)), "gap_mrad_max": float(mr.max()),
             "gap_cm_median": float(np.median(cm)), "gap_cm_max": float(cm.max())}
    log.info(json.dumps(stats))
    return stats


def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    device = get_device()
    frames = collect(device)
    by_target: dict[str, list] = {}
    for f in frames:
        by_target.setdefault(f["target"], []).append(f)
    stats = [make_gif(t, fs) for t, fs in sorted(by_target.items())]
    (gen._ROOT / "new_outputs" / HELIOSTAT / "dataset_flux" / "aim_offset_by_target.json"
     ).write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
