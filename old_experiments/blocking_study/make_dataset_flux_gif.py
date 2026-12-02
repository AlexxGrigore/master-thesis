"""Animate a synthetic dataset's training flux images, sunrise to sunset.

One frame per training sample, ordered by sun azimuth (east to west, i.e. along the sun's daily
path; the samples come from different dates). Each image is shown after the preprocessing the
training applies (2 bilinear up/down rounds, Gaussian sigma 4.5, peak-normalize). Two markers:
the true reflection axis, i.e. the sample's aim point (`aim_point_enu`, the target centre or the
real sample's centroid depending on how the dataset was generated), and the image centroid,
computed on the raw image exactly as the training target c_gt was. The aim point is placed on the
image through ARTIST's own bitmap-to-target mapping, inverted.

The images are displayed as seen from the heliostat looking at the tower (bitmap row 0 = top,
column 0 = east). The per-sample blocked fraction and centroid-axis gap come from re-rendering
the samples (`centroid_scatter_same_aim.measure`), whose vertical offsets are also used to check
that the image orientation is the right way up.

Usage
-----
    python make_dataset_flux_gif.py AO36                # datasets/synthetic/ao36_study, defl_block
    python make_dataset_flux_gif.py AO36 defl_free      # the no-blocking twin
    python make_dataset_flux_gif.py AA23 defl_free
    python make_dataset_flux_gif.py AA30 defl_free centre   # the centre-aimed dataset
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
sys.path.insert(0, str(_here.parents[1]))
sys.path.insert(0, str(_here))
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402
from fine_error_learning.pipeline import preprocess_predicted_flux  # noqa: E402

import centroid_scatter_same_aim as csa  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
from gen_study_dataset import dataset_root  # noqa: E402
from make_convergence_gif import gif_palette  # noqa: E402

HELIOSTAT = sys.argv[1] if len(sys.argv) > 1 else "AO36"
VARIANT = sys.argv[2] if len(sys.argv) > 2 else "defl_block"
TAG = sys.argv[3] if len(sys.argv) > 3 else ""          # dataset tag, e.g. "centre"
DATASET = dataset_root(HELIOSTAT, TAG)
_SUFFIX = {"defl_block": "", "defl_free": "_noblocking"}[VARIANT] + (f"_{TAG}" if TAG else "")
OUT = (gen._ROOT / "new_outputs" / HELIOSTAT / "dataset_flux"
       / f"{HELIOSTAT.lower()}_train_flux_sunrise_to_sunset{_SUFFIX}.gif")
BLOCKING = gen.VARIANTS[VARIANT][1]
TOTAL_S = 20.0
SIGMA, ROUNDS = 4.5, 2
MIN_INSET_HALF_PX = 3          # zoom window half-size floor; it grows with the largest offset
TARGET_LABELS = csa.TARGET_LABELS


def enu_to_pixel(solar_tower, target_index: int, shape, p: np.ndarray, device) -> tuple[float, float]:
    """Invert bitmap_coordinates_to_target_coordinates (affine) for one target: ENU -> (col, row).

    ARTIST's bitmap coordinates are the image's (column, row); mapping the image centroid through
    the forward function reproduces the stored focal_spot_enu to 0.05 cm.
    """
    pts = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], device=device)
    enu = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=pts, bitmap_resolution=torch.tensor([shape[0], shape[1]]),
        solar_tower=solar_tower, target_area_indices=torch.tensor([target_index]).expand(3),
        device=device)[:, :3].cpu().numpy().astype(np.float64)
    a, b = enu[1] - enu[0], enu[2] - enu[0]
    (col, row), *_ = np.linalg.lstsq(np.stack([a, b], axis=1), p - enu[0], rcond=None)
    return float(col), float(row)


def centre_of_mass(img: np.ndarray) -> tuple[float, float]:
    rows, cols = np.indices(img.shape)
    m = img.sum()
    return float((cols * img).sum() / m), float((rows * img).sum() / m)


def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    log = logging.getLogger("flux_gif")

    gen.DATASET_ROOT = DATASET               # measure()/load_train() read the module global
    csa.VARIANT = VARIANT
    device = get_device()
    recs = csa.measure(HELIOSTAT, device)
    dirs = sorted((DATASET / VARIANT / "dataset" / "train" / HELIOSTAT).glob("[0-9]*"))
    assert len(dirs) == len(recs)
    tower = csa_scenario_tower(device)

    frames = []
    for d, r in zip(dirs, recs):
        raw = np.asarray(Image.open(d / "flux_image.png"), dtype=np.float32) / 255.0
        props = json.loads((d / "calibration_properties.json").read_text())
        cx, cy = centre_of_mass(raw)
        h, w = raw.shape
        aim = np.array(props.get("aim_point_enu", [np.nan] * 3)[:3], dtype=np.float64)
        if np.isnan(aim).any():               # centre-aimed datasets store no aim point
            ax_, ay_ = (w - 1) / 2, (h - 1) / 2
        else:
            ax_, ay_ = enu_to_pixel(tower, props["target_area_index"], raw.shape, aim, device)
        # the centroid through the same inverse must land on the stored focal spot
        fcx, fcy = enu_to_pixel(tower, props["target_area_index"], raw.shape,
                                np.array(props["focal_spot_enu"][:3], np.float64), device)
        frames.append({**r, "raw": raw, "cx": cx, "cy": cy, "ax": ax_, "ay": ay_,
                       "inv_check_px": float(np.hypot(fcx - cx, fcy - cy)), "sample": d.name})
    worst = max(f["inv_check_px"] for f in frames)
    log.info(f"inverse mapping check (stored centroid vs image centroid): max {worst:.2f} px")
    if worst > 0.5:
        raise SystemExit("bitmap inverse mapping disagrees with the stored centroids -- not writing")
    frames.sort(key=lambda f: f["sun_az"])   # east -> west along the day

    # orientation check: with row 0 = top, a centroid ABOVE the axis (dv > 0) has a smaller row
    # (needs offsets clearly above a pixel; without blocking they are ~0.1 mrad, so it may skip)
    votes = [np.sign(f["ay"] - f["cy"]) == np.sign(f["dv_mrad"])
             for f in frames if abs(f["dv_mrad"]) > 0.3]
    if len(votes) >= 10:
        agree = float(np.mean(votes))
        log.info(f"image orientation vs re-rendered vertical offset: {agree * 100:.0f}% agree")
        if agree < 0.9:
            raise SystemExit("image up/down does not match the re-rendered offsets -- not writing")
    else:
        log.info(f"orientation check skipped: only {len(votes)} samples with a clear vertical offset")

    largest = max(np.hypot(f["cx"] - f["ax"], f["cy"] - f["ay"]) for f in frames)
    INSET_HALF_PX = max(MIN_INSET_HALF_PX, int(np.ceil(largest * 1.6)))

    fig, ax = plt.subplots(figsize=(6.4, 6.9))
    fig.patch.set_facecolor("#111418")
    fig.subplots_adjust(top=0.84, bottom=0.13, left=0.04, right=0.96)
    ax.axis("off")
    img = ax.imshow(np.zeros((h, w)), cmap="inferno", origin="upper", vmin=0, vmax=1)
    cross, = ax.plot([], [], "x", color="#5CE68A", ms=13, mew=2.6, zorder=8)
    dot, = ax.plot([], [], "o", color="#7FB8E0", ms=8, mec="white", mew=1.0, zorder=9)

    # The gap is 1-4 px (~3 cm/px) on the full target, so the markers overlap there;
    # a magnified window around the aim point makes the offset readable.
    ins = ax.inset_axes([0.60, 0.02, 0.38, 0.38])
    ins_img = ins.imshow(np.zeros((h, w)), cmap="inferno", origin="upper", vmin=0, vmax=1)
    ins.set_xticks([])
    ins.set_yticks([])
    for s_ in ins.spines.values():
        s_.set_color("#C8CDD4")
        s_.set_linewidth(1.2)
    ins_cross, = ins.plot([], [], "x", color="#5CE68A", ms=16, mew=3, zorder=8)
    ins_dot, = ins.plot([], [], "o", color="#7FB8E0", ms=11, mec="white", mew=1.3, zorder=9)
    link, = ins.plot([], [], "-", color="#7FB8E0", lw=2.2, zorder=7)
    ins_txt = ins.text(0.5, 0.05, "", transform=ins.transAxes, ha="center", va="bottom",
                       fontsize=10, color="black", fontweight="bold")   # on the bright core
    zoom = (0.38 * w) / (2 * INSET_HALF_PX)
    ins.set_title(f"zoom x{zoom:.0f} on the aim point", fontsize=8.5, color="#C8CDD4", pad=3)
    window = ax.add_patch(plt.Rectangle((0, 0), 2 * INSET_HALF_PX, 2 * INSET_HALF_PX,
                                        fill=False, ec="#C8CDD4", lw=0.9, zorder=6))
    title = fig.suptitle("", fontsize=13, color="white", fontweight="semibold", y=0.965)
    sub = fig.text(0.5, 0.895, "", ha="center", fontsize=10.5, color="#AEB5C0")
    fig.text(0.5, 0.085, "green x: true reflection axis (the aim point)     blue: image centroid",
             ha="center", fontsize=9, color="#8C939E")
    fig.text(0.5, 0.05, "view from the heliostat towards the tower", ha="center", fontsize=8.5,
             color="#6E7684", style="italic")
    # sunrise -> sunset progress strip
    bar = fig.add_axes([0.18, 0.015, 0.64, 0.018])
    bar.set_xlim(0, 1)
    bar.set_ylim(0, 1)
    bar.axis("off")
    bar.add_patch(plt.Rectangle((0, 0.35), 1, 0.3, color="#2A2F37"))
    prog = bar.add_patch(plt.Rectangle((0, 0.35), 0, 0.3, color="#D98E4A"))
    fig.text(0.16, 0.024, "sunrise", ha="right", va="center", fontsize=8.5, color="#8C939E")
    fig.text(0.84, 0.024, "sunset", ha="left", va="center", fontsize=8.5, color="#8C939E")

    images = []
    n = len(frames)
    for k, f in enumerate(frames):
        shown = preprocess_predicted_flux(torch.from_numpy(f["raw"]).unsqueeze(0), SIGMA,
                                          ROUNDS)[0].numpy()
        img.set_data(shown)
        ins_img.set_data(shown)
        cross.set_data([f["ax"]], [f["ay"]])
        ins_cross.set_data([f["ax"]], [f["ay"]])
        ins.set_xlim(f["ax"] - INSET_HALF_PX, f["ax"] + INSET_HALF_PX)
        ins.set_ylim(f["ay"] + INSET_HALF_PX, f["ay"] - INSET_HALF_PX)
        window.set_xy((f["ax"] - INSET_HALF_PX, f["ay"] - INSET_HALF_PX))
        dot.set_data([f["cx"]], [f["cy"]])
        ins_dot.set_data([f["cx"]], [f["cy"]])
        link.set_data([f["ax"], f["cx"]], [f["ay"], f["cy"]])
        ins_txt.set_text(f"{f['gap_cm']:.1f} cm = {f['gap_mrad']:.2f} mrad")
        aim_txt = ", aimed at target centre" if TAG == "centre" else ""
        title.set_text(f"{HELIOSTAT} training images, {'with' if BLOCKING else 'no'} blocking"
                       f"{aim_txt}   {k + 1}/{n}")
        blk = f"{f['blocked'] * 100:.0f}% of rays blocked" if BLOCKING else "no neighbours"
        sub.set_text(f"sun azimuth {f['sun_az']:.0f}°, elevation {f['sun_el']:.0f}°   |   "
                     f"{TARGET_LABELS[f['target']]}\n"
                     f"{blk}   |   centroid {f['gap_mrad']:.2f} mrad = {f['gap_cm']:.1f} cm "
                     f"from the true axis")
        prog.set_width((k + 1) / n)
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
    OUT.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(OUT, save_all=True, append_images=images[1:], duration=ms, loop=0,
                   optimize=True)
    (OUT.parent / f"frames{_SUFFIX}.json").write_text(json.dumps(
        [{k: v for k, v in f.items() if k != "raw"} for f in frames], indent=1))


def csa_scenario_tower(device):
    from heliostat_context import load_neighbourhood_scenario
    return load_neighbourhood_scenario(HELIOSTAT, "real", device,
                                       surface_points_per_facet=2).solar_tower
    log.info(f"wrote {OUT} ({n} frames, {sum(ms) / 1000:.1f} s, "
             f"{OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
