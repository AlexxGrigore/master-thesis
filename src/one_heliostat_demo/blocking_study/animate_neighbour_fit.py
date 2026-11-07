"""Animated sketch for slides: fitting the neighbour's tilt by matching the predicted flux to the measured one.

Side view in the style of blocking_sketch_original_fixed.png. The neighbour tilts from horizontal to vertical
in 20 steps; a fan of reflected rays is traced in 2D (a ray is blocked if it crosses the neighbour's mirror).
The measured (GT) spot is the one produced at step 12; at every step the predicted spot is drawn next to it,
with the mismatch (misplaced flux), and a green halo marks the step that reproduces the measurement.

Output: new_outputs/BA72/blockmix/presentation/neighbour_fit.gif
"""

from __future__ import annotations

import io
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[3] / "new_outputs" / "BA72" / "blockmix" / "presentation" / "neighbour_fit.gif"
N_STEPS, REF = 20, 12                       # the measured spot comes from step 12 (1-based)
TILTS = np.linspace(0.0, 90.0, N_STEPS)     # neighbour mirror angle from horizontal [deg]
ORIGIN = np.array([0.0, 0.62])              # aiming heliostat mirror centre
NB_PIVOT, NB_HALF = np.array([7.75, 1.04]), float(np.hypot(0.55, 0.22))  # same length as the aiming mirror;
# position chosen so the sketch's own ray blocking follows the real blocked fraction (within ~3 points)
TARGET_X, SPOT_Y, SPOT_R = 13.0, 2.6, 0.75  # target plate position, spot centre and radius (side view)
N_RAYS = 60
COL = {"ray": "#E8A33D", "blocked": "#B5475B", "mirror": "#2B2B2B", "post": "#9A9A90", "good": "#2EA84A"}


def rays_blocked(tilt_deg: float) -> np.ndarray:
    """For each ray of the fan (bottom to top of the spot): does it cross the neighbour's mirror?"""
    heights = np.linspace(SPOT_Y - SPOT_R, SPOT_Y + SPOT_R, N_RAYS)
    t = np.radians(tilt_deg)
    a = NB_PIVOT - NB_HALF * np.array([np.cos(t), -np.sin(t)])  # rotated clockwise from horizontal
    b = NB_PIVOT + NB_HALF * np.array([np.cos(t), -np.sin(t)])
    out = []
    for h in heights:
        p, q = ORIGIN, np.array([TARGET_X, h])
        d1, d2 = q - p, b - a
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-12:
            out.append(False)
            continue
        u = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / den
        v = ((a[0] - p[0]) * d1[1] - (a[1] - p[1]) * d1[0]) / den
        out.append(0 < u < 1 and 0 <= v <= 1)
    return np.array(out)


def spot_image(blocked: np.ndarray, n: int = 121) -> np.ndarray:
    """Front view of the spot: Gaussian disc, rows whose rays are blocked removed (bottom = row 0)."""
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    img = np.exp(-(x ** 2 + y ** 2) / (2 * 0.33 ** 2)) * (x ** 2 + y ** 2 <= 1)
    ray_rows = np.clip(((np.linspace(-1, 1, N_RAYS) + 1) / 2 * (n - 1)).round().astype(int), 0, n - 1)
    keep = np.ones(n, bool)
    for r, bl in zip(ray_rows, blocked):
        if bl:
            keep[max(r - 1, 0):r + 2] = False
    return img * keep[:, None]


def misplaced(a: np.ndarray, b: np.ndarray) -> float:
    return 0.5 * np.abs(a / a.sum() - b / b.sum()).sum() * 100


def frame(k: int, gt: np.ndarray, real: dict | None = None) -> Image.Image:
    """real: {"imgs": [...], "blocked": [...], "vmax": v} from real_images(); None = schematic spots."""
    tilt = TILTS[k]
    if real is None:
        blocked = geometric = rays_blocked(tilt)
        pred = spot_image(blocked)
    else:  # sketch rays from the sketch geometry (consistent with the drawn mirror); text and images are real
        geometric = rays_blocked(tilt)
        # where the real render blocks more than the sketch geometry (first steps), the lowest rays are red too
        blocked = geometric | (np.arange(N_RAYS) < round(real["blocked"][k] / 100 * N_RAYS))
        pred = real["imgs"][k]
    match = k == REF - 1
    fig = plt.figure(figsize=(14, 5.6))
    ax = fig.add_axes([0.0, 0.0, 0.72, 1.0])
    ax.set_xlim(-1.6, 14.4)
    ax.set_ylim(-0.6, 5.2)
    ax.set_aspect("equal")
    ax.set_axis_off()
    # sun and incoming light
    ax.add_patch(Circle((-0.6, 4.6), 0.38, color="#E8A33D"))
    ax.plot([-0.45, ORIGIN[0]], [4.25, ORIGIN[1]], color="#9A9A90", lw=1.8)
    # ground posts and mirrors
    for x in (ORIGIN[0], NB_PIVOT[0]):
        ax.plot([x, x], [-0.3, ORIGIN[1] if x == ORIGIN[0] else NB_PIVOT[1]], color=COL["post"], lw=3)
    ax.plot([ORIGIN[0] - 0.55, ORIGIN[0] + 0.55], [ORIGIN[1] + 0.22, ORIGIN[1] - 0.22], color=COL["mirror"], lw=6,
            solid_capstyle="round")
    t = np.radians(tilt)
    d = NB_HALF * np.array([np.cos(t), -np.sin(t)])
    ax.plot([NB_PIVOT[0] - d[0], NB_PIVOT[0] + d[0]], [NB_PIVOT[1] - d[1], NB_PIVOT[1] + d[1]], color=COL["mirror"],
            lw=6, solid_capstyle="round")
    # tower and target
    ax.add_patch(Rectangle((TARGET_X - 0.22, -0.3), 0.44, SPOT_Y - SPOT_R - 0.05, fc="#DDD8CE", ec="#8A8076", lw=1.5))
    ax.add_patch(Rectangle((TARGET_X - 0.1, SPOT_Y - 1.0), 0.2, 2.0, fc="#DCE6F2", ec="#3D6DA6", lw=2.5))
    # rays (every 6th drawn)
    heights = np.linspace(SPOT_Y - SPOT_R, SPOT_Y + SPOT_R, N_RAYS)
    for h, bl, geo in list(zip(heights, blocked, geometric))[::6]:
        if bl:
            xs = np.linspace(ORIGIN[0], TARGET_X, 200)
            ys = ORIGIN[1] + (h - ORIGIN[1]) * (xs - ORIGIN[0]) / (TARGET_X - ORIGIN[0])
            p0, p1 = NB_PIVOT - d, NB_PIVOT + d
            d1, d2 = np.array([TARGET_X, h]) - ORIGIN, p1 - p0
            u = ((p0[0] - ORIGIN[0]) * d2[1] - (p0[1] - ORIGIN[1]) * d2[0]) / (d1[0] * d2[1] - d1[1] * d2[0])
            hit = xs <= (ORIGIN[0] + u * d1[0] if geo else NB_PIVOT[0])  # not on the drawn mirror: stop at it
            ax.plot(xs[hit], ys[hit], color=COL["blocked"], lw=1.8)
            ax.plot(xs[~hit], ys[~hit], color=COL["blocked"], lw=1.0, ls=":", alpha=0.5)
        else:
            ax.plot([ORIGIN[0], TARGET_X], [ORIGIN[1], h], color=COL["ray"], lw=1.8)
    ax.text(ORIGIN[0], -0.55, "aiming heliostat", ha="center", fontsize=13)
    ax.text(NB_PIVOT[0] + 0.3, -0.55, "neighbour", ha="center", fontsize=13)
    ax.text(TARGET_X, -0.55, "target", ha="center", fontsize=13)
    if real is not None:  # below the rays, right of the neighbour
        ax.text(NB_PIVOT[0] + 0.7, NB_PIVOT[1] - 0.55, f"{real['blocked'][k]:.0f} % blocked", fontsize=13,
                color="#B5475B")
    # right: measured vs predicted spot
    for pos, img, label in (([0.745, 0.57, 0.2, 0.38], gt, "measured (GT)"), ([0.745, 0.06, 0.2, 0.38], pred,
                                                                           "prediction")):
        axi = fig.add_axes(pos)
        if real is None:
            axi.imshow(img, origin="lower", cmap="inferno", vmin=0, vmax=1)
        else:
            axi.imshow(img, cmap="inferno", vmin=0, vmax=img.max())  # each image on its own peak (shape only)
        axi.set_axis_off()
        axi.text(1.08, 0.5, label, transform=axi.transAxes, rotation=90, va="center", ha="center", fontsize=13)
        if label == "prediction" and match:
            axi.add_patch(FancyBboxPatch((-0.04, -0.04), 1.08, 1.08, transform=axi.transAxes, boxstyle="round,pad=0.01",
                                         fill=False, ec=COL["good"], lw=7, clip_on=False))
    fig.text(0.845, 0.505, f"mismatch {misplaced(gt, pred):.0f} %", ha="center", va="center", fontsize=14,
             color=COL["good"] if match else "0.25", fontweight="bold" if match else "normal")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


REAL_PHOTO = 22   # simulated BA72 photo (3-tilt world, draw 0) where AZ70 alone blocks up to ~28 %


def real_images() -> dict:
    """ARTIST renders of the photo with only AZ70 tilted (others stowed), step k = tilt k/19 * 90 deg from flat."""
    import json
    import logging
    import sys
    import torch
    from scipy.ndimage import gaussian_filter
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    logging.disable(logging.WARNING)
    import sunblock_pipeline_ba72 as sp
    world = sp.SunVarWorld(0, torch.device("cpu"))
    i = world.boundaries["train"][0] + REAL_PHOTO
    world.set_sun(json.loads((sp.data_dir() / "truth.json").read_text())[REAL_PHOTO]["sun_mrad"])
    rows = world.real_blockers(i)
    az70 = next(r for r in rows if world.hg.names[r] == "AZ70")
    imgs, blocked = [], []
    for tilt_deg in TILTS:
        t = 1.0 - tilt_deg / 90.0  # blocker convention: 1 = flat (stowed), 0 = upright facing the beam
        f, bf, _ = world.render_tilts(i, {r: (t if r == az70 else 1.0) for r in rows}, seed=7)
        imgs.append(gaussian_filter(f, 4.5))  # like the training smoothing
        blocked.append(bf * 100)
    clean_total = imgs[0].sum()
    imgs = [im / clean_total for im in imgs]  # blocked light stays missing (same scale as the unblocked spot)
    rows_, cols_ = np.indices(imgs[0].shape)  # crop a window around the unblocked spot's centroid
    cy = int(round((rows_ * imgs[0]).sum() / imgs[0].sum()))
    cx = int(round((cols_ * imgs[0]).sum() / imgs[0].sum()))
    h = 100
    y0 = min(max(cy - h, 0), imgs[0].shape[0] - 2 * h)
    x0 = min(max(cx - h, 0), imgs[0].shape[1] - 2 * h)
    imgs = [im[y0:y0 + 2 * h, x0:x0 + 2 * h] for im in imgs]
    return {"imgs": imgs, "blocked": blocked, "vmax": max(im.max() for im in imgs)}


def write_mp4(frames: list, durations_ms: list, path: pathlib.Path, fps: int = 20) -> None:
    """Full-colour video (no 256-colour palette, so no banding); each frame is held for its duration."""
    import cv2
    w, h = frames[0].size
    w, h = w - w % 2, h - h % 2
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if vw.isOpened():
            break
    for f, d in zip(frames, durations_ms):
        bgr = cv2.cvtColor(np.asarray(f)[:h, :w], cv2.COLOR_RGB2BGR)
        for _ in range(max(1, round(d / 1000 * fps))):
            vw.write(bgr)
    vw.release()
    print(path, "codec", codec)


def main() -> None:
    real = real_images()
    gt = real["imgs"][REF - 1]
    frames = [frame(k, gt, real) for k in range(N_STEPS)]
    durations = [1600 if k == REF - 1 else 450 for k in range(N_STEPS)]
    durations[-1] = 1200
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=256) for f in frames]
    pal[0].save(OUT, save_all=True, append_images=pal[1:], duration=durations, loop=0, disposal=2)
    frames[REF - 1].save(OUT.with_name("neighbour_fit_match_frame.png"))
    write_mp4(frames, durations, OUT.with_suffix(".mp4"))
    print(OUT, [f"{t:.0f}:{b:.0f}%" for t, b in zip(TILTS, real["blocked"])])


if __name__ == "__main__":
    main()
