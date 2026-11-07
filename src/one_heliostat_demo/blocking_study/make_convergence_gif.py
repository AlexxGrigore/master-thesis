"""Animate how Stage 1 and Stage 2 walk the predicted spot onto the measured one (BA72, synthetic).

Frames come from `run_ba72_gif_training.py`, one per epoch of both stages. Two things make this
readable rather than a blur:

* **Preprocessing.** Every bitmap, measured and predicted alike, goes through the pipeline the
  losses see: peak-normalize, 2 bilinear up/down rounds, Gaussian sigma 4.5, peak-normalize. The
  raw render is Monte-Carlo speckle at 10 rays per point and reads as noise on screen.
* **Time follows motion, not epochs.** Each frame's on-screen duration is proportional to how far
  the predicted centroid moved into it, so the early epochs where the spot crosses the target get
  seconds and the converged tail is skimmed. Each stage gets a fixed share of the runtime, so
  Stage 2's fine correction is not crushed by Stage 1's much larger travel.

Usage
-----
    python make_convergence_gif.py            # -> new_outputs/kr_loss_study/figures/
"""
from __future__ import annotations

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
from fine_error_learning.pipeline import preprocess_predicted_flux  # noqa: E402

ROOT = _here.parents[2]
FRAMES = ROOT / "outputs" / "new_mapping_function" / "ba72_gif" / "plots" / "trail_frames.pt"
OUT = ROOT / "new_outputs" / "kr_loss_study" / "figures" / "ba72_convergence.gif"

TOTAL_S = 10.0             # total runtime of the animation
STAGE_SHARE = (0.45, 0.45)  # Stage 1, Stage 2; the rest is the closing hold
HOLD_S = 1.0               # freeze on the converged frame
MIN_FRAME_S = 0.035        # nothing flashes by faster than this
MAX_FRAME_S = 0.55         # and no single frame stalls the animation
FLOOR = 0.12               # share of each stage's time spread evenly, so still frames still tick
TRAIL_LEN = 25             # epochs of path drawn behind the moving centroid
SIGMA, ROUNDS = 4.5, 2     # the preprocessing the losses see
DPI = 110


def preprocess(flux: torch.Tensor) -> np.ndarray:
    return preprocess_predicted_flux(
        flux.unsqueeze(0).float(), SIGMA, ROUNDS)[0].numpy()


def durations(centroids: list[tuple[float, float]], budget: float) -> np.ndarray:
    """Split `budget` seconds over frames, proportional to the motion into each frame."""
    n = len(centroids)
    if n == 0:
        return np.zeros(0)
    pts = np.array([(c if c[0] is not None else (np.nan, np.nan)) for c in centroids], float)
    step = np.zeros(n)
    step[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    step = np.nan_to_num(step)
    step[0] = step[1] if n > 1 else 1.0          # the first frame gets the first move's weight
    w = FLOOR / n + (1 - FLOOR) * (step / step.sum() if step.sum() > 0 else np.full(n, 1 / n))
    d = w * budget
    # Clip then rescale only the unclipped frames, repeatedly: a single clip-and-rescale pushes
    # frames back under the floor and the animation ends up shorter than asked for.
    for _ in range(20):
        d = np.clip(d, MIN_FRAME_S, MAX_FRAME_S)
        free = (d > MIN_FRAME_S + 1e-9) & (d < MAX_FRAME_S - 1e-9)
        gap = budget - d.sum()
        if abs(gap) < 1e-6 or not free.any():
            break
        d[free] += gap * d[free] / d[free].sum()
    return d


def gif_palette() -> Image.Image:
    """Fixed palette: the flux colourmap plus the UI colours, so nothing shimmers frame to frame.

    An adaptive palette built from one frame throws away the few dozen pixels of the centroid
    markers, which is why the green cross came out grey.
    """
    ramp = (np.array([plt.cm.inferno(t)[:3] for t in np.linspace(0, 1, 208)]) * 255)
    greys = [(v, v + 3, v + 7) for v in range(16, 240, 12)]   # the panel text and its antialiasing
    extra = np.array([
        (17, 20, 24), (0, 0, 0), (255, 255, 255),         # background, black, white
        *greys,
        (92, 230, 138), (60, 190, 110), (40, 130, 80),    # measured-centroid green
        (127, 184, 224), (90, 140, 190), (60, 95, 130),   # simulated-centroid blue
    ])
    pal = np.vstack([ramp, extra]).astype(np.uint8)
    pal = np.vstack([pal, np.zeros((256 - len(pal), 3), np.uint8)])
    img = Image.new("P", (1, 1))
    img.putpalette(pal.flatten().tolist())
    return img


def main() -> None:
    if not FRAMES.exists():
        raise SystemExit(f"{FRAMES} missing -- run run_ba72_gif_training.py first")
    rec = torch.load(FRAMES, weights_only=False)
    hid = rec["heliostat_id"]
    s1_epochs = rec["stage1_epochs"]
    frames = rec["frames"]
    s1 = [f for f in frames if not f["label"].startswith("S2")]
    s2 = [f for f in frames if f["label"].startswith("S2")]
    print(f"{hid}: {len(s1)} Stage-1 frames, {len(s2)} Stage-2 frames")

    gt = rec["gt_flux"].float()
    gt_img = preprocess_predicted_flux(gt.unsqueeze(0), 0.0, 0)[0].numpy()  # already preprocessed
    gt_cx, gt_cy = rec["gt_centroid"]

    order = s1 + s2
    d = np.concatenate([
        durations([f["centroid"] for f in s1], TOTAL_S * STAGE_SHARE[0]),
        durations([f["centroid"] for f in s2], TOTAL_S * STAGE_SHARE[1]),
    ])
    d[-1] += HOLD_S

    fig, (ax_gt, ax_pr) = plt.subplots(1, 2, figsize=(7.2, 3.9),
                                       gridspec_kw={"wspace": 0.06})
    fig.patch.set_facecolor("#111418")
    fig.subplots_adjust(top=0.80, bottom=0.10, left=0.03, right=0.97)
    for ax in (ax_gt, ax_pr):
        ax.axis("off")
        ax.set_facecolor("#111418")
    ax_gt.set_title("measured spot", fontsize=10, color="#C8CDD4", pad=6)
    ax_pr.set_title("simulated spot", fontsize=10, color="#C8CDD4", pad=6)

    ax_gt.imshow(gt_img, cmap="inferno", origin="upper", vmin=0, vmax=1)
    im = ax_pr.imshow(preprocess(order[0]["flux"]), cmap="inferno", origin="upper",
                      vmin=0, vmax=1)
    for ax in (ax_gt, ax_pr):
        ax.plot(gt_cx, gt_cy, "x", color="#5CE68A", ms=9, mew=2, zorder=8)
    dot, = ax_pr.plot([], [], "o", color="#7FB8E0", ms=6, zorder=9)
    trail, = ax_pr.plot([], [], "-", color="#7FB8E0", lw=1.2, alpha=0.55, zorder=7)

    title = fig.suptitle("", fontsize=12, color="white", y=0.955, fontweight="semibold")
    sub = fig.text(0.5, 0.885, "", ha="center", fontsize=9.5, color="#98A0AC")
    fig.text(0.5, 0.025, "green x: measured centroid    blue: simulated centroid",
             ha="center", fontsize=8.5, color="#6E7684")

    xs: list[float] = []
    ys: list[float] = []
    images: list[Image.Image] = []
    prev_stage = None
    for f in order:
        stage_key = f["label"].startswith("S2")
        if prev_stage is not None and stage_key != prev_stage:
            xs.clear()                       # each stage draws its own path
            ys.clear()
        prev_stage = stage_key

        im.set_data(preprocess(f["flux"]))
        cx, cy = f["centroid"]
        if cx is not None:
            xs.append(cx)
            ys.append(cy)
            dot.set_data([cx], [cy])
            # a rolling window, so the path shows where the spot is heading instead of
            # accumulating 200 epochs of scribble over the flux
            trail.set_data(xs[-TRAIL_LEN:], ys[-TRAIL_LEN:])
        if f["label"].startswith("S2"):
            stage, ep = "Stage 2   image loss (centroid)", f"epoch {f['epoch'] - s1_epochs}"
        elif f["label"].startswith("S1"):
            stage, ep = "Stage 1   alignment on the recorded motors", f"epoch {f['epoch']}"
        else:
            stage, ep = "Start   nominal kinematics", "before training"
        title.set_text(f"{hid}    {stage}")
        sub.set_text(f"{ep}    aiming error {f['mrad']:.2f} mrad")
        fig.canvas.draw()
        images.append(Image.frombuffer(
            "RGBA", fig.canvas.get_width_height(),
            fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("RGB"))
    plt.close(fig)

    base = gif_palette()
    images = [im_.quantize(palette=base, dither=Image.NONE) for im_ in images]

    # GIF stores durations in centiseconds, so round there and give the closing hold whatever
    # the rounding lost; otherwise the animation lands a second short of the target.
    ms = [max(20, int(round(x * 100)) * 10) for x in d]
    target_ms = int(round((TOTAL_S * sum(STAGE_SHARE) + HOLD_S) * 1000))
    ms[-1] = max(20, ms[-1] + target_ms - sum(ms))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(OUT, save_all=True, append_images=images[1:],
                   duration=ms, loop=0, optimize=True)
    print(f"wrote {OUT}  ({len(images)} frames, {sum(ms) / 1000:.1f} s, "
          f"{OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
