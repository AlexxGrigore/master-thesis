"""Three explanatory figures (idea only, no results) for the blocked-sample presentation, BA72.

  fig1_blocking_changes_whole_spot.png   where blocking removes light (sunrise / noon / sunset):
                                          inside the spot, at a different place each time, while
                                          the spot's outline barely moves
  fig2_detect_by_simulation.png          measured vs simulated-without-blocking spot, clean vs
                                          blocked sample: match vs missing piece
  fig3_fit_neighbour_positions.png       the neighbours that can block BA72, and the search over
                                          their tilt for one blocked sample

Inputs: the flux-ladder caches (blocking_detection_flux_ladder.py) and the draw-0 blockmix
datasets (blockmix_ba72.py). Output: new_outputs/BA72/blockmix/presentation/.

Usage
-----
    python blockmix_presentation_figures.py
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
from PIL import Image  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

ROOT = _here.parents[2]
LADDER = ROOT / "new_outputs" / "BA72" / "blocking_detection"
OUT = ROOT / "new_outputs" / "BA72" / "blockmix" / "presentation"
DRAW = 0
CLEAN_SAMPLE, BLOCKED_SAMPLE = 3, 29
BLUE, ORANGE, GREEN, GREY, DARK = "#0072B2", "#D55E00", "#009E73", "#9AA0A6", "#1F2933"
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "figure.facecolor": "white"})


def _norm(img: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    s = gaussian_filter(np.clip(img, 0, None), sigma)
    return s / s.sum()


def _crop(img: np.ndarray, centre: tuple[int, int], half: int = 80) -> np.ndarray:
    r, c = centre
    return img[max(r - half, 0): r + half, max(c - half, 0): c + half]


def _spot_centre(img: np.ndarray) -> tuple[int, int]:
    rows, cols = np.indices(img.shape)
    w = np.clip(img, 0, None)
    return int((rows * w).sum() / w.sum()), int((cols * w).sum() / w.sum())


def fig1() -> None:
    """Missing light for the same blocked share at three sun positions."""
    summary = json.loads((LADDER / "flux_ladder_summary.json").read_text())
    fig, axes = plt.subplots(3, 3, figsize=(13, 12))
    for j, pose in enumerate(("sunrise", "noon", "sunset")):
        d = np.load(LADDER / f"ba72_{pose}_flux_cache.npz")
        labels = list(d["labels"])
        clean, blocked = d[f"gt_{labels.index('0 % (unblocked)')}"], d[f"gt_{labels.index('30 %')}"]
        centre = _spot_centre(clean)
        c, b = _crop(clean, centre), _crop(blocked, centre)
        cs, bs = gaussian_filter(c, 2.5), gaussian_filter(b, 2.5)
        missing = np.clip(cs - bs, 0, None)  # same ray seed: the difference is exactly the blocked light
        share = np.where(cs > 0.15 * cs.max(), missing / np.maximum(cs, 1e-12) * 100, np.nan)
        info = summary[pose]

        ax = axes[0, j]
        ax.imshow(c, cmap="inferno", origin="lower")
        for img, color, style in ((cs, "white", "-"), (bs, "#56B4E9", "--")):
            ax.contour(img, levels=[0.5 * img.max()], colors=color, linestyles=style, linewidths=2)
        ax.set_title(f"{pose}: sun az {info['sun_azimuth_deg']:.0f}\u00b0, el {info['sun_elevation_deg']:.0f}\u00b0")

        ax = axes[1, j]
        ax.imshow(c, cmap="gray", origin="lower", alpha=0.35)
        ax.imshow(np.ma.masked_less(missing, 0.12 * missing.max()), cmap="Reds", origin="lower", alpha=0.9)

        ax = axes[2, j]
        im = ax.imshow(share, cmap="magma_r", origin="lower", vmin=0, vmax=60)
        for ax in axes[:, j]:
            ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(im, cax=fig.add_axes([0.885, 0.06, 0.014, 0.24]), label="share of the light lost here [%]")
    axes[0, 0].set_ylabel("flux spot\n(outline without / with blocking)", fontsize=12)
    axes[1, 0].set_ylabel("the blocked light:\nspread over the whole spot", fontsize=12)
    axes[2, 0].set_ylabel("share lost at each point:\ndifferent for every sun position", fontsize=12)
    handles = [plt.Line2D([], [], color="white", lw=2, label="outline, no blocking"),
               plt.Line2D([], [], color="#56B4E9", lw=2, ls="--", label="outline, 30 % blocked")]
    leg = axes[0, 2].legend(handles=handles, loc="lower right", fontsize=10, facecolor="#333333", framealpha=0.8)
    for t in leg.get_texts():
        t.set_color("white")
    fig.suptitle("BA72, 30 % of the rays blocked at three sun positions: the lost light comes from the whole spot,\n"
                 "not from one edge, and where it hits hardest depends on the sun position", fontsize=14)
    fig.subplots_adjust(left=0.1, right=0.86, top=0.9, bottom=0.03, hspace=0.12, wspace=0.08)
    fig.savefig(OUT / "fig1_blocking_changes_whole_spot.png", dpi=160)
    plt.close(fig)


def fig2() -> None:
    """Measured vs simulated-without-blocking, for a clean and a blocked sample."""
    from artist.util import get_device

    import blockmix_ba72 as bm
    import gen_kr_dataset as gen
    root = ROOT / "datasets" / "synthetic" / f"ba72_blockmix_s{DRAW}"
    load = lambda k: np.flipud(np.asarray(  # noqa: E731
        Image.open(root / "mix50" / "dataset" / "train" / "BA72" / f"{k:04d}" / "flux_image.png"), dtype=float))
    report = {x["train_index"]: x for x in json.loads((root / "mix50" / "blocking_report.json").read_text())["samples"]}
    world = bm.TrueWorld(DRAW, get_device())
    s0, _ = world.boundaries["train"]

    def simulate(k: int) -> np.ndarray:  # blocking-free render with independent ray noise
        imgs = []
        for seed in (101, 102, 103, 104):
            gen.GENERATE_SEED = seed
            imgs.append(np.flipud(world.render(s0 + k, None)[0]))
        gen.GENERATE_SEED = 7
        return np.mean(imgs, axis=0)

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.4))
    rows = ((CLEAN_SAMPLE, "clean sample"),
            (BLOCKED_SAMPLE, f"blocked sample ({report[BLOCKED_SAMPLE]['blocked_pct']:.0f} % of rays)"))
    data = []
    for k, _ in rows:
        measured, simulated = load(k), simulate(k)
        centre = _spot_centre(simulated)
        m, sim = _crop(measured, centre), _crop(simulated, centre)
        data.append((m, sim, _norm(m, 3) - _norm(sim, 3)))
    lim = max(np.abs(d[2]).max() for d in data)  # one colour scale for both rows
    for i, ((k, name), (m, sim, diff)) in enumerate(zip(rows, data)):
        panels = ((m, "measured spot", "inferno", None), (sim, "simulated, no blocking", "inferno", None),
                  (diff, "measured - simulated", "RdBu_r", lim))
        for j, (img, title, cmap, lm) in enumerate(panels):
            ax = axes[i, j]
            if lm is None:
                ax.imshow(img, cmap=cmap, origin="lower")
            else:
                ax.imshow(img, cmap=cmap, origin="lower", vmin=-lm, vmax=lm)
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(title)
        axes[i, 0].set_ylabel(name, fontsize=13)
    axes[0, 2].text(0.5, -0.08, "only noise: shapes match, keep", transform=axes[0, 2].transAxes, ha="center",
                    va="top", fontsize=13, color=GREEN, fontweight="bold")
    axes[1, 2].text(0.5, -0.08, "a piece is missing: blocked", transform=axes[1, 2].transAxes, ha="center",
                    va="top", fontsize=13, color=ORANGE, fontweight="bold")
    fig.suptitle("Simulate the spot without blocking (same sun, placed at the measured spot centre, sun size\n"
                 "matched to the measured spot) and compare shapes. Blue = light missing in the measured spot",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    fig.savefig(OUT / "fig2_detect_by_simulation.png", dpi=160)
    plt.close(fig)


def fig3() -> None:
    """Neighbour map and the tilt search for one blocked sample."""
    from artist.util import get_device

    import blockmix_ba72 as bm
    world = bm.TrueWorld(DRAW, get_device())
    names = world.hg.names
    pos = world.hg.positions[:, :2].detach().cpu().numpy()
    s, _ = world.boundaries["train"]
    i = s + BLOCKED_SAMPLE
    report = {x["train_index"]: x for x in
              json.loads((bm.root(DRAW) / "mix50" / "blocking_report.json").read_text())["samples"]}
    true_tilt = report[BLOCKED_SAMPLE]["tilt"]
    measured, _, _ = world.render(i, true_tilt)
    m = _norm(measured)
    tilts = np.linspace(1.0, 0.0, 21)
    mismatch, spots, blocked = [], {}, []
    for t in tilts:
        f, bf, _ = world.render(i, float(t))
        mismatch.append(float(np.abs(_norm(f) - m).sum()))
        blocked.append(bf * 100)
        spots[round(float(t), 2)] = f
    mismatch = np.array(mismatch)

    fig = plt.figure(figsize=(17, 8))
    gs = fig.add_gridspec(2, 7, width_ratios=[2.6, 0.15, 1, 1, 1, 1, 1], height_ratios=[1, 1.15])
    ax = fig.add_subplot(gs[:, 0])
    hel = names.index("BA72")
    rel = pos - pos[hel]
    real = ("AZ70", "AZ71", "BA71")
    offsets = {"AZ70": (0, -17), "AZ71": (0, -17), "BA71": (-30, 0), "BA72": (32, 0)}
    for k, n in enumerate(names):
        colour, size, weight = ((DARK, 150, "bold") if n == "BA72" else (ORANGE, 130, "bold") if n in real
                                else (GREY, 70, "normal"))
        ax.scatter(*rel[k], s=size, marker="s", color=colour, zorder=3)
        dx, dy = offsets.get(n, (0, 11))
        ax.annotate(n, rel[k], xytext=(dx, dy), textcoords="offset points", ha="center", va="center",
                    fontsize=11 if n in real or n == "BA72" else 8, color=colour, fontweight=weight)
    tower = world.spots[i, :2].detach().cpu().numpy() - pos[hel]
    direction = tower / np.linalg.norm(tower)
    lo, hi = rel.min(axis=0) - 6, rel.max(axis=0) + 6
    tip = direction * 0.8 * np.abs(lo).min()
    ax.annotate("", xy=tip, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.5, alpha=0.8))
    ax.text(tip[0] + 1.5, tip[1] - 1.0, "towards\nthe tower", color=BLUE, fontsize=11, va="top")
    ax.set_xlim(lo[0] - 4, hi[0] + 8)
    ax.set_ylim(lo[1] - 4, hi[1] + 4)
    ax.set_aspect("equal")
    ax.set_xlabel("east [m]")
    ax.set_ylabel("north [m]")
    ax.set_title("BA72's neighbourhood (top view)\norange = the 3 that can block it", fontsize=12)
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[1, 2:])
    angle = (1.0 - tilts) * 90
    ax.plot(angle, mismatch, "-o", color=DARK, ms=4)
    best = int(np.argmin(mismatch))
    ax.plot(angle[best], mismatch[best], "o", ms=14, mfc="none", mec=ORANGE, mew=3)
    ax.annotate(f"best match:\n{blocked[best]:.0f} % of rays blocked", (angle[best], mismatch[best]),
                xytext=(76, 0.1), textcoords="data", color=ORANGE, fontsize=12, fontweight="bold",
                ha="center", arrowprops=dict(arrowstyle="-", color=ORANGE))
    ax.set_xlabel("tilt of the 3 blockers: 0\u00b0 = stowed (horizontal), 90\u00b0 = fully vertical")
    ax.set_ylabel("mismatch with\nthe measured spot")
    ax.grid(alpha=0.3)

    centre = _spot_centre(np.flipud(measured))
    meas_c = _norm(_crop(np.flipud(measured), centre, 70), 3)
    picks = [1.0, 0.7, round(float(tilts[best]), 2), 0.0]
    resid = [meas_c - _norm(_crop(np.flipud(spots[min(spots, key=lambda x: abs(x - t))]), centre, 70), 3)
             for t in picks]
    lim = max(np.abs(r).max() for r in resid)
    axm = fig.add_subplot(gs[0, 2])
    axm.imshow(_crop(np.flipud(measured), centre, 70), cmap="inferno", origin="lower")
    axm.set_title("measured spot", fontweight="bold")
    axm.set_xticks([]), axm.set_yticks([])
    for c, (t, r) in enumerate(zip(picks, resid)):
        axi = fig.add_subplot(gs[0, 3 + c])
        axi.imshow(r, cmap="RdBu_r", origin="lower", vmin=-lim, vmax=lim)
        axi.set_xticks([]), axi.set_yticks([])
        label = "stowed" if t == 1.0 else "vertical" if t == 0.0 else f"{(1 - t) * 90:.0f}\u00b0"
        axi.set_title(f"try {label}" + (" (best)" if c == 2 else ""), color=ORANGE if c == 2 else DARK,
                      fontweight="bold" if c == 2 else None, fontsize=12)
        if c == 0:
            axi.text(2.2, 1.28, "measured - simulated for each try (blue = light missing)", transform=axi.transAxes,
                     ha="center", fontsize=12)
    fig.suptitle("For a blocked sample: try neighbour positions, simulate the spot for each, keep the one that "
                 "matches the measured spot best", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "fig3_fit_neighbour_positions.png", dpi=160)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    fig3()
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
