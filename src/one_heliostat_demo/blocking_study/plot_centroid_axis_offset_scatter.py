"""Scatter: where the flux centroid sits relative to the true reflection axis, every sample.

True kinematics theta*, recorded motor positions (the dataset images). Each dot is one sample's
centroid, as a pointing angle at the mirror relative to the true reflection axis (origin): split
into the target's horizontal and vertical directions as seen from the mirror. All splits, all
targets; colour = sun azimuth (east to west), marker shape = target. The per-sample offsets are
cached in offsets.json (delete it to re-render).

Usage
-----
    python plot_centroid_axis_offset_scatter.py AA30 [defl_free]
        # -> new_outputs/AA30/centroid_axis_offset/centroid_axis_offset_scatter.png
"""
from __future__ import annotations

import json
import logging
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import centroid_scatter_same_aim as csa  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402
from gen_study_dataset import dataset_root  # noqa: E402

HELIOSTAT = sys.argv[1] if len(sys.argv) > 1 else "AA30"
VARIANT = sys.argv[2] if len(sys.argv) > 2 else "defl_free"
OUT = gen._ROOT / "new_outputs" / HELIOSTAT / "centroid_axis_offset"
SPLITS = ("train", "val", "test")
MARKERS = {"solar_tower_juelich_lower": "o", "solar_tower_juelich_upper": "s",
           "multi_focus_tower": "^"}
INK, MUTED, GRID = "#2E3440", "#7A8190", "#E6E9ED"


def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    gen.DATASET_ROOT = dataset_root(HELIOSTAT)
    csa.VARIANT = VARIANT
    device = get_device()
    cache = OUT / "offsets.json"
    if cache.exists():
        recs = json.loads(cache.read_text())
    else:
        recs = [{**r, "split": sp} for sp in SPLITS for r in csa.measure(HELIOSTAT, device, sp)]
        OUT.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(recs, indent=1))

    plt.rcParams.update({"font.size": 12, "axes.titlesize": 15, "figure.dpi": 150,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#C8CDD4", "text.color": INK,
                         "axes.labelcolor": "#4A5260", "xtick.color": MUTED,
                         "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(8.2, 7.6))
    lim = max(max(abs(r["dh_mrad"]), abs(r["dv_mrad"])) for r in recs) * 1.15
    for rad in (0.25, 0.5, 0.75, 1.0):
        if rad < lim:
            ax.add_patch(plt.Circle((0, 0), rad, fill=False, ec="#C8CDD4", lw=0.9,
                                    ls=(0, (3, 3)), zorder=1))
            ax.text(rad * 0.707, rad * 0.707, f"{rad:g}", fontsize=9, color=MUTED,
                    ha="left", va="bottom")
    az = np.array([r["sun_az"] for r in recs])
    norm = plt.Normalize(az.min(), az.max())
    cmap = plt.get_cmap("plasma")
    handles = []
    for t, mk in MARKERS.items():
        sel = [r for r in recs if r["target"] == t]
        if not sel:
            continue
        h = np.array([r["dh_mrad"] for r in sel])
        v = np.array([r["dv_mrad"] for r in sel])
        mr = np.array([r["gap_mrad"] for r in sel])
        cm = np.array([r["gap_cm"] for r in sel])
        ax.scatter(h, v, s=52, marker=mk, c=[r["sun_az"] for r in sel], cmap=cmap, norm=norm,
                   edgecolors="white", linewidths=0.7, zorder=3)
        handles.append(Line2D([], [], marker=mk, ls="none", color="#6E7684", mec="white", ms=8,
                              label=f"{csa.TARGET_LABELS[t]} ({len(sel)}):  median "
                                    f"{np.median(mr):.2f} mrad / {np.median(cm):.1f} cm,  "
                                    f"max {mr.max():.2f} mrad / {cm.max():.1f} cm"))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("sun azimuth [°]", color="#4A5260")
    cb.outline.set_visible(False)
    cb.ax.text(0.5, -0.02, "east\n(morning)", transform=cb.ax.transAxes, ha="center", va="top",
               fontsize=9, color=MUTED)
    cb.ax.text(0.5, 1.02, "west\n(evening)", transform=cb.ax.transAxes, ha="center",
               va="bottom", fontsize=9, color=MUTED)
    ax.plot(0, 0, "x", color="#2FA85A", ms=16, mew=3.2, zorder=5)
    handles.insert(0, Line2D([], [], marker="x", ls="none", color="#2FA85A", ms=12, mew=3,
                             label="true reflection axis (the true aim)"))
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("horizontal offset (+ = east) [mrad]")
    ax.set_ylabel("vertical offset (+ = up) [mrad]")
    ax.set_title(f"{HELIOSTAT}: flux centroid relative to the true reflection axis",
                 fontweight="semibold", pad=12)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False,
              fontsize=10.5)
    fig.text(0.5, -0.19, f"true kinematics, recorded motor positions, all {len(recs)} samples "
             "(train, val, test), real mirror, no blocking.\nColour = sun azimuth, marker = target. "
             "Offsets are pointing angles at the mirror; dashed rings every 0.25 mrad",
             ha="center", fontsize=9.5, color=MUTED, style="italic", wrap=True)
    fig.savefig(OUT / "centroid_axis_offset_scatter.png", bbox_inches="tight")
    print("wrote", OUT / "centroid_axis_offset_scatter.png")


if __name__ == "__main__":
    main()
