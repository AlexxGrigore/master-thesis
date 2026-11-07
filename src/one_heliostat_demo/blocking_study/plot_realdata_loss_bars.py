"""Bar plots of the real-data loss comparison, matching the synthetic pair.

Same layout as `plot_centroid_vs_contour_bar.py`, but on real PAINT calibration data, where no true
axis exists: accuracy is the angle between the beam reflected at the recorded motor position and
the direction to the measured centroid. Both figures use the SAME heliostats (R2 has no AE32, whose
measured blocker set is empty) so the two panels are comparable.

Usage
-----
    python plot_realdata_loss_bars.py     # -> new_outputs/kr_realdata_loss_study/figures/
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
RES = ROOT / "new_outputs" / "kr_realdata_loss_study" / "raw_results.json"
OUT = ROOT / "new_outputs" / "kr_realdata_loss_study" / "figures"

# condition -> (title, output stem)
CASES = {
    "R1": ("Aiming error on real data: real mirror shape, no blocking",
           "realdata_losses_noblocking"),
    "R2": ("Aiming error on real data: real mirror shape and blocking",
           "realdata_losses_blocking"),
}
METRIC = "direction_mrad_median"
PAIR = [("focal_spot", "centroid", "#3E7CA6"), ("contour", "upper contour", "#D98E4A"),
        ("pixel", "pixel", "#6BA292")]
S1 = ("alignment only", "#A6ADB8")     # motor-based, before any image loss
INK = "#2E3440"

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 18, "axes.labelsize": 14,
    "xtick.labelsize": 17, "ytick.labelsize": 13, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#C8CDD4", "text.color": INK, "axes.labelcolor": "#4A5260",
    "xtick.color": INK, "ytick.color": "#7A8190",
})


def load() -> dict:
    """condition -> loss -> heliostat -> (stage2, stage1) error."""
    by: dict = {}
    for r in json.loads(RES.read_text()):
        if not r.get("after_stage2"):
            continue
        by.setdefault(r["condition"], {}).setdefault(r["loss"], {})[r["heliostat"]] = (
            r["after_stage2"][METRIC], r["after_stage1"][METRIC])
    return by


def common(by: dict) -> list[str]:
    """Heliostats present in every loss of every plotted condition."""
    sets = [set(by[c][l]) for c in CASES for l, _, _ in PAIR]
    return sorted(set.intersection(*sets))


def bars(by: dict, condition: str, hels: list[str]) -> list[tuple[str, str, float]]:
    d = by[condition]
    s1label, s1colour = S1
    out = [(s1label, s1colour,
            float(np.median([d[PAIR[0][0]][h][1] for h in hels])))]
    out += [(label, colour, float(np.median([d[l][h][0] for h in hels])))
            for l, label, colour in PAIR]
    return out


def figure(rows: list[tuple[str, str, float]], title: str, stem: str, ymax: float,
           n: int) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    for i, (label, colour, med) in enumerate(rows):
        ax.bar(i, med, width=0.52, color=colour, zorder=2, linewidth=0)
        ax.text(i, med + ymax * 0.02, f"{med:.2f}", ha="center", va="bottom",
                fontsize=18, fontweight="semibold", color=colour)

    # the motor-based solution stands apart from the three image-based ones
    ax.axvline(0.5, color="#B4BAC4", ls=(0, (2, 4)), lw=1.6, zorder=1)
    ax.text(0.0, ymax * 0.965, "motor based", ha="center", va="center", fontsize=12.5,
            color="#7A8190")
    ax.text(len(rows) / 2, ymax * 0.965, "image based", ha="center", va="center",
            fontsize=12.5, color="#7A8190")

    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([lbl for lbl, _, _ in rows])
    ax.set_xlim(-0.62, len(rows) - 0.38)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Error [mrad]", labelpad=10)
    ax.set_title(title, pad=18, fontweight="semibold")
    ax.grid(axis="y", color="#E6E9ED", lw=1.0, zorder=0)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.text(0.5, -0.015, "lower is better", ha="center", va="top", fontsize=12.5,
             style="italic", color="#7A8190")
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{stem}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p, f"({n} heliostats, medians "
                      f"{[(lbl, round(m, 3)) for lbl, _, m in rows]})")


def main() -> None:
    by = load()
    hels = common(by)
    per_case = {c: bars(by, c, hels) for c in CASES}
    ymax = max(m for rows in per_case.values() for _, _, m in rows) * 1.22
    for condition, (title, stem) in CASES.items():
        figure(per_case[condition], title, stem, ymax, len(hels))


if __name__ == "__main__":
    main()
