"""Clean bar plot: centroid vs upper-contour Stage-2 loss, 10-heliostat KR loss study, condition M0
(real deflectometry surface, blocking in the data AND modelled in training).

Value per heliostat = median pointing error at the target over its test photos (hit miss / slant range);
bars = median and max (worst heliostat) over the 10 heliostats.
Source: new_outputs/kr_loss_study/true_axis_per_sample.json. Output: new_outputs/kr_loss_study/figures/.
"""

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3] / "new_outputs" / "kr_loss_study"
LOSSES = (("focal_spot", "centroid", "#3D7AA6"), ("contour", "upper contour", "#D98C4A"))
PROJECTION = ("projection", "projection", "#8667A8")


TITLES = {"M0": "True pointing error, simulated dataset with blocking\n(blocking also modelled during training)",
          "M2": "True pointing error, simulated dataset with blocking\n(blocking NOT modelled during training)"}


def main() -> None:
    for condition in TITLES:
        plot(condition)
    plot("M0", LOSSES + (PROJECTION,), "_with_projection")


def plot(condition: str, losses=LOSSES, suffix: str = "") -> None:
    rows = json.loads((ROOT / "true_axis_per_sample.json").read_text())
    fig, ax = plt.subplots(figsize=(3.2 * len(losses), 5.0))
    for k, (key, name, col) in enumerate(losses):
        v = np.array([x["axis_hit_mrad"] for x in rows if x["condition"] == condition and x["loss"] == key])
        for j, (val, alpha) in enumerate(((np.median(v), 1.0), (v.max(), 0.35))):
            x = 3 * k + j
            ax.bar(x, val, width=0.9, color=col, alpha=alpha)
            ax.text(x, val + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=13,
                    color=col, fontweight="bold" if j == 0 else "normal")
    ax.set_xticks([3 * k + j for k in range(len(losses)) for j in (0, 1)], ["median", "max"] * len(losses),
                  fontsize=11)
    for k, (_, name, _) in enumerate(losses):
        ax.text(3 * k + 0.5, -0.2, name, ha="center", va="top", fontsize=13, transform=ax.get_xaxis_transform()
                if False else ax.transData)
    ax.set_title(TITLES[condition], fontsize=13, pad=12)
    ax.set_ylabel("pointing error [mrad]", fontsize=12)
    ax.set_ylim(0, 2.0)
    ax.set_xlim(-0.8, 3 * len(losses) - 1.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = ROOT / "figures" / f"centroid_vs_contour_{condition}_hit{suffix}.png"
    fig.savefig(out, dpi=160, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
