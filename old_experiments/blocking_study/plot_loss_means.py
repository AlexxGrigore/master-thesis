"""Clean bar plot: mean true pointing error per Stage-2 loss, 10-heliostat KR loss study, simulated data with
blocking; blocking modelled in training (M0) vs not modelled (M2). Mean over all test photos (98).

Source: new_outputs/kr_loss_study/true_axis_per_sample.json. Output: new_outputs/kr_loss_study/figures/.
"""

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3] / "new_outputs" / "kr_loss_study"
LOSSES = (("focal_spot", "centroid", "#3D7AA6"), ("contour", "upper contour", "#D98C4A"),
          ("projection", "projection", "#8667A8"))
SETTINGS = (("M0", "blocking modelled", 1.0), ("M2", "blocking not modelled", 0.4))


def main(losses=LOSSES, out_name: str = "loss_mean_blocking_modelled_vs_not.png") -> None:
    rows = json.loads((ROOT / "true_axis_per_sample.json").read_text())
    fig, ax = plt.subplots(figsize=(2.9 * len(losses) + 1.0, 5.0))
    for k, (key, name, col) in enumerate(losses):
        for j, (cond, label, alpha) in enumerate(SETTINGS):
            v = np.concatenate([x["axis_hit_per_sample"] for x in rows if x["condition"] == cond and x["loss"] == key])
            x = 3 * k + j
            ax.bar(x, v.mean(), width=0.9, color=col, alpha=alpha)
            ax.text(x, v.mean() + 0.015, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=13, color=col,
                    fontweight="bold" if j == 0 else "normal")
    ax.set_xticks([3 * k + j for k in range(len(losses)) for j in (0, 1)],
                  ["blocking\nmodelled", "blocking\nnot modelled"] * len(losses), fontsize=10)
    for k, (_, name, _) in enumerate(losses):
        ax.text(3 * k + 0.5, -0.19, name, ha="center", va="top", fontsize=13)
    ax.set_title("Mean true pointing error, simulated dataset with blocking\n"
                 "(blocking modelled vs not modelled during training)", fontsize=13, pad=12)
    ax.set_ylabel("pointing error [mrad]", fontsize=12)
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.8, 3 * len(losses) - 1.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = ROOT / "figures" / out_name
    fig.savefig(out, dpi=160, facecolor="white")
    print(out)


def two_losses() -> None:
    """Centroid vs upper contour only, blocking modelled in training (M0): one mean bar each."""
    rows = json.loads((ROOT / "true_axis_per_sample.json").read_text())
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    for k, (key, name, col) in enumerate(LOSSES[:2]):
        v = np.concatenate([x["axis_hit_per_sample"] for x in rows if x["condition"] == "M0" and x["loss"] == key])
        ax.bar(k, v.mean(), width=0.6, color=col)
        ax.text(k, v.mean() + 0.015, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=15, color=col,
                fontweight="bold")
    ax.set_xticks([0, 1], [name for _, name, _ in LOSSES[:2]], fontsize=13)
    ax.set_title("Mean true pointing error, simulated dataset with blocking\n"
                 "(blocking modelled during training)", fontsize=12.5, pad=12)
    ax.set_ylabel("pointing error [mrad]", fontsize=12)
    ax.set_ylim(0, 0.9)
    ax.set_xlim(-0.6, 1.6)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = ROOT / "figures" / "centroid_vs_contour_mean_blocking_modelled.png"
    fig.savefig(out, dpi=160, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
    main(LOSSES[:2], "centroid_vs_contour_mean_modelled_vs_not.png")
    two_losses()
