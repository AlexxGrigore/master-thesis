"""Quick supplementary plot: blocked RAY FRACTION (the direct physical
quantity), baseline vs. corrected mixed-pose, for AM56 -- since the mrad
shift already reported is a downstream consequence, not the raw level of
blocking itself.

Usage
-----
    python pose_diversity_blocked_frac_plot.py AM56
"""
from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_ROOT = _here.parents[2]
BASE = _ROOT / "outputs" / "new_mapping_function" / "pose_diversity_blocking"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("heliostat_id")
    args = parser.parse_args()
    hid = args.heliostat_id

    d = json.loads((BASE / hid / "pose_diversity.json").read_text())
    recs = d["records"]
    base = np.array([r["baseline_blocked_frac"] for r in recs]) * 100
    mixed = np.array([r["mixed_blocked_frac"] for r in recs]) * 100
    order = np.argsort(-base)
    base_s, mixed_s = base[order], mixed[order]

    plt.rcParams.update({"font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))

    ax = axes[0]
    x = np.arange(len(base_s))
    ax.fill_between(x, base_s, color="#c44e52", alpha=0.35, label="baseline (everyone aims at me)")
    ax.plot(x, base_s, color="#c44e52", lw=1.2)
    ax.fill_between(x, mixed_s, color="#55a868", alpha=0.55, label="corrected mixed pose")
    ax.plot(x, mixed_s, color="#55a868", lw=1.2)
    ax.set_xlabel("sun sample (sorted by baseline blocked %, descending)")
    ax.set_ylabel("rays blocked [%]")
    ax.set_title(f"{hid}: fraction of rays actually blocked\n(46 usable sun samples)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    ax = axes[1]
    bp = ax.boxplot([base, mixed], positions=[0, 1], widths=0.4, patch_artist=True, showmeans=True,
                     medianprops=dict(color="black"), meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black"))
    for patch, c in zip(bp["boxes"], ["#c44e52", "#55a868"]):
        patch.set_facecolor(c); patch.set_alpha(0.4)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["baseline", "corrected\nmixed pose"])
    ax.set_ylabel("rays blocked [%]")
    ax.set_title("distribution across sun samples")
    ax.grid(alpha=0.25, axis="y")
    for xi, arr in zip([0, 1], [base, mixed]):
        ax.annotate(f"mean={arr.mean():.2f}%\nmedian={np.median(arr):.2f}%\nrange=[{arr.min():.2f}, {arr.max():.2f}]%",
                    (xi, arr.max()), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)

    fig.suptitle(f"{hid}: how much of the beam is actually blocked?", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path = BASE / hid / "blocked_fraction_level.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
