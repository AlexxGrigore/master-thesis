"""Aggregate the multi-seed BA72 blocking joint-fit runs (seeds 0-4) to check
whether the single-seed "contour wins under blocking" result is robust to
which train/val/test split was drawn, or just a lucky split.

Usage
-----
    python aim_recovery_joint_fit_blocking_multiseed_aggregate.py
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_ROOT = _here.parents[2]
BASE = _ROOT / "outputs" / "new_mapping_function" / "aim_recovery_comparison"

SEED_DIRS = {
    0: BASE / "BA72_joint_fit_blocking",
    1: BASE / "BA72_joint_fit_blocking_seed1",
    2: BASE / "BA72_joint_fit_blocking_seed2",
    3: BASE / "BA72_joint_fit_blocking_seed3",
    4: BASE / "BA72_joint_fit_blocking_seed4",
}
METHODS = [("centroid", "#c44e52", "o"), ("projection", "#4c72b0", "^"), ("contour", "#55a868", "s")]
CONDS = ["no_blocking", "blocking"]


def main() -> None:
    data = {c: {m: [] for m, _, _ in METHODS} for c in CONDS}
    for seed, d in SEED_DIRS.items():
        j = json.loads((d / "joint_fit_blocking_results.json").read_text())
        for cond in CONDS:
            for m, _, _ in METHODS:
                data[cond][m].append(j["conditions"][cond]["results"][m]["test_err_mrad"])

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))

    for ax, cond in zip(axes, CONDS):
        positions = np.arange(len(METHODS))
        method_names = [m for m, _, _ in METHODS]
        box_data = [data[cond][m] for m in method_names]
        bp = ax.boxplot(box_data, positions=positions, widths=0.35, patch_artist=True, showfliers=False,
                         medianprops=dict(color="black", lw=1.4), whiskerprops=dict(color="0.3"),
                         capprops=dict(color="0.3"), zorder=3)
        for patch, (m, color, _marker) in zip(bp["boxes"], METHODS):
            patch.set_facecolor(color); patch.set_alpha(0.35); patch.set_edgecolor(color)

        rng = np.random.default_rng(0)
        for m, color, marker in METHODS:
            x = positions[method_names.index(m)]
            vals = np.array(data[cond][m])
            jitter = rng.uniform(-0.08, 0.08, size=len(vals))
            ax.scatter(x + jitter, vals, color=color, marker=marker, s=55, alpha=0.85,
                       edgecolor="k", linewidths=0.6, zorder=4, label=f"{m} (5 seeds)")
            ax.scatter([x], [vals.mean()], color=color, marker="D", s=170, edgecolor="k",
                       linewidths=1.4, zorder=6)

        ax.set_xticks(positions); ax.set_xticklabels(method_names)
        ax.set_xlim(-0.6, len(method_names) - 0.4)
        ax.set_ylabel("TEST-set error [mrad]\n(shared offset, held-out TEST)")
        title = "no blocking (shape mismatch only)" if cond == "no_blocking" else "realistic blocking (~36-41%)"
        ax.set_title(f"BA72: {title}\nacross 5 train/val/test splits (seeds 0-4)")
        ax.grid(alpha=0.25, axis="y")
        ax.legend(fontsize=8.5, loc="upper left" if cond == "blocking" else "upper right", framealpha=0.9)
        stats = "\n".join(f"{m}: mean={np.mean(data[cond][m]):.3f}  std={np.std(data[cond][m]):.3f}"
                           for m, _, _ in METHODS)
        ax.annotate(stats, xy=(0.98, 0.02), xycoords="axes fraction", fontsize=8, color="#444444",
                    ha="right", va="bottom", family="monospace")

    fig.suptitle("BA72: is the joint-fit ranking robust to which samples land in train/val/test?\n"
                  "(predicted surface: ideal template)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path = BASE / "BA72_joint_fit_blocking_multiseed" / "multiseed_aggregate.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")

    (BASE / "BA72_joint_fit_blocking_multiseed" / "multiseed_aggregate.json").write_text(
        json.dumps(data, indent=2)
    )


if __name__ == "__main__":
    main()
