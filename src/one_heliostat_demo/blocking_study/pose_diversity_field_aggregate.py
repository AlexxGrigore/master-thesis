"""Aggregate pose_diversity_blocking_sweep.py results across the heliostats run
so far into one field comparison: baseline ("everyone aims at me") vs. the
corrected realistic pose model (front-row forced horizontal, others random
pointing target).

Usage
-----
    python pose_diversity_field_aggregate.py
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
BASE = _ROOT / "outputs" / "new_mapping_function" / "pose_diversity_blocking"
HIDS = ["AM56", "BA73", "BE59", "BE35", "BC60", "BA72"]


def main() -> None:
    rows = []
    for hid in HIDS:
        f = BASE / hid / "pose_diversity.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        s = d["summary"]
        n_block = len(d["front_row"])
        n_front = sum(d["front_row"].values())
        rows.append({
            "hid": hid, "n_block": n_block, "n_front": n_front,
            "base_mean": s["baseline_mean_shift_mrad"], "mixed_mean": s["mixed_mean_shift_mrad"],
            "base_max": s["baseline_max_shift_mrad"], "mixed_max": s["mixed_max_shift_mrad"],
            "base_blocked": s["baseline_mean_blocked_frac"] * 100, "mixed_blocked": s["mixed_mean_blocked_frac"] * 100,
        })

    plt.rcParams.update({"font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(14, 11.5))

    x = np.arange(len(rows))
    width = 0.35

    def _bar(ax, base_key, mixed_key, ylabel, title, annotate_front_row=False):
        ax.bar(x - width / 2, [r[base_key] for r in rows], width=width, label="baseline (everyone aims at me)",
               color="#c44e52", edgecolor="k", alpha=0.85)
        ax.bar(x + width / 2, [r[mixed_key] for r in rows], width=width, label="corrected mixed pose",
               color="#55a868", edgecolor="k", alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels([r["hid"] for r in rows])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25, axis="y")
        if annotate_front_row:
            for xi, r in zip(x, rows):
                ax.annotate(f"{r['n_front']}/{r['n_block']}\nfront-row", (xi, max(r[base_key], r[mixed_key])),
                            textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color="#555")

    _bar(axes[0, 0], "base_blocked", "mixed_blocked", "mean rays blocked [%]",
         "Mean level of blocking across 50 sun samples", annotate_front_row=True)
    _bar(axes[0, 1], "base_mean", "mixed_mean", "mean blocking-induced shift [mrad]",
         "Mean centroid shift across 50 sun samples")
    _bar(axes[1, 0], "base_max", "mixed_max", "max blocking-induced shift [mrad]",
         "Worst-case centroid shift across 50 sun samples")
    axes[1, 1].axis("off")

    fig.suptitle("Realistic neighbour poses vs. the \"everyone aims at me\" baseline,\n"
                 f"the {len(rows)} most-blocked heliostats in the field",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_dir = BASE / "_field_aggregate"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "pose_diversity_field_aggregate.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {plot_path}")
    (out_dir / "field_aggregate.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
