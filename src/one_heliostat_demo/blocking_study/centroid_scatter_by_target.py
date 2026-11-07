"""Split an existing centroid-scatter result by the ORIGINAL real-calibration
target of each sun-position sample.

`standalone_centroid_scatter_and_flux.py` (and its siblings) always aim at one
fixed synthetic target (solar_tower_juelich_lower) for every one of the 99 sun
positions, so blocking-severity/mirror-shape effects are isolated from target
choice. But those 99 sun positions were themselves drawn from REAL PAINT
calibration samples, each of which was actually captured against one of
several real targets (multi_focus_tower, solar_tower_juelich_lower/upper,
receiver) -- recorded per-sample as `dataset_target_area_index` in
`load_train_sun_positions()`. This script re-groups an already-computed
centroid-scatter result by that original target, purely as a data split (no
new ray tracing): does the mirror-shape-driven centroid scatter look
different depending on which real target that sun position happened to be
captured against?

Usage
-----
    python centroid_scatter_by_target.py AA24
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from validate_blocking_flux import load_train_sun_positions  # noqa: E402

_ROOT = _here.parents[2]

TARGET_NAMES = {0: "multi_focus_tower", 1: "solar_tower_juelich_lower", 2: "solar_tower_juelich_upper", 3: "receiver"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heliostat_id")
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()
    hid = args.heliostat_id

    scatter_dir = _ROOT / "outputs" / "new_mapping_function" / "centroid_scatter" / hid
    scatter_json = scatter_dir / "centroid_scatter.json"
    data = json.loads(scatter_json.read_text())
    records = data["records"]
    hel_dist_m = data["hel_dist_m"]

    dataset_target = {s["sample_id"]: s["dataset_target_area_index"] for s in load_train_sun_positions()}
    for r in records:
        r["dataset_target_area_index"] = dataset_target.get(r["sample_id"])

    groups = {}
    for r in records:
        groups.setdefault(r["dataset_target_area_index"], []).append(r)
    group_ids = sorted(g for g in groups if g is not None)

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(group_ids), figsize=(6.2 * len(group_ids), 6.6), sharex=True, sharey=True)
    if len(group_ids) == 1:
        axes = [axes]

    all_east = np.array([r["east_offset_mrad"] for r in records])
    all_up = np.array([r["up_offset_mrad"] for r in records])
    lim = float(np.max(np.abs(np.concatenate([all_east, all_up]))) * 1.3)

    for ax, gid in zip(axes, group_ids):
        recs = groups[gid]
        east = np.array([r["east_offset_mrad"] for r in recs])
        up = np.array([r["up_offset_mrad"] for r in recs])
        az = np.array([r["sun_azimuth_deg"] for r in recs])
        dist = np.array([r["aim_error_mrad"] for r in recs])

        sc = ax.scatter(east, up, c=az, cmap="viridis", s=40, edgecolor="k", linewidths=0.5, zorder=3,
                         vmin=all_east.min(), vmax=all_east.max())
        ax.axhline(0, color="0.6", lw=0.8, zorder=1)
        ax.axvline(0, color="0.6", lw=0.8, zorder=1)
        ax.scatter([0], [0], marker="+", s=180, color="black", linewidths=2.0, zorder=5, label="true aim point (0, 0)")
        ax.scatter([east.mean()], [up.mean()], marker="D", s=100, color="red", edgecolor="k", linewidths=1.0,
                   zorder=4, label=f"mean ({east.mean():+.3f}, {up.mean():+.3f})")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("east offset [mrad]")
        target_name = TARGET_NAMES.get(gid, f"target index {gid}")
        ax.set_title(f"originally captured vs. {target_name}\n({len(recs)} samples, mean dist {dist.mean():.4f} mrad)",
                     fontsize=10.5)
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("up offset [mrad]")
    fig.colorbar(sc, ax=axes, label="sun azimuth [deg]", fraction=0.025, pad=0.02)
    fig.suptitle(f"{hid}: centroid scatter around true aim, split by the sample's ORIGINAL real target "
                 f"(all rendered here against a single fixed synthetic target)", fontsize=12.5, fontweight="bold")

    out_dir = args.output_dir or scatter_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "centroid_scatter_by_target.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
