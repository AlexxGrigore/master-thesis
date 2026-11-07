"""Plot the full heliostat field layout, highlighting a chosen subset.

Positions come from `blockers.load_field` (PAINT properties JSONs -> local
ENU metres, same conversion the scenario files themselves use). Purely a
geometry plot, no ray tracing.

Usage
-----
    python field_map_highlight.py BE25 BA72
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from blockers import load_field  # noqa: E402

_ROOT = _here.parents[2]
_HIGHLIGHT_COLORS = ["#c44e52", "#4c72b0", "#55a868", "#8172b2", "#ccb974"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heliostat_ids", nargs="+")
    parser.add_argument("--output", type=pathlib.Path, default=None)
    args = parser.parse_args()

    heliostats_dir = _ROOT / "datasets" / "paint" / "heliostats"
    field = load_field(heliostats_dir)

    xs = [float(p[0]) for p in field.positions.values()]
    ys = [float(p[1]) for p in field.positions.values()]

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.scatter(xs, ys, s=10, color="0.75", zorder=2, label=f"field ({len(field.positions)} heliostats)")

    tower_name = "solar_tower_juelich_lower"
    if tower_name in field.targets:
        target = field.targets[tower_name]
        ax.scatter([float(target[0])], [float(target[1])], marker="^", s=200, color="black",
                   edgecolor="white", linewidths=1.2, zorder=5)
        ax.annotate("solar tower", (float(target[0]), float(target[1])),
                    textcoords="offset points", xytext=(8, 8), fontsize=9, color="black")

    for i, hid in enumerate(args.heliostat_ids):
        if hid not in field.positions:
            print(f"WARNING: {hid} not found in field, skipping")
            continue
        pos = field.positions[hid]
        color = _HIGHLIGHT_COLORS[i % len(_HIGHLIGHT_COLORS)]
        ax.scatter([float(pos[0])], [float(pos[1])], s=140, color=color, edgecolor="k",
                   linewidths=1.2, zorder=6, label=hid)
        ax.annotate(hid, (float(pos[0]), float(pos[1])), textcoords="offset points", xytext=(8, 8),
                    fontsize=11, fontweight="bold", color=color)

    ax.set_xlabel("east [m]")
    ax.set_ylabel("north [m]")
    ax.set_aspect("equal")
    ax.set_title("Heliostat field layout")
    ax.legend(fontsize=9, loc="best", framealpha=0.9)
    ax.grid(alpha=0.25)
    fig.tight_layout()

    output = args.output or (
        _ROOT / "outputs" / "new_mapping_function" / "centroid_scatter" / "field_map_highlight.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
