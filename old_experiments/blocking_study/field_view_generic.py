"""Field-view plot of a studied heliostat and its real blocking neighbours,
front-row classification colour-coded -- generalizes am56_field_view.py to any
heliostat already run through pose_diversity_blocking_sweep.py (reads the
blockers/front_row it already computed and saved, no recomputation).

Usage
-----
    python field_view_generic.py AM56
    python field_view_generic.py AM56 BA73 BE59 BE35 BC60 BA72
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
PROPS_DIR = _ROOT / "datasets" / "paint" / "heliostats"
POSE_DIR = _ROOT / "outputs" / "new_mapping_function" / "pose_diversity_blocking"
RADIUS_M = 25.0


def get_pos(hid: str):
    f = PROPS_DIR / hid / "Properties" / f"{hid}-heliostat-properties.json"
    if not f.exists():
        return None
    return json.loads(f.read_text())["heliostat_position"]


def plot_one(hid: str) -> pathlib.Path:
    data = json.loads((POSE_DIR / hid / "pose_diversity.json").read_text())
    blockers = data["blockers"]
    front_row = data["front_row"]
    poses = data.get("assigned_poses", {})

    all_ids = [p.name for p in PROPS_DIR.iterdir() if p.is_dir()]
    lat0, lon0, _ = get_pos(hid)

    nearby = []
    for h in all_ids:
        p = get_pos(h)
        if p is None:
            continue
        lat, lon, _elev = p
        north = (lat - lat0) * 111320.0
        east = (lon - lon0) * 111320.0 * np.cos(np.radians(lat0))
        d = float(np.hypot(east, north))
        if d < RADIUS_M:
            nearby.append((h, east, north, d))

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9, 9))

    for h, e, n, d in nearby:
        if h == hid or h in blockers:
            continue
        ax.scatter(e, n, color="0.85", s=90, edgecolor="0.6", linewidths=0.6, zorder=2)

    for b in blockers:
        p = get_pos(b)
        lat, lon, _ = p
        north = (lat - lat0) * 111320.0
        east = (lon - lon0) * 111320.0 * np.cos(np.radians(lat0))
        is_front = front_row[b]
        color = "#55a868" if is_front else "#c44e52"
        ax.plot([0, east], [0, north], color=color, lw=1.2, alpha=0.5, zorder=3)
        ax.scatter(east, north, color=color, s=220, edgecolor="k", linewidths=1.2, zorder=5)
        pose_label = poses.get(b, "")
        tag = "front row (horizontal)" if is_front else f"shadowed ({pose_label})"
        ax.annotate(f"{b}\n{tag}", (east, north), textcoords="offset points", xytext=(9, 6),
                    fontsize=9, fontweight="bold")

    ax.scatter(0, 0, color="#4c72b0", s=320, marker="*", edgecolor="k", linewidths=1.3, zorder=6)
    ax.annotate(hid, (0, 0), textcoords="offset points", xytext=(10, -14), fontsize=10, fontweight="bold")

    ax.scatter([], [], color="#55a868", s=150, edgecolor="k", label="blocker: FRONT ROW -> forced horizontal")
    ax.scatter([], [], color="#c44e52", s=150, edgecolor="k", label="blocker: shadowed -> random pointing target")
    ax.scatter([], [], color="0.85", s=90, edgecolor="0.6", label="other nearby heliostats (context)")

    ax.set_xlabel(f"east [m] (relative to {hid})")
    ax.set_ylabel(f"north [m] (relative to {hid})")
    ax.set_title(f"{hid} and its {len(blockers)} real identified blockers\n(field positions from PAINT heliostat properties)",
                 fontsize=12.5, fontweight="bold")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()

    out_path = POSE_DIR / hid / "field_view.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heliostat_ids", nargs="+")
    args = parser.parse_args()
    for hid in args.heliostat_ids:
        plot_one(hid)


if __name__ == "__main__":
    main()
