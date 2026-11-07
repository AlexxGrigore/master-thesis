"""Field-view plot of AM56 and its real blocking neighbours, for sanity-checking
the front-row / not-front-row classification used in pose_diversity_blocking_sweep.py
against the actual field layout (real positions from PAINT heliostat properties).

Usage
-----
    python am56_field_view.py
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
PROPS_DIR = _ROOT / "datasets" / "paint" / "heliostats"

CENTER = "AM56"
BLOCKERS = ["AK53", "AK54", "AK55", "AL54", "AL55", "AL56", "AM55"]
FRONT_ROW = {"AK53": False, "AK54": False, "AK55": True, "AL54": True, "AL55": True, "AL56": True, "AM55": True}
RADIUS_M = 25.0


def get_pos(hid: str):
    f = PROPS_DIR / hid / "Properties" / f"{hid}-heliostat-properties.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return d["heliostat_position"]


def main() -> None:
    all_ids = [p.name for p in PROPS_DIR.iterdir() if p.is_dir()]
    lat0, lon0, _ = get_pos(CENTER)

    nearby = []
    for hid in all_ids:
        p = get_pos(hid)
        if p is None:
            continue
        lat, lon, _elev = p
        north = (lat - lat0) * 111320.0
        east = (lon - lon0) * 111320.0 * np.cos(np.radians(lat0))
        d = float(np.hypot(east, north))
        if d < RADIUS_M:
            nearby.append((hid, east, north, d))

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9, 9))

    for hid, e, n, d in nearby:
        if hid == CENTER:
            continue
        if hid in BLOCKERS:
            continue
        ax.scatter(e, n, color="0.85", s=90, edgecolor="0.6", linewidths=0.6, zorder=2)

    for b in BLOCKERS:
        p = get_pos(b)
        lat, lon, _ = p
        north = (lat - lat0) * 111320.0
        east = (lon - lon0) * 111320.0 * np.cos(np.radians(lat0))
        color = "#55a868" if FRONT_ROW[b] else "#c44e52"
        ax.plot([0, east], [0, north], color=color, lw=1.2, alpha=0.5, zorder=3)
        ax.scatter(east, north, color=color, s=220, edgecolor="k", linewidths=1.2, zorder=5)
        ax.annotate(f"{b}\n{'front row' if FRONT_ROW[b] else 'shadowed'}", (east, north),
                    textcoords="offset points", xytext=(9, 6), fontsize=9, fontweight="bold")

    ax.scatter(0, 0, color="#4c72b0", s=320, marker="*", edgecolor="k", linewidths=1.3, zorder=6, label="AM56 (studied)")
    ax.annotate("AM56", (0, 0), textcoords="offset points", xytext=(10, -14), fontsize=10, fontweight="bold")

    ax.scatter([], [], color="#55a868", s=150, edgecolor="k", label="blocker: FRONT ROW (unobstructed)")
    ax.scatter([], [], color="#c44e52", s=150, edgecolor="k", label="blocker: shadowed by a closer blocker")
    ax.scatter([], [], color="0.85", s=90, edgecolor="0.6", label="other nearby heliostats (context)")

    ax.set_xlabel("east [m] (relative to AM56)")
    ax.set_ylabel("north [m] (relative to AM56)")
    ax.set_title("AM56 and its 7 real identified blockers\n(field positions from PAINT heliostat properties)",
                 fontsize=12.5, fontweight="bold")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()

    out_dir = _ROOT / "outputs" / "new_mapping_function" / "pose_diversity_blocking" / "AM56"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "am56_field_view.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
