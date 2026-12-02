"""Field view of each studied heliostat, showing which neighbours MEASURABLY block it.

One figure per heliostat, in the style of `field_view_generic.py`: real field positions from the
PAINT heliostat properties. `blockers.json` only marks geometric candidates, and most of them turn
out to remove no rays at all, so the colouring here comes from the attribution pass
(`realdata_blocking_prestudy.py --attribute`), which stows every candidate but one and measures
what that one actually takes away.

Usage
-----
    python plot_neighbourhood_maps.py                  # the 10 study heliostats
    python plot_neighbourhood_maps.py BC60 BA72        # a chosen subset
"""
from __future__ import annotations

import json
import pathlib
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))
from pose_diversity_blocking_sweep import _classify_front_row  # noqa: E402

_ROOT = _here.parents[2]
PROPS = _ROOT / "datasets" / "paint" / "heliostats"
NEIGHBOURHOODS = _ROOT / "scenarios" / "neighbourhoods"
PRESTUDY = _ROOT / "new_outputs" / "realdata_blocking_prestudy"
OUT = PRESTUDY / "field_views"
HELIOSTATS = ("AE32", "AF46", "AA23", "AI38", "AO29", "AY37", "BE25", "BE37", "BC60", "BA72")
C_SELF, C_BLOCK, C_CAND, C_CTX = "#1f77b4", "#d62728", "#7f7f7f", "0.82"
MIN_PCT = 0.5          # a candidate counts as a blocker if it takes this share on ANY sample


def latlon(hid: str):
    f = PROPS / hid / "Properties" / f"{hid}-heliostat-properties.json"
    return json.loads(f.read_text())["heliostat_position"] if f.exists() else None


def field_enu(hid: str, radius_m: float) -> dict:
    """East/north of every heliostat within radius_m of `hid`, from the PAINT field positions."""
    lat0, lon0, _ = latlon(hid)
    out = {}
    for d in PROPS.iterdir():
        p = latlon(d.name) if d.is_dir() else None
        if p is None:
            continue
        north = (p[0] - lat0) * 111320.0
        east = (p[1] - lon0) * 111320.0 * np.cos(np.radians(lat0))
        if np.hypot(east, north) <= radius_m:
            out[d.name] = np.array([east, north])
    return out


def tower_direction(hid: str) -> np.ndarray:
    """Unit east/north vector from the heliostat toward the calibration target."""
    with h5py.File(NEIGHBOURHOODS / hid / "scenario.h5", "r") as f:
        p = np.array(f["heliostats"][hid]["position"])[:3]
        t = np.array(f["target_areas_planar"]["solar_tower_juelich_lower"]["position_center"])[:3]
    v = (t - p)[:2]
    return v / np.linalg.norm(v)


def plot_one(hid: str) -> pathlib.Path:
    meta = json.loads((PRESTUDY / f"{hid}.json").read_text())
    _attr = json.loads((PRESTUDY / "attribution" / f"{hid}.json").read_text())
    attr, n_samples = _attr["per_blocker"], _attr["n_samples"]
    candidates = list(attr)
    real = {b: v for b, v in attr.items() if v["max_pct"] >= MIN_PCT}
    blocked = np.mean([r["receiver_blocked_frac"] for r in meta["records"]]) * 100
    dist = meta["tower_distance_m"]

    pos_c = {b: v for b, v in field_enu(hid, 400).items() if b in candidates}
    reach = max((np.linalg.norm(v) for v in pos_c.values()), default=10.0)
    field = field_enu(hid, reach + 14.0)

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9.0, 8.4))
    for name, xy in field.items():
        if name == hid or name in candidates:
            continue
        ax.scatter(*xy, s=62, facecolor=C_CTX, edgecolor="0.6", linewidths=0.6, zorder=2)

    order = sorted(real, key=lambda b: pos_c[b][0] if b in pos_c else 0.0)  # stagger by position
    for name in candidates:
        xy = pos_c.get(name)
        if xy is None:
            continue
        if name in real:
            up = order.index(name) % 2 == 0          # stagger labels of adjacent blockers
            ax.plot([0, xy[0]], [0, xy[1]], color=C_BLOCK, lw=1.4, alpha=0.5, zorder=1)
            ax.scatter(*xy, s=220, facecolor=C_BLOCK, edgecolor="white", linewidths=1.2, zorder=4)
            ax.annotate(f"{name}\n{real[name]['mean_pct']:.0f} % mean, "
                        f"{real[name]['max_pct']:.0f} % worst", xy, textcoords="offset points",
                        xytext=(0, 13 if up else -34), ha="center", fontsize=10,
                        fontweight="bold", color=C_BLOCK, zorder=6)
        else:
            ax.scatter(*xy, s=110, facecolor="none", edgecolor=C_CAND, linewidths=1.4,
                       linestyle=(0, (2, 1.6)), zorder=3)
            ax.annotate(name, xy, textcoords="offset points", xytext=(0, 10), ha="center",
                        fontsize=8, color=C_CAND, zorder=5)

    ax.scatter(0, 0, marker="*", s=620, color=C_SELF, edgecolor="white", linewidths=1.2, zorder=5)
    ax.annotate(hid, (0, 0), textcoords="offset points", xytext=(12, -16), fontsize=12,
                fontweight="bold", color=C_SELF)

    u = tower_direction(hid)
    lim = reach + 14.0
    tip = u * lim * 0.72
    ax.arrow(0, 0, tip[0], tip[1], width=0.16, head_width=1.5, head_length=1.8, color="#ff7f0e",
             alpha=0.55, zorder=0, length_includes_head=True)
    ax.annotate("to the tower", tip, textcoords="offset points", xytext=(0, -16), color="#ff7f0e",
                fontsize=11, fontweight="bold", ha="center", zorder=7)

    ax.set_xlabel(f"east [m] relative to {hid}")
    ax.set_ylabel(f"north [m] relative to {hid}")
    ax.set_aspect("equal")
    ax.grid(alpha=0.25, zorder=0)
    ax.set_title(f"{hid}, {dist:.0f} m from the tower, {blocked:.1f} % of rays blocked\n"
                 f"{len(real)} of {len(candidates)} candidate neighbours block on any of the "
                 f"{n_samples} samples",
                 fontsize=13, fontweight="bold")
    handles = [plt.Line2D([], [], marker="*", ls="", ms=19, color=C_SELF, markeredgecolor="white",
                          label="studied heliostat"),
               plt.Line2D([], [], marker="o", ls="", ms=13, color=C_BLOCK, markeredgecolor="white",
                          label="blocks rays (mean and worst sample)"),
               plt.Line2D([], [], marker="o", ls="", ms=11, color="none", markeredgecolor=C_CAND,
                          label="cone-test candidate, never blocks"),
               plt.Line2D([], [], marker="o", ls="", ms=9, color=C_CTX, markeredgecolor="0.6",
                          label="rest of the field")]
    ax.legend(handles=handles, frameon=True, framealpha=0.95, loc="best", fontsize=10)
    OUT.mkdir(parents=True, exist_ok=True)
    q = OUT / f"{hid}_field_view.png"
    fig.tight_layout()
    fig.savefig(q, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return q


def main() -> None:
    for hid in (sys.argv[1:] or list(HELIOSTATS)):
        print("wrote", plot_one(hid).name)


if __name__ == "__main__":
    main()
