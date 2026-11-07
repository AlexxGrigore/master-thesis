"""3D schematic of the sun / mirror / tower geometry for one heliostat.

Generalized from `ba72_sun_mirror_geometry_3d.py` to take `--heliostat-id`
and, by default, run for 3 representative sun positions (sunrise, noon,
sunset -- see `sun_positions.select_sunrise_noon_sunset`) instead of one
fixed sample, so the same figure set can be reproduced for a different
heliostat under identical sun conditions.

Two panels, both in the field's East-North-Up (ENU) world frame:

  (A) Field-scale view: heliostat position, tower target, true distances,
      an arrow toward the sun, an arrow toward the target, and a ground-level
      compass rose (N/E/S/W).
  (B) Mirror close-up: the same heliostat, zoomed in, with the mirror drawn
      at its true physical size (measured from the scenario's own surface
      points, not hardcoded) and tilted to its actual reflecting orientation
      (surface normal bisects the sun direction and the target direction --
      the law of reflection), plus short incident/reflected ray arrows and a
      local compass for orientation reference.

All directions and positions are read from the real scenario/dataset, not
invented -- only the mirror's rectangle size in panel A would be invisible at
true scale (a few metres against a ~250 m field), so panel B exists
specifically to zoom in on it.

Usage
-----
    python sun_mirror_geometry_3d.py --heliostat-id BA72
    python sun_mirror_geometry_3d.py --heliostat-id BA72 --sun-sample 0027
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from validate_blocking_flux import configure, load_context, load_train_sun_positions  # noqa: E402
from sun_positions import select_sunrise_noon_sunset  # noqa: E402
from facet_colors import FACET_BASE_COLOURS, FACET_LABELS  # noqa: E402

_ROOT = _here.parents[2]


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def compass_rose(ax, center: np.ndarray, radius: float, z: float | None = None):
    """Small N/E/S/W markers on the ground plane -- short text, kept in-scene since it never
    collides with anything (fixed radius, far from the other geometry)."""
    z = center[2] if z is None else z
    directions = {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}
    for compass_label, (de, dn) in directions.items():
        end = center + radius * np.array([de, dn, 0.0])
        ax.plot([center[0], end[0]], [center[1], end[1]], [z, z], color="dimgrey", lw=1.2, zorder=2)
        label_point = center + 1.18 * radius * np.array([de, dn, 0.0])
        label_point[2] = z
        ax.text(*label_point, compass_label, color="dimgrey", fontsize=11, fontweight="bold",
                ha="center", va="center", zorder=100,
                bbox=dict(facecolor="white", edgecolor="dimgrey", alpha=0.85, boxstyle="circle,pad=0.25", linewidth=0.8))
    theta = np.linspace(0, 2 * np.pi, 64)
    ax.plot(center[0] + radius * np.cos(theta), center[1] + radius * np.sin(theta),
            np.full_like(theta, z), color="grey", lw=0.6, alpha=0.5, zorder=2)


def draw_sun(ax, center: np.ndarray, zorder: int = 60):
    ax.scatter(*center, s=220, color="gold", edgecolor="darkorange", linewidth=1.5,
               depthshade=False, zorder=zorder + 1)


def facet_quadrants(center: np.ndarray, normal: np.ndarray, width: float, height: float):
    """Build the 4 facet quadrants (top-left, top-right, bottom-left, bottom-right) of a flat
    mirror at `center` facing `normal`, in the order matching FACET_LABELS/FACET_BASE_COLOURS."""
    world_up = np.array([0.0, 0.0, 1.0])
    right = unit(np.cross(world_up, normal))
    up = unit(np.cross(normal, right))
    hw, hh = width / 2, height / 2

    def rect(x0, x1, y0, y1):
        return [
            center + x0 * right + y0 * up,
            center + x1 * right + y0 * up,
            center + x1 * right + y1 * up,
            center + x0 * right + y1 * up,
        ]

    quadrants = [
        rect(-hw, 0, 0, hh),    # top-left
        rect(0, hw, 0, hh),     # top-right
        rect(-hw, 0, -hh, 0),   # bottom-left
        rect(0, hw, -hh, 0),    # bottom-right
    ]
    return quadrants, right, up


def mirror_extent_m(hg, hel_idx: int) -> tuple[float, float]:
    """True mirror width/height, measured from this heliostat's own surface points
    (not a hardcoded constant) so the figure is correct for any heliostat."""
    local_xy = hg.surface_points[hel_idx, :, :2].detach().cpu().numpy()
    width = float(local_xy[:, 0].max() - local_xy[:, 0].min())
    height = float(local_xy[:, 1].max() - local_xy[:, 1].min())
    return width, height


def render(heliostat_id: str, sun_record: dict, hel_pos, target_pos, hel_dist_m,
           mirror_width_m: float, mirror_height_m: float, label: str, out_dir: pathlib.Path) -> pathlib.Path:
    incident_dir = np.array(sun_record["incident_ray_direction"])  # sun -> mirror, unit vector, (E, N, U)
    to_sun = unit(-incident_dir)          # mirror -> sun
    to_target = unit(target_pos - hel_pos)  # mirror -> tower
    mirror_normal = unit(to_sun + to_target)  # law of reflection: normal bisects the two ray directions

    az, el = sun_record["sun_azimuth_deg"], sun_record["sun_elevation_deg"]

    # ---------------- Mirror close-up, with sun + target context ----------------
    fig = plt.figure(figsize=(11.5, 10))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.computed_zorder = False  # draw in the order we add things, not by depth heuristics

    quadrants, right, up = facet_quadrants(hel_pos, mirror_normal, mirror_width_m, mirror_height_m)
    poly = Poly3DCollection(quadrants, facecolors=FACET_BASE_COLOURS, edgecolor="k", alpha=0.85, linewidth=0.8)
    poly.set_zorder(1)
    ax.add_collection3d(poly)
    ax.scatter(*hel_pos, color="black", s=20, depthshade=False, zorder=20)

    sun_ray_len = 8.0
    ray_len = 5.0
    incoming_start = hel_pos + sun_ray_len * to_sun
    ax.quiver(*incoming_start, *(hel_pos - incoming_start), color="orange", linewidth=2.5,
              arrow_length_ratio=0.06, zorder=30)
    draw_sun(ax, incoming_start)

    ground_z = hel_pos[2] - 4.5  # same ground reference the compass rose sits on

    outgoing_end = hel_pos + ray_len * to_target
    outgoing_arrow_tip = hel_pos + 0.82 * ray_len * to_target
    ax.quiver(*hel_pos, *(outgoing_arrow_tip - hel_pos), color="turquoise", linewidth=2.5,
              arrow_length_ratio=0.13, zorder=30)
    ax.scatter(*outgoing_end, color="tab:red", s=80, marker="^", depthshade=False, zorder=50)

    compass_rose(ax, hel_pos, radius=4.0, z=ground_z)
    ax.view_init(elev=22, azim=-70)

    ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]"); ax.set_zlabel("Up [m]")
    span = 9.5
    ax.set_xlim(hel_pos[0] - span, hel_pos[0] + span)
    ax.set_ylim(hel_pos[1] - span, hel_pos[1] + span)
    ax.set_zlim(hel_pos[2] - span, hel_pos[2] + span)
    ax.set_box_aspect((1, 1, 1))

    position_desc = label if label.startswith("sample_") else f"{label} (sample {sun_record['sample_id']})"
    ax.set_title(
        f"{heliostat_id} mirror close-up: true size ({mirror_width_m:.1f} x {mirror_height_m:.1f} m), "
        f"true reflecting orientation, coloured by facet\n"
        f"{position_desc} -- distance to tower {hel_dist_m:.0f} m, sun az {az:.0f} deg, el {el:.0f} deg "
        "(sun and tower shown along their true directions, not to scale)"
    )

    legend = [Patch(facecolor=FACET_BASE_COLOURS[i], edgecolor="k", label=FACET_LABELS[i]) for i in range(4)] + [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="black", markersize=9, label=heliostat_id),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="tab:red", markersize=10, label="tower target"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gold", markeredgecolor="darkorange",
               markersize=12, label="Sun"),
        Line2D([0], [0], color="orange", lw=2.5, label="incident sunlight"),
        Line2D([0], [0], color="turquoise", lw=2.5, label="reflected to tower"),
    ]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3, fontsize=9, frameon=True)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{heliostat_id}_sun_mirror_geometry_3d_{label}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heliostat-id", default="BA72")
    parser.add_argument("--sun-sample", default=None,
                         help="use this exact dataset sample id instead of the sunrise/noon/sunset default")
    parser.add_argument("--out-dir", default=None,
                         help="default: new_outputs/<id>/geometry")
    args = parser.parse_args()

    configure(args.heliostat_id)
    device = torch.device("cpu")
    scenario, hg, hel_idx, target_index, aim_point, hel_dist_m = load_context(
        device, surface_points_per_facet=2, rays_per_surface_point=1,
    )
    hel_pos = hg.positions[hel_idx, :3].cpu().numpy()
    target_pos = aim_point.view(-1)[:3].cpu().numpy()
    mirror_width_m, mirror_height_m = mirror_extent_m(hg, hel_idx)

    out_dir = (
        pathlib.Path(args.out_dir) if args.out_dir
        else _ROOT / "new_outputs" / args.heliostat_id / "geometry"
    )

    if args.sun_sample is not None:
        samples = load_train_sun_positions()
        sun_record = next(s for s in samples if s["sample_id"] == args.sun_sample)
        out = render(args.heliostat_id, sun_record, hel_pos, target_pos, hel_dist_m,
                     mirror_width_m, mirror_height_m, f"sample_{args.sun_sample}", out_dir)
        print(f"wrote {out}")
        return

    picked = select_sunrise_noon_sunset()
    for label, sun_record in picked.items():
        out = render(args.heliostat_id, sun_record, hel_pos, target_pos, hel_dist_m,
                     mirror_width_m, mirror_height_m, label, out_dir)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
