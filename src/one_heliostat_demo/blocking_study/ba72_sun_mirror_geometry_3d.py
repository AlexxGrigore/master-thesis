"""3D schematic of the sun / mirror / tower geometry for one heliostat.

Two panels, both in the field's East-North-Up (ENU) world frame:

  (A) Field-scale view: heliostat position, tower target, true distances,
      an arrow toward the sun, an arrow toward the target, and a ground-level
      compass rose (N/E/S/W).
  (B) Mirror close-up: the same heliostat, zoomed in, with the mirror drawn
      at its true physical size and tilted to its actual reflecting
      orientation (surface normal bisects the sun direction and the target
      direction -- the law of reflection), plus short incident/reflected
      ray arrows and a local compass for orientation reference.

All directions and positions are read from the real scenario/dataset, not
invented -- only the mirror's rectangle size in panel A would be invisible at
true scale (a few metres against a ~250 m field), so panel B exists
specifically to zoom in on it.

Usage
-----
    python ba72_sun_mirror_geometry_3d.py --heliostat-id BA72 --sun-sample 0027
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

from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from validate_blocking_flux import configure, load_context, load_train_sun_positions  # noqa: E402

MIRROR_WIDTH_M = 3.22   # BA72 facet-grid extent, from the surface point clouds used earlier
MIRROR_HEIGHT_M = 2.56

FACET_LABELS = ["top-left", "top-right", "bottom-left", "bottom-right"]
FACET_COLOURS = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]  # matches mirror_inversion_check_by_facet.py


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


def draw_sun(ax, center: np.ndarray, direction: np.ndarray, size: float, zorder: int = 60):
    """A small circular marker for the Sun at `center` (direction/size kept in the signature
    for call-site compatibility, unused now that the glyph is a plain circle)."""
    ax.scatter(*center, s=220, color="gold", edgecolor="darkorange", linewidth=1.5,
               depthshade=False, zorder=zorder + 1)


def facet_quadrants(center: np.ndarray, normal: np.ndarray, width: float, height: float):
    """Build the 4 facet quadrants (top-left, top-right, bottom-left, bottom-right) of a flat
    mirror at `center` facing `normal`, in the order matching FACET_LABELS/FACET_COLOURS."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heliostat-id", default="BA72")
    parser.add_argument("--sun-sample", default="0027")
    args = parser.parse_args()

    configure(args.heliostat_id)
    device = torch.device("cpu")
    scenario, hg, hel_idx, target_index, aim_point, hel_dist_m = load_context(
        device, surface_points_per_facet=2, rays_per_surface_point=1,
    )
    hel_pos = hg.positions[hel_idx, :3].cpu().numpy()
    target_pos = aim_point.view(-1)[:3].cpu().numpy()

    samples = load_train_sun_positions()
    sun_record = next(s for s in samples if s["sample_id"] == args.sun_sample)
    incident_dir = np.array(sun_record["incident_ray_direction"])  # sun -> mirror, unit vector, (E, N, U)
    to_sun = unit(-incident_dir)          # mirror -> sun
    to_target = unit(target_pos - hel_pos)  # mirror -> tower
    mirror_normal = unit(to_sun + to_target)  # law of reflection: normal bisects the two ray directions

    az, el = sun_record["sun_azimuth_deg"], sun_record["sun_elevation_deg"]

    fig = plt.figure(figsize=(15, 8.5))

    # ---------------- Panel A: field-scale view ----------------
    axA = fig.add_subplot(1, 2, 1, projection="3d")
    axA.computed_zorder = False
    axA.scatter(*hel_pos, color="black", s=60, depthshade=False, zorder=50)
    axA.scatter(*target_pos, color="tab:red", s=80, marker="^", depthshade=False, zorder=50)

    sun_arrow_len = 0.6 * hel_dist_m
    sun_tip = hel_pos + sun_arrow_len * to_sun
    axA.quiver(*hel_pos, *(sun_tip - hel_pos), color="orange", linewidth=2.5, arrow_length_ratio=0.05, zorder=40)
    axA.quiver(*hel_pos, *(target_pos - hel_pos), color="tab:red", linewidth=2, arrow_length_ratio=0.06, zorder=40)
    draw_sun(axA, sun_tip, to_sun, size=0.045 * hel_dist_m)

    ground_z = min(hel_pos[2], target_pos[2]) - 2
    compass_rose(axA, hel_pos, radius=0.22 * hel_dist_m, z=ground_z)
    axA.plot([hel_pos[0], hel_pos[0]], [hel_pos[1], hel_pos[1]], [ground_z, hel_pos[2]],
              color="grey", lw=0.6, linestyle=":")

    axA.set_xlabel("East [m]"); axA.set_ylabel("North [m]"); axA.set_zlabel("Up [m]")
    axA.set_title(f"Field-scale view: {args.heliostat_id}, sun sample {args.sun_sample}\n"
                   f"distance to tower = {hel_dist_m:.0f} m")
    axA.set_box_aspect((1, 1, 0.4))

    legend_A = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="black", markersize=9, label=args.heliostat_id),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="tab:red", markersize=10, label="tower target"),
        Line2D([0], [0], color="orange", lw=2.5, label=f"to Sun (az {az:.0f} deg, el {el:.0f} deg)"),
        Line2D([0], [0], color="tab:red", lw=2, label="reflected ray to tower"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gold", markeredgecolor="darkorange",
               markersize=12, label="Sun"),
    ]
    axA.legend(handles=legend_A, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, fontsize=9, frameon=True)

    # ---------------- Panel B: mirror close-up ----------------
    axB = fig.add_subplot(1, 2, 2, projection="3d")
    axB.computed_zorder = False  # draw in the order we add things, not by depth heuristics
    quadrants, right, up = facet_quadrants(hel_pos, mirror_normal, MIRROR_WIDTH_M, MIRROR_HEIGHT_M)
    poly = Poly3DCollection(quadrants, facecolors=FACET_COLOURS, edgecolor="k", alpha=0.85, linewidth=0.8)
    poly.set_zorder(1)
    axB.add_collection3d(poly)
    axB.scatter(*hel_pos, color="black", s=20, depthshade=False, zorder=20)

    sun_ray_len = 8.0
    ray_len = 5.0
    incoming_start = hel_pos + sun_ray_len * to_sun
    axB.quiver(*incoming_start, *(hel_pos - incoming_start), color="orange", linewidth=2.5,
               arrow_length_ratio=0.06, zorder=30)

    outgoing_end = hel_pos + ray_len * to_target
    axB.quiver(*hel_pos, *(outgoing_end - hel_pos), color="tab:red", linewidth=2.5,
               arrow_length_ratio=0.1, zorder=30)

    normal_end = hel_pos + 3.6 * mirror_normal
    axB.quiver(*hel_pos, *(normal_end - hel_pos), color="green", linewidth=2, arrow_length_ratio=0.13, zorder=30)

    compass_rose(axB, hel_pos, radius=4.0, z=hel_pos[2] - 4.5)
    axB.view_init(elev=22, azim=-70)

    axB.set_xlabel("East [m]"); axB.set_ylabel("North [m]"); axB.set_zlabel("Up [m]")
    span = 8.6
    axB.set_xlim(hel_pos[0] - span, hel_pos[0] + span)
    axB.set_ylim(hel_pos[1] - span, hel_pos[1] + span)
    axB.set_zlim(hel_pos[2] - span, hel_pos[2] + span)
    axB.set_title(f"Mirror close-up: true size ({MIRROR_WIDTH_M:.1f} x {MIRROR_HEIGHT_M:.1f} m),\n"
                   "true reflecting orientation, coloured by facet")
    axB.set_box_aspect((1, 1, 1))

    legend_B = [Patch(facecolor=FACET_COLOURS[i], edgecolor="k", label=FACET_LABELS[i]) for i in range(4)] + [
        Line2D([0], [0], color="orange", lw=2.5, label="incident sunlight"),
        Line2D([0], [0], color="tab:red", lw=2.5, label="reflected to tower"),
        Line2D([0], [0], color="green", lw=2, label="mirror normal"),
    ]
    axB.legend(handles=legend_B, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=9, frameon=True)

    fig.suptitle(f"{args.heliostat_id}: sun, mirror orientation and tower target (ENU world frame)", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = pathlib.Path(__file__).resolve().parents[3] / "outputs" / "new_mapping_function" / "ba72_occlusion" / "plots" / f"{args.heliostat_id}_sun_mirror_geometry_3d.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
