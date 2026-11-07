"""How much can BE25 ever actually be blocked, across every sun position?

This answers a question needed before the Stage-1 centroid-scatter experiment
can pick an occlusion range to test: how far up the "blocking severity" axis
does the real field ever push, so the sweep does not test a level that could
never happen.

Two ceilings, both across the FULL set of 99 real TRAIN sun positions
(sunrise to sunset), for BE25's real geometric neighbours (identified once via
`identify_blockers`, the geometric cone test):

  "realistic" -- every neighbour tracks the sun to the same receiver BE25
      itself aims at (the normal operating assumption: everyone is tracking,
      nobody is idle/stowed). Neighbour orientation is then fully determined
      by the sun position, nothing is swept.
  "theoretical" -- same neighbours, same sun positions, but each neighbour's
      TILT is swept from horizontal (0 = stowed, normal = zenith, no block)
      to vertical (1 = normal horizontal, face-on to BE25's own line of
      sight to the target, max block), still a physically valid "mirror
      standing up out of its stow position" pose, just not necessarily the
      one that sends the beam to the receiver. The max over this sweep, for
      each sun position, is an upper bound on how bad the realistic case
      could ever be if a neighbour were briefly not tracking to the
      receiver.

Usage
-----
    python be25_blocking_ceiling_sweep.py
    python be25_blocking_ceiling_sweep.py --tilt-steps 21 --surface-points 25
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_sh = _src / "one_heliostat_demo" / "single_heliostat"
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import set_logger_config  # noqa: E402

from blocking_utils import (  # noqa: E402
    aimed_neighbour_surfaces,
    blocker_rotation_facing_direction,
    blocker_rotation_for_sun,
    manually_rotated_surfaces,
    one_hot_mask,
)
from brute_blocking import exact_blocking  # noqa: E402
from validate_blocking_flux import configure, identify_blockers, load_context, load_train_sun_positions  # noqa: E402

log = logging.getLogger(__name__)

HELIOSTAT_ID = "BE25"


def _trace(scenario, hg, hel_idx, sun, target_index, aim_point, surfaces, device, seed=7):
    n_hel = hg.number_of_heliostats
    mask = one_hot_mask(hel_idx, 1, n_hel, device)
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim_point.view(1, 4), incident_ray_directions=sun.view(1, 4),
            active_heliostats_mask=mask, device=device,
        )
        ray_tracer = HeliostatRayTracer(
            scenario=scenario, heliostat_group=hg, blocking_active=False,
            world_size=1, rank=0, batch_size=1, random_seed=seed,
        )
        ray_tracer.blocking_active = True
        ray_tracer.blocking_heliostat_surfaces_active = surfaces.to(device)
        with exact_blocking():
            flux, _, _, bf = ray_tracer.trace_rays(
                incident_ray_directions=sun.view(1, 4), active_heliostats_mask=mask,
                target_area_indices=torch.tensor([target_index], device=device), device=device,
            )
    bitmap_res = ray_tracer.bitmap_resolution
    bc = get_center_of_mass(bitmaps=flux, device=device)
    cent = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=bc, bitmap_resolution=bitmap_res,
        solar_tower=scenario.solar_tower, target_area_indices=torch.tensor([target_index], device=device),
        device=device,
    )[0]
    return float(1.0 - bf.item()), cent[:3].cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface-points", type=int, default=25)
    parser.add_argument("--rays", type=int, default=8)
    parser.add_argument("--tilt-steps", type=int, default=21)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    configure(HELIOSTAT_ID)
    device = torch.device("cpu")
    scenario, hg, hel_idx, target_index, aim_point, hel_dist_m = load_context(
        device, surface_points_per_facet=args.surface_points, rays_per_surface_point=args.rays,
    )
    n_hel = hg.number_of_heliostats

    samples = load_train_sun_positions()
    log.info(f"{len(samples)} sun samples, hel_dist_m={hel_dist_m:.2f}")

    # Blocker identity is fixed from the field geometry; use the highest-elevation
    # (noon) sample to identify it, then reuse for every sun position.
    noon = max(samples, key=lambda s: s["sun_elevation_deg"])
    noon_sun = torch.tensor(noon["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
    blocker_rows = identify_blockers(scenario, hg, hel_idx, noon_sun, target_index, aim_point, device)
    blocker_names = [str(hg.names[r]) for r in blocker_rows]
    log.info(f"blockers: {blocker_names}")

    # Sun-independent line of sight from BE25 to the target, used to face the
    # theoretical-sweep blockers straight into the actual beam path rather than
    # the sun's azimuth (blocker_rotation_for_sun can end up edge-on to the
    # beam it should intercept -- see blocking_utils.py's own docstring).
    beam_direction = (aim_point[:3] - hg.positions[hel_idx, :3]).detach().cpu()

    tilts = np.linspace(0.0, 1.0, args.tilt_steps)  # 0 = horizontal/stowed, 1 = vertical/max block
    records = []
    for i, s in enumerate(samples):
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)

        # ---- reference: neighbours stowed horizontal. Not necessarily ZERO
        # block: a horizontal mirror is a thin plane, so along an elevated
        # beam path it still presents a small, non-zero cross-section
        # (roughly ~ sin(beam elevation) x mirror area). Measured separately
        # (stow_blocked) so this can be reported, not assumed away. ----
        stow_rotation = blocker_rotation_for_sun(sun, 1.0)
        stow_surfaces = torch.stack(
            [manually_rotated_surfaces(hg, row, stow_rotation).to(device) for row in blocker_rows], dim=0
        )
        stow_blocked, ref_centroid = _trace(scenario, hg, hel_idx, sun, target_index, aim_point, stow_surfaces, device)

        # ---- realistic: every neighbour tracking the sun to the same receiver ----
        full_surfaces = aimed_neighbour_surfaces(hg, scenario, sun, target_index, device)
        real_surfaces = full_surfaces[blocker_rows]
        real_blocked, real_centroid = _trace(
            scenario, hg, hel_idx, sun, target_index, aim_point, real_surfaces, device
        )
        real_shift_mrad = float(np.linalg.norm(real_centroid - ref_centroid) / hel_dist_m * 1000.0)
        real_east_mrad = float((real_centroid[0] - ref_centroid[0]) / hel_dist_m * 1000.0)
        real_up_mrad = float((real_centroid[2] - ref_centroid[2]) / hel_dist_m * 1000.0)

        # ---- theoretical: neighbour tilt swept horizontal -> vertical ----
        best_blocked, best_tilt, best_shift = 0.0, 0.0, 0.0
        best_east, best_up = 0.0, 0.0
        for tilt in tilts:
            rotation = blocker_rotation_facing_direction(beam_direction, 1.0 - tilt)  # convention: 1=horizontal,0=vertical there
            surfaces = torch.stack(
                [manually_rotated_surfaces(hg, row, rotation).to(device) for row in blocker_rows], dim=0
            )
            blocked, centroid = _trace(scenario, hg, hel_idx, sun, target_index, aim_point, surfaces, device)
            shift = float(np.linalg.norm(centroid - ref_centroid) / hel_dist_m * 1000.0)
            if blocked > best_blocked:
                best_blocked, best_tilt, best_shift = blocked, float(tilt), shift
                best_east = float((centroid[0] - ref_centroid[0]) / hel_dist_m * 1000.0)
                best_up = float((centroid[2] - ref_centroid[2]) / hel_dist_m * 1000.0)

        records.append({
            "sample_id": s["sample_id"],
            "sun_azimuth_deg": s["sun_azimuth_deg"],
            "sun_elevation_deg": s["sun_elevation_deg"],
            "stowed_blocked_frac": stow_blocked,
            "realistic_blocked_frac": real_blocked,
            "realistic_shift_mrad": real_shift_mrad,
            "realistic_east_mrad": real_east_mrad,
            "realistic_up_mrad": real_up_mrad,
            "theoretical_max_blocked_frac": best_blocked,
            "theoretical_best_tilt": best_tilt,
            "theoretical_shift_mrad": best_shift,
            "theoretical_east_mrad": best_east,
            "theoretical_up_mrad": best_up,
        })
        print(
            f"[{i + 1}/{len(samples)}] {s['sample_id']}  az={s['sun_azimuth_deg']:6.1f} el={s['sun_elevation_deg']:5.1f}  "
            f"stowed={stow_blocked * 100:5.2f}%  "
            f"realistic={real_blocked * 100:5.2f}% ({real_shift_mrad:.4f} mrad)  "
            f"theoretical={best_blocked * 100:5.2f}% ({best_shift:.4f} mrad, tilt={best_tilt:.2f})"
        )

    out_dir = args.output_dir or (
        _src.parents[0] / "outputs" / "new_mapping_function" / "blocking_ceiling" / HELIOSTAT_ID
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    stow_frac = np.array([r["stowed_blocked_frac"] for r in records])
    real_frac = np.array([r["realistic_blocked_frac"] for r in records])
    real_shift = np.array([r["realistic_shift_mrad"] for r in records])
    theo_frac = np.array([r["theoretical_max_blocked_frac"] for r in records])
    theo_shift = np.array([r["theoretical_shift_mrad"] for r in records])

    (out_dir / "blocking_ceiling.json").write_text(json.dumps({
        "heliostat_id": HELIOSTAT_ID,
        "blockers": blocker_names,
        "hel_dist_m": hel_dist_m,
        "records": records,
        "summary": {
            "stowed_max_blocked_frac": float(stow_frac.max()),
            "realistic_max_blocked_frac": float(real_frac.max()),
            "realistic_max_shift_mrad": float(real_shift.max()),
            "theoretical_max_blocked_frac": float(theo_frac.max()),
            "theoretical_max_shift_mrad": float(theo_shift.max()),
        },
    }, indent=2))

    # ---------------------------------------------------------------- plot
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    az = np.array([r["sun_azimuth_deg"] for r in records])
    order = np.argsort(az)

    xlabel = "sun azimuth (east -> west)"
    c_stow, c_real, c_theo = "#55a868", "#4c72b0", "#c44e52"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    ax = axes[0]
    ax.plot(az[order], stow_frac[order] * 100, "-o", ms=3.5, color=c_stow, label="neighbours horizontal (stowed)")
    ax.plot(az[order], real_frac[order] * 100, "-o", ms=3.5, color=c_real, label="realistic (pointed to receiver)")
    ax.plot(az[order], theo_frac[order] * 100, "-o", ms=3.5, color=c_theo, label="theoretical (tilt swept)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("blocked rays [%]")
    ax.set_title("Blocked ray fraction across the day")
    ax.grid(alpha=0.25)

    real_east = np.array([r["realistic_east_mrad"] for r in records])
    real_up = np.array([r["realistic_up_mrad"] for r in records])
    theo_east = np.array([r["theoretical_east_mrad"] for r in records])
    theo_up = np.array([r["theoretical_up_mrad"] for r in records])

    ax = axes[1]
    lim = float(np.max(np.abs(np.concatenate([real_east, real_up, theo_east, theo_up]))) * 1.25)
    ax.axhline(0, color="0.6", lw=0.8, zorder=1)
    ax.axvline(0, color="0.6", lw=0.8, zorder=1)
    ax.scatter([0], [0], marker="+", s=200, color=c_stow, linewidths=2.0, zorder=5,
               label="neighbours horizontal (stowed, origin)")
    sc = ax.scatter(real_east, real_up, c=az, cmap="viridis", s=45, marker="o", edgecolor="k",
                     linewidths=0.4, zorder=4, label="realistic (pointed to receiver)")
    ax.scatter(theo_east, theo_up, c=az, cmap="viridis", s=32, marker="^", edgecolor="k",
               linewidths=0.4, alpha=0.6, zorder=3, label="theoretical (tilt swept)")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("east shift vs. unblocked [mrad]  (west <- 0 -> east)")
    ax.set_ylabel("up shift vs. unblocked [mrad]  (down <- 0 -> up)")
    ax.set_title("Resulting centroid shift -- direction")
    ax.grid(alpha=0.25)
    fig.colorbar(sc, ax=ax, label="sun azimuth [deg]", fraction=0.046, pad=0.04)
    cm_per_0p1_mrad = 0.1e-3 * hel_dist_m * 100.0
    ax.annotate(
        f"0.1 mrad ≈ {cm_per_0p1_mrad:.2f} cm at the target\n(heliostat-to-target distance {hel_dist_m:.0f} m)",
        xy=(0.02, -0.14), xycoords="axes fraction", ha="left", va="top", fontsize=8.5, color="#555555",
    )

    handles, labels = axes[0].get_legend_handles_labels()
    h1, l1 = ax.get_legend_handles_labels()
    fig.legend(handles + h1, labels + l1, loc="lower center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, -0.09), frameon=False)

    fig.suptitle(
        f"{HELIOSTAT_ID}: how bad can blocking get? (neighbours {', '.join(blocker_names)})",
        fontsize=13.5, fontweight="bold",
    )
    fig.subplots_adjust(wspace=0.35)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    plot_path = out_dir / "blocking_ceiling.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\nStowed (horizontal): max {stow_frac.max() * 100:.2f}% blocked (reference, 0 mrad shift by definition)")
    print(f"Realistic ceiling:   max {real_frac.max() * 100:.2f}% blocked, {real_shift.max():.4f} mrad shift")
    print(f"Theoretical ceiling: max {theo_frac.max() * 100:.2f}% blocked, {theo_shift.max():.4f} mrad shift")
    print(f"Wrote {plot_path}")
    print(f"Wrote {out_dir / 'blocking_ceiling.json'}")


if __name__ == "__main__":
    main()
