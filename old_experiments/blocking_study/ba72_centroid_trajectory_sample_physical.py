"""BA72 centroid trajectory for a given TRAIN sun sample, physical-units style.

Same question and sun-sample convention as `occlusion_sweep.py` (Deflectometry
OFF: shared full-field scenario, ideal-except-AY36, dynamically identified
blockers via `identify_blockers`) and `realsurf_idealkin_sweep.py`
(Deflectometry ON: BA72's own neighbourhood scenario with its REAL
deflectometry surface, all other group members as blockers) -- ideal
(forward-aim) kinematics in both cases, no trained checkpoint, no GT (this
sun sample isn't tied to a real photographed capture). But rendered with the
`ba72_gt_flux_blocking_comparison.py` plotting style instead of raw bitmap
pixels: physical units (metres), full target-plate extent + a zoomed close-up
of the trajectory + centroid-height-vs-blocked-fraction, `origin="lower"` (u
increases upward -- see project_artist_bitmap_to_world_u_sign_bug.md for why
NOT to trust `bitmap_coordinates_to_target_coordinates` for this).

Usage
-----
    python ba72_centroid_trajectory_sample_physical.py --sun-sample 0054 --surface ideal
    python ba72_centroid_trajectory_sample_physical.py --sun-sample 0054 --surface real
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

import h5py
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.scenario.scenario import Scenario  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

from blocking_utils import aimed_neighbour_surfaces, one_hot_mask  # noqa: E402
from brute_blocking import exact_blocking  # noqa: E402
from validate_blocking_flux import (  # noqa: E402
    SCENARIO_PATH as SHARED_SCENARIO_PATH,
    identify_blockers,
    load_context,
    load_train_sun_positions,
)

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]
HELIOSTAT_ID = "BA72"
TARGET_NAME = "solar_tower_juelich_lower"
NEIGHBOURHOOD_DIR = _ROOT / "scenarios" / "neighbourhoods" / HELIOSTAT_ID
OUT_DIR = _ROOT / "outputs" / "new_mapping_function" / "ba72_occlusion" / "plots"


def _target_name_lookup(scenario, target_index: int) -> str:
    names = []
    for group in scenario.solar_tower.target_areas:
        names.extend(group.names)
    return names[target_index]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sun-sample", required=True)
    parser.add_argument("--surface", choices=["real", "ideal"], required=True)
    parser.add_argument("--n-steps", type=int, default=20)
    parser.add_argument("--rays", type=int, default=10)
    parser.add_argument("--surface-points", type=int, default=100,
                         help="Surface points per facet -- matches occlusion_sweep.py's default; "
                              "identify_blockers' cone test is sensitive to this for the 'ideal' "
                              "surface path, so keep it consistent for a fair comparison.")
    args = parser.parse_args()

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    device = get_device()
    surface_label = "ON" if args.surface == "real" else "OFF"

    samples = load_train_sun_positions()
    sun_record = next(s for s in samples if s["sample_id"] == args.sun_sample)
    sun = torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float, device=device).view(1, 4)

    if args.surface == "ideal":
        # Deflectometry OFF: shared full-field scenario (ideal except AY36), dynamically
        # identified blockers -- exactly occlusion_sweep.py's data source.
        scenario, hg, hel_idx, target_index, aim_point, hel_dist_m = load_context(
            device, surface_points_per_facet=args.surface_points, rays_per_surface_point=args.rays,
        )
        n_hel = hg.number_of_heliostats
        blocker_rows = identify_blockers(scenario, hg, hel_idx, sun[0], target_index, aim_point, device)
        blocker_names = [str(hg.names[r]) for r in blocker_rows]
        log.info(f"identified blockers: {blocker_names}")
    else:
        # Deflectometry ON: BA72's own neighbourhood scenario (real surface), every other
        # group member as a potential blocker -- realsurf_idealkin_sweep.py's data source.
        with h5py.File(NEIGHBOURHOOD_DIR / "scenario.h5") as fh:
            scenario = Scenario.load_scenario_from_hdf5(
                scenario_file=fh, device=device,
                number_of_surface_points_per_facet=torch.tensor([args.surface_points, args.surface_points]),
            )
        scenario.set_number_of_rays(args.rays)
        hg = scenario.heliostat_field.heliostat_groups[0]
        hel_idx = hg.names.index(HELIOSTAT_ID)
        n_hel = hg.number_of_heliostats
        blocker_rows = [r for r in range(n_hel) if r != hel_idx]
        blocker_names = [str(hg.names[r]) for r in blocker_rows]
        target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
        tgt0 = torch.tensor([target_index], device=device)
        aim_point = scenario.solar_tower.get_centers_of_target_areas(target_area_indices=tgt0, device=device)

    planar_areas = next(t for t in scenario.solar_tower.target_areas if hasattr(t, "dimensions"))
    target_name_full = _target_name_lookup(scenario, target_index)
    planar_index = planar_areas.names.index(target_name_full)
    width_m, height_m = planar_areas.dimensions[planar_index].tolist()

    mask = one_hot_mask(hel_idx, 1, n_hel, device)
    tgt = torch.tensor([target_index], device=device)

    def _render_at_tilt(tilt: float):
        surfaces = aimed_neighbour_surfaces(
            hg, scenario, sun[0], target_index, device, fixed_tilt_rows=blocker_rows, fixed_tilt=tilt,
        )
        with torch.no_grad():
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            hg.align_surfaces_with_incident_ray_directions(
                aim_points=aim_point.view(1, 4), incident_ray_directions=sun,
                active_heliostats_mask=mask, device=device,
            )
            ray_tracer = HeliostatRayTracer(
                scenario=scenario, heliostat_group=hg, blocking_active=False,
                world_size=1, rank=0, batch_size=1, random_seed=7,
            )
            ray_tracer.blocking_active = True
            ray_tracer.blocking_heliostat_surfaces_active = surfaces
            with exact_blocking():
                flux_out, _, _, bf = ray_tracer.trace_rays(
                    incident_ray_directions=sun, active_heliostats_mask=mask,
                    target_area_indices=tgt, device=device,
                )
        return flux_out[0].detach().cpu(), float(1.0 - bf.item())

    tilts = np.linspace(1.0, 0.0, args.n_steps)
    records = []
    flux_blocked = None
    for tilt in tilts:
        flux_t, bf_t = _render_at_tilt(float(tilt))
        if tilt == tilts[-1]:
            flux_blocked = flux_t
        bc = get_center_of_mass(bitmaps=flux_t.unsqueeze(0))
        e_px, u_px = float(bc[0, 0]), float(bc[0, 1])
        res_u, res_e = flux_t.shape
        e_m = e_px / (res_e - 1) * width_m
        u_m = u_px / (res_u - 1) * height_m
        records.append({"tilt": float(tilt), "blocked_fraction": bf_t, "e_m": e_m, "u_m": u_m})
        print(f"tilt={tilt:.3f}  blocked={bf_t*100:5.2f}%  centroid=({e_m:.3f}, {u_m:.3f}) m")

    e_arr = np.array([r["e_m"] for r in records])
    u_arr = np.array([r["u_m"] for r in records])
    tilt_arr = np.array([r["tilt"] for r in records])
    bf_arr = np.array([r["blocked_fraction"] for r in records])

    total_shift = float(np.hypot(e_arr[-1] - e_arr[0], u_arr[-1] - u_arr[0]))
    direction = "UP" if u_arr[-1] > u_arr[0] else "DOWN"
    pad_e = max(0.4, (e_arr.max() - e_arr.min()) * 0.6)
    pad_u = max(0.4, (u_arr.max() - u_arr.min()) * 0.6)

    norm_bg = (flux_blocked / flux_blocked.sum()).numpy()

    fig, (ax_full, ax_zoom, ax_trace) = plt.subplots(
        1, 3, figsize=(21, 6.5), gridspec_kw={"width_ratios": [1.0, 1.0, 0.85]}
    )

    def _draw(ax, zoomed: bool):
        ax.imshow(norm_bg, cmap="inferno", origin="lower", extent=[0, width_m, 0, height_m], aspect="equal")
        ax.plot(e_arr, u_arr, "-", c="white", lw=1.2, alpha=0.8, zorder=4)
        sc_ = ax.scatter(e_arr, u_arr, c=tilt_arr, cmap="viridis_r", s=60, zorder=5,
                          label="centroid (colour = tilt)")
        ax.scatter(e_arr[0], u_arr[0], marker="o", s=130, c="deepskyblue", edgecolor="k", linewidths=0.8,
                   zorder=6, label="no blocking (horizontal)")
        ax.scatter(e_arr[-1], u_arr[-1], marker="X", s=130, c="red", edgecolor="k", linewidths=0.8,
                   zorder=6, label="max blocking (vertical)")
        ax.set_xlabel("target e [m] (as seen standing in field, facing tower)")
        ax.set_ylabel("target u [m] (up)")
        ax.set_aspect("equal")
        if zoomed:
            ax.set_xlim(e_arr.min() - pad_e, e_arr.max() + pad_e)
            ax.set_ylim(u_arr.min() - pad_u, u_arr.max() + pad_u)
            ax.set_title(f"Zoomed on the trajectory\n{args.n_steps} steps, horizontal -> vertical")
        else:
            ax.set_xlim(0, width_m); ax.set_ylim(0, height_m)
            ax.set_title(f"Centroid trajectory over FULL blocked flux image ({bf_arr[-1]:.1%} blocked)\n"
                         f"{args.n_steps} steps, horizontal -> vertical")
        return sc_

    _draw(ax_full, zoomed=False)
    sc = _draw(ax_zoom, zoomed=True)
    ax_zoom.legend(loc="upper right", fontsize=8)
    fig.colorbar(sc, ax=ax_zoom, fraction=0.03, pad=0.02,
                 label="tilt (1=horizontal/no block, 0=vertical/max block)")

    ax_trace.plot(bf_arr * 100, u_arr, "-o", c="tab:blue", ms=4)
    ax_trace.scatter(bf_arr[0] * 100, u_arr[0], marker="o", s=130, c="deepskyblue", edgecolor="k", linewidths=0.8, zorder=5)
    ax_trace.scatter(bf_arr[-1] * 100, u_arr[-1], marker="X", s=130, c="red", edgecolor="k", linewidths=0.8, zorder=5)
    ax_trace.set_title("Centroid height vs. blocked fraction")
    ax_trace.set_xlabel("blocked fraction of rays [%]")
    ax_trace.set_ylabel("target u [m] (up)")

    fig.suptitle(
        f"{HELIOSTAT_ID} - sun sample {args.sun_sample}, Deflectometry {surface_label}, ideal (forward-aim) kinematics\n"
        f"{len(blocker_names)} blockers ({', '.join(blocker_names)})\n"
        f"centroid shift horizontal->vertical = {total_shift * 1000:.1f} mm, direction = {direction}, "
        f"target plate {width_m:.2f} m x {height_m:.2f} m",
        y=1.05,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    out = OUT_DIR / f"ba72_centroid_trajectory_sample_{args.sun_sample}_{args.surface}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    print(f"total centroid shift = {total_shift*1000:.2f} mm, direction = {direction}")


if __name__ == "__main__":
    main()
