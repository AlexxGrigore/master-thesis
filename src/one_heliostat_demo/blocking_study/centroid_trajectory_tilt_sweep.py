"""Flux-centroid trajectory as neighbouring heliostats tilt from horizontal to vertical.

Generalized from `ba72_centroid_trajectory_sample_physical.py`, with three
changes:

  * `--heliostat-id` / `--blockers` instead of BA72 hardcoded (defaults to the
    2 nearest other heliostats, same convention as `mirror_facet_blocking_map.py`).
  * Blockers are tilted with `blocking_utils.blocker_rotation_facing_direction`
    (face the STUDIED heliostat's own fixed line of sight to the target)
    instead of `blocker_rotation_for_sun` (face the sun's azimuth) -- see
    `mirror_facet_blocking_map.py`'s docstring for why the sun-facing
    convention can under-represent blocking at some sun positions (BA72's
    sunrise sample put a "vertical, max-block" pose within 1.5 deg of
    perfectly edge-on to the ray path it was supposed to block).
  * Loops over 3 representative sun positions (sunrise, noon, sunset) by
    default instead of one fixed `--sun-sample`, and loads the trained
    Stage-1 kinematics checkpoint (matching `mirror_facet_flux_map.py` /
    `mirror_facet_blocking_map.py`) instead of ideal forward-aim kinematics,
    so all of a heliostat's plots in `new_outputs/<ID>/` reflect the same
    kinematic state.

At each of `--n-steps` tilt steps (1.0 = horizontal/no block -> 0.0 =
vertical/max block), the full flux bitmap is Gaussian-blurred (`--blur-sigma`,
default 1.25) before both the center-of-mass calculation and display -- at
`--surface-points` (default 50) points per facet the raw ray-traced bitmap is
noisy enough that the un-blurred centroid trajectory is dominated by that
noise rather than the actual blocking-driven shift.

Centroid pixel coordinates come from `artist.flux.get_center_of_mass` and are
converted to target-plate metres by hand (bitmap shape + target dimensions),
never through `bitmap_coordinates_to_target_coordinates` -- see
project_artist_bitmap_to_world_u_sign_bug.md for why that path's up/down
sign cannot be trusted.

Usage
-----
    python centroid_trajectory_tilt_sweep.py --heliostat-id BA72 --surface real
    python centroid_trajectory_tilt_sweep.py --heliostat-id BA72 --surface ideal
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

from blocking_utils import (  # noqa: E402
    aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces, one_hot_mask,
)
from brute_blocking import capture_target_intersections, exact_blocking  # noqa: E402
from heliostat_context import (  # noqa: E402
    TARGET_NAME, default_out_dir, default_stage1_checkpoint, load_neighbourhood_scenario,
    load_stage1_kinematics, looks_reachable, nearest_neighbour_names, target_plate_dimensions,
)
from sun_positions import load_train_sun_positions, sunrise_noon_sunset_candidates  # noqa: E402

log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heliostat-id", default="BA72")
    parser.add_argument("--surface", choices=["real", "ideal"], required=True)
    parser.add_argument("--blockers", default=None,
                         help="comma-separated heliostat ids to sweep; default: the 2 nearest other heliostats")
    parser.add_argument("--n-steps", type=int, default=20)
    parser.add_argument("--surface-points", type=int, default=50, help="surface points per facet axis (N x N)")
    parser.add_argument("--rays", type=int, default=10)
    parser.add_argument("--blur-sigma", type=float, default=1.25)
    parser.add_argument("--sun-sample", default=None,
                         help="use this exact dataset sample id instead of the sunrise/noon/sunset default")
    parser.add_argument("--stage1-checkpoint", default=None, type=pathlib.Path,
                         help="default: outputs/new_mapping_function/<id>_occlusion/stage1_only/stage1_checkpoint.pt")
    parser.add_argument("--out-dir", default=None, type=pathlib.Path,
                         help="default: new_outputs/<id>/centroid_trajectory")
    args = parser.parse_args()

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    heliostat_id = args.heliostat_id
    label = "ON" if args.surface == "real" else "OFF"
    checkpoint_path = args.stage1_checkpoint or default_stage1_checkpoint(heliostat_id)
    out_dir = args.out_dir or default_out_dir(heliostat_id, "centroid_trajectory")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    scenario = load_neighbourhood_scenario(heliostat_id, args.surface, device,
                                            surface_points_per_facet=args.surface_points)
    scenario.set_number_of_rays(args.rays)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kinematic = hg.kinematics
    hel_idx = hg.names.index(heliostat_id)
    n_hel = hg.number_of_heliostats
    load_stage1_kinematics(kinematic, checkpoint_path, device)

    blocker_names = args.blockers.split(",") if args.blockers else nearest_neighbour_names(hg, hel_idx, k=2)
    blocker_rows = [hg.names.index(b) for b in blocker_names]
    log.info(f"blockers: {blocker_names}")

    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    tgt = torch.tensor([target_index], device=device)
    aim_point = scenario.solar_tower.get_centers_of_target_areas(target_area_indices=tgt, device=device)
    mask = one_hot_mask(hel_idx, 1, n_hel, device)
    width_m, height_m = target_plate_dimensions(scenario, target_index)

    hel_pos = hg.positions[hel_idx, :3].detach().cpu().numpy()
    target_pos = aim_point.view(-1)[:3].detach().cpu().numpy()
    to_target_direction = torch.tensor(target_pos - hel_pos, dtype=torch.float)

    if args.sun_sample is not None:
        samples = load_train_sun_positions()
        sun_candidates = {f"sample_{args.sun_sample}": [next(s for s in samples if s["sample_id"] == args.sun_sample)]}
    else:
        sun_candidates = sunrise_noon_sunset_candidates()

    def _probe_reachable(sun: torch.Tensor) -> bool:
        """No-blocking check that BA72's OWN alignment (independent of blocker tilt) actually
        lands on the target for this sun sample -- see mirror_facet_flux_map.py's identical check."""
        with torch.no_grad():
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            hg.align_surfaces_with_incident_ray_directions(
                aim_points=aim_point, incident_ray_directions=sun,
                active_heliostats_mask=mask, device=device,
            )
            ray_tracer = HeliostatRayTracer(
                scenario=scenario, heliostat_group=hg, blocking_active=False,
                world_size=1, rank=0, batch_size=1, random_seed=7,
            )
            with capture_target_intersections() as captured:
                ray_tracer.trace_rays(
                    incident_ray_directions=sun, active_heliostats_mask=mask,
                    target_area_indices=tgt, device=device,
                )
        e_px = captured["bitmap_e"][0].mean(dim=0).cpu().numpy()
        u_px = captured["bitmap_u"][0].mean(dim=0).cpu().numpy()
        return looks_reachable(e_px, u_px)

    def _render_at_tilt(sun: torch.Tensor, tilt: float):
        surfaces = aimed_neighbour_surfaces(hg, scenario, sun[0], target_index, device)  # everyone aimed normally
        rotation = blocker_rotation_facing_direction(to_target_direction, tilt)
        for row in blocker_rows:
            surfaces[row] = manually_rotated_surfaces(hg, row, rotation).to(device)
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
        # HeliostatRayTracer.trace_rays returns the bitmap in tensor/image convention (row 0 =
        # physical TOP -- see bilinear_splatting's explicit torch.flip(..., [1]) with the comment
        # "tensor indices have their origin in the top left, but our image indices have their
        # origin in the bottom left"). get_center_of_mass has no knowledge of that flip; it just
        # averages raw row index, so used directly it silently returns an upside-down centroid.
        # Flipping back here restores "row index increases with physical up", matching
        # capture_target_intersections' bitmap_u (never flipped) used throughout the rest of this
        # module. Verified numerically: with this flip, the bitmap centroid of a heavily
        # bottom-blocked BA72 trace agrees with the unblocked-ray mean of bitmap_u to ~2 mm;
        # without it, the centroid comes out ~250 mm off and in the wrong half of the target plate.
        flux = torch.flip(flux_out[0].detach().cpu(), dims=[0])
        return flux, float(1.0 - bf.item())

    def _run_sweep(sun: torch.Tensor):
        tilts = np.linspace(1.0, 0.0, args.n_steps)
        records = []
        flux_blocked = None
        for tilt in tilts:
            flux_t, bf_t = _render_at_tilt(sun, float(tilt))
            flux_blurred = torch.from_numpy(gaussian_filter(flux_t.numpy(), sigma=args.blur_sigma))
            if tilt == tilts[-1]:
                flux_blocked = flux_blurred
            bc = get_center_of_mass(bitmaps=flux_blurred.unsqueeze(0))
            e_px, u_px = float(bc[0, 0]), float(bc[0, 1])
            res_u, res_e = flux_blurred.shape
            e_m = e_px / (res_e - 1) * width_m
            u_m = u_px / (res_u - 1) * height_m
            records.append({"tilt": float(tilt), "blocked_fraction": bf_t, "e_m": e_m, "u_m": u_m})
        return records, flux_blocked

    for sun_label, candidates in sun_candidates.items():
        sun_record = candidates[0]
        sun = torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float, device=device).view(1, 4)
        for fallback in candidates[1:]:
            if _probe_reachable(sun):
                break
            log.warning(f"[{sun_label}] sample {sun_record['sample_id']} (el={sun_record['sun_elevation_deg']:.1f} deg) "
                        f"misses the target for {heliostat_id} (unreachable orientation); "
                        f"falling back to sample {fallback['sample_id']}")
            sun_record = fallback
            sun = torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float, device=device).view(1, 4)

        records, flux_blocked = _run_sweep(sun)

        e_arr = np.array([r["e_m"] for r in records])
        u_arr = np.array([r["u_m"] for r in records])
        tilt_arr = np.array([r["tilt"] for r in records])
        bf_arr = np.array([r["blocked_fraction"] for r in records])

        total_shift = float(np.hypot(e_arr[-1] - e_arr[0], u_arr[-1] - u_arr[0]))
        direction = "UP" if u_arr[-1] > u_arr[0] else "DOWN"
        pad_e = max(0.4, (e_arr.max() - e_arr.min()) * 0.6)
        pad_u = max(0.4, (u_arr.max() - u_arr.min()) * 0.6)

        norm_bg = (flux_blocked / flux_blocked.sum()).numpy()

        fig = plt.figure(figsize=(14, 11))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.8], height_ratios=[1.3, 1.0], hspace=0.28, wspace=0.3)
        ax_full = fig.add_subplot(gs[0, 0])
        ax_zoom = fig.add_subplot(gs[1, 0])
        ax_trace = fig.add_subplot(gs[:, 1])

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
        fig.colorbar(sc, ax=ax_zoom, fraction=0.05, pad=0.02,
                     label="tilt (1=horizontal/no block, 0=vertical/max block)")

        ax_trace.plot(bf_arr * 100, u_arr, "-o", c="tab:blue", ms=4)
        ax_trace.scatter(bf_arr[0] * 100, u_arr[0], marker="o", s=130, c="deepskyblue", edgecolor="k",
                          linewidths=0.8, zorder=5)
        ax_trace.scatter(bf_arr[-1] * 100, u_arr[-1], marker="X", s=130, c="red", edgecolor="k",
                          linewidths=0.8, zorder=5)
        ax_trace.set_title("Centroid height vs. blocked fraction")
        ax_trace.set_xlabel("blocked fraction of rays [%]")
        ax_trace.set_ylabel("target u [m] (up)")

        az, el = sun_record["sun_azimuth_deg"], sun_record["sun_elevation_deg"]
        fig.suptitle(
            f"{heliostat_id} - {sun_label} (az {az:.0f} deg, el {el:.0f} deg), Deflectometry {label}\n"
            f"{len(blocker_names)} blockers ({', '.join(blocker_names)}), vertical pose faces the target "
            f"(not the sun)\n"
            f"centroid shift horizontal->vertical = {total_shift * 1000:.1f} mm, direction = {direction}, "
            f"target plate {width_m:.2f} m x {height_m:.2f} m",
            y=0.99,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        out = out_dir / f"{heliostat_id.lower()}_centroid_trajectory_{args.surface}_{sun_label}.png"
        fig.savefig(out, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}")
        print(f"[{sun_label}] total centroid shift = {total_shift*1000:.2f} mm, direction = {direction}")


if __name__ == "__main__":
    main()
