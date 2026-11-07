"""Generic REAL-deflectometry-surface counterpart to `occlusion_sweep.py`.

`occlusion_sweep.py` runs the tilt sweep on the full 1277-heliostat field
scenario, which is ideal-surfaced for every heliostat except AY36. For a
heliostat with its own real deflectometry scan, this instead uses its
per-heliostat neighbourhood scenario (`scenarios/neighbourhoods/<id>/
scenario.h5`, built via `build_neighbourhood_scenario.py` -- the studied
heliostat gets its real measured surface, blockers stay ideal), with ALL
other group members as naturally-aimed blockers (not a curated subset --
whichever are actually in the beam path will show it), ideal kinematics
(no trained checkpoint), ROUND-TRIPPED through the same TRAIN sun sample id
used for that heliostat's ideal-surface run, so the two are directly
comparable.

Same three outputs as `occlusion_sweep.py`, written to
outputs/new_mapping_function/blocking_study/blocking_validation/<id>_realsurf/.

Usage
-----
    python realsurf_idealkin_sweep.py --heliostat-id BF23 --sun-sample 0067
    python realsurf_idealkin_sweep.py --heliostat-id BH65 --sun-sample 0026
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.scenario.scenario import Scenario  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

from blocking_utils import manually_rotated_surfaces, one_hot_mask, rotation_about_axis  # noqa: E402
from brute_blocking import exact_blocking  # noqa: E402
from validate_blocking_flux import load_train_sun_positions  # noqa: E402

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]
TARGET_NAME = "solar_tower_juelich_lower"


def render_frame(flux: torch.Tensor, path: pathlib.Path, title_lines: list[str], vmax: float,
                  centroid_px: tuple[float, float] | None = None) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=110)
    im = ax.imshow(flux.numpy(), cmap="inferno", origin="upper", vmin=0.0, vmax=vmax)
    if centroid_px is not None:
        ax.scatter(*centroid_px, marker="+", s=140, c="deepskyblue", linewidths=2.2, zorder=6,
                   label="centroid")
        ax.legend(loc="upper right", fontsize=7, framealpha=0.85)
    ax.set_title("\n".join(title_lines), fontsize=10)
    ax.set_xlabel("bitmap e [px]", fontsize=8); ax.set_ylabel("bitmap u [px]", fontsize=8)
    ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="flux [a.u.]")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heliostat-id", required=True)
    parser.add_argument("--sun-sample", required=True)
    parser.add_argument("--n-steps", type=int, default=20)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--surface-points", type=int, default=100)
    parser.add_argument("--rays", type=int, default=10)
    args = parser.parse_args()
    heliostat_id = args.heliostat_id

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    scenario_path = _ROOT / "scenarios" / "neighbourhoods" / heliostat_id / "scenario.h5"
    if not scenario_path.exists():
        raise FileNotFoundError(f"{scenario_path} missing -- run build_neighbourhood_scenario.py {heliostat_id} first.")

    OUT_DIR = (
        _ROOT / "outputs" / "new_mapping_function" / "blocking_study" / "blocking_validation"
        / f"{heliostat_id}_realsurf"
    )
    PLOT_DIR = OUT_DIR / "plots"
    GIF_DIR = OUT_DIR / "gifs"
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    GIF_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    with h5py.File(scenario_path) as fh:
        scenario = Scenario.load_scenario_from_hdf5(
            scenario_file=fh, device=device,
            number_of_surface_points_per_facet=torch.tensor([args.surface_points, args.surface_points]),
        )
    scenario.set_number_of_rays(args.rays)
    hg = scenario.heliostat_field.heliostat_groups[0]
    hel_idx = hg.names.index(heliostat_id)
    n_hel = hg.number_of_heliostats
    log.info(f"{heliostat_id}: group members {list(hg.names)}, row {hel_idx}. Ideal kinematics (no injection).")

    samples = load_train_sun_positions()
    sun_record = next(s for s in samples if s["sample_id"] == args.sun_sample)
    sun = torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float, device=device).view(1, 4)
    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    tgt = torch.tensor([target_index], device=device)
    aim_point = scenario.solar_tower.get_centers_of_target_areas(target_area_indices=tgt, device=device)

    hel_pos = hg.positions[hel_idx, :3].float()
    tower_ref = scenario.solar_tower.target_areas[0].centers[:, :3].float().mean(dim=0)
    hel_dist_m = float(torch.norm(hel_pos - tower_ref.to(device)).item())

    d3 = sun[0, :3].detach().cpu()
    sun_h = -d3[:2]
    n_vertical = torch.tensor([sun_h[0], sun_h[1], 0.0]) / torch.norm(sun_h)
    n_horizontal = torch.tensor([0.0, 0.0, 1.0])
    up = torch.tensor([0.0, 0.0, 1.0])
    x_w = torch.linalg.cross(up, n_vertical); x_w = x_w / x_w.norm()
    r_vertical = torch.stack([x_w, up, n_vertical], dim=1)
    tilt_axis = torch.linalg.cross(n_vertical, n_horizontal); tilt_axis = tilt_axis / tilt_axis.norm()

    blocker_rows = [i for i in range(n_hel) if i != hel_idx]
    blocker_names = [str(hg.names[r]) for r in blocker_rows]

    frames_dir = PLOT_DIR / "frames_occlusion_sweep"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames_dir_c = PLOT_DIR / "frames_occlusion_sweep_with_centroid"
    frames_dir_c.mkdir(parents=True, exist_ok=True)

    tilts = np.linspace(0.0, 1.0, args.n_steps)
    records = []
    fluxes = []
    mask = one_hot_mask(hel_idx, 1, n_hel, device)
    for tilt in tilts:
        rotation = rotation_about_axis(tilt_axis, float(tilt) * np.pi / 2.0) @ r_vertical
        surfaces = torch.stack(
            [manually_rotated_surfaces(hg, row, rotation).to(device) for row in blocker_rows], dim=0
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
                flux, _, _, bf = ray_tracer.trace_rays(
                    incident_ray_directions=sun, active_heliostats_mask=mask,
                    target_area_indices=tgt, device=device,
                )
        bitmap_res = ray_tracer.bitmap_resolution
        bc = get_center_of_mass(bitmaps=flux, device=device)
        cent = bitmap_coordinates_to_target_coordinates(
            bitmap_coordinates=bc, bitmap_resolution=bitmap_res,
            solar_tower=scenario.solar_tower, target_area_indices=tgt, device=device,
        )[0]
        fluxes.append(flux[0].detach().cpu())
        records.append({
            "tilt": float(tilt), "blocked_fraction": float(1.0 - bf.item()),
            "centroid_enu": cent.cpu().tolist(),
            "centroid_px": (float(bc[0, 0].item()), float(bc[0, 1].item())),
            "total_flux": float(flux.sum()),
        })
        print(f"tilt={tilt:.3f}  blocked={records[-1]['blocked_fraction']*100:5.2f}%  "
              f"centroid_px={records[-1]['centroid_px']}")

    shared_vmax = max(float(f.max()) for f in fluxes)
    for step, (flux, r) in enumerate(zip(fluxes, records)):
        title_lines = [
            f"{heliostat_id} focal spot (REAL surface, sample {args.sun_sample}) | step {step + 1}/{args.n_steps}",
            f"tilt {r['tilt'] * 100:.0f} %   blocked {r['blocked_fraction'] * 100:.2f} %   "
            f"flux {r['total_flux']:.0f}",
        ]
        render_frame(flux, frames_dir / f"frame_{step:03d}.png", title_lines, vmax=shared_vmax)
        render_frame(flux, frames_dir_c / f"frame_{step:03d}.png", title_lines, vmax=shared_vmax,
                     centroid_px=r["centroid_px"])
    pngs = sorted(frames_dir.glob("frame_*.png"))
    images = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in pngs]
    images[0].save(GIF_DIR / "focal_spot_occlusion_sweep.gif", save_all=True,
                    append_images=images[1:], duration=int(1000.0 / args.fps), loop=0)
    pngs_c = sorted(frames_dir_c.glob("frame_*.png"))
    images_c = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in pngs_c]
    images_c[0].save(GIF_DIR / "focal_spot_occlusion_sweep_with_centroid.gif", save_all=True,
                      append_images=images_c[1:], duration=int(1000.0 / args.fps), loop=0)

    from mpl_toolkits.axes_grid1.inset_locator import mark_inset, zoomed_inset_axes

    px = np.array([r["centroid_px"] for r in records])
    unblocked_flux = fluxes[-1].numpy()

    def _plot_endpoints(ax, marker_size=60, lw=0.8):
        ax.scatter(*px[0], marker="X", s=marker_size, c="red", edgecolor="k", linewidths=lw,
                   zorder=6, label=f"vertical (max block, {records[0]['blocked_fraction']*100:.0f}%)")
        ax.scatter(*px[-1], marker="o", s=marker_size, c="deepskyblue", edgecolor="k", linewidths=lw,
                   zorder=6, label=f"horizontal (no block, {records[-1]['blocked_fraction']*100:.1f}%)")

    fig1, ax1 = plt.subplots(figsize=(7.6, 6.4))
    im = ax1.imshow(unblocked_flux, cmap="inferno", origin="upper", vmin=0.0, vmax=float(unblocked_flux.max()))
    fig1.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="flux [a.u.] (unblocked)")
    _plot_endpoints(ax1)
    ax1.set_xlabel("bitmap e [px]"); ax1.set_ylabel("bitmap u [px]")
    ax1.set_title(f"{heliostat_id}: focal spot (unblocked) with the two occlusion endpoints\n"
                  f"(Deflectometry ON, {len(blocker_names)} real neighbours, sample {args.sun_sample})")
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.9)

    pad_px = 8
    x0, x1 = min(px[0, 0], px[-1, 0]) - pad_px, max(px[0, 0], px[-1, 0]) + pad_px
    y0, y1 = min(px[0, 1], px[-1, 1]) - pad_px, max(px[0, 1], px[-1, 1]) + pad_px
    axins = zoomed_inset_axes(ax1, zoom=unblocked_flux.shape[0] / (x1 - x0) * 0.16, loc="lower left",
                               bbox_to_anchor=(0.02, 0.02), bbox_transform=ax1.transAxes, borderpad=0)
    axins.imshow(unblocked_flux, cmap="inferno", origin="upper", vmin=0.0, vmax=float(unblocked_flux.max()))
    _plot_endpoints(axins, marker_size=110, lw=1.0)
    axins.set_xlim(x0, x1); axins.set_ylim(y1, y0)
    axins.set_xticks([]); axins.set_yticks([])
    for spine in axins.spines.values():
        spine.set_edgecolor("white"); spine.set_linewidth(1.5)
    mark_inset(ax1, axins, loc1=1, loc2=3, fc="none", ec="white", lw=1.0, zorder=3)
    fig1.tight_layout()
    fig1.savefig(PLOT_DIR / "centroid_trail_over_flux.png", dpi=140)
    plt.close(fig1)

    enu = np.array([r["centroid_enu"][:3] for r in records])
    ref_east, ref_up = enu[-1, 0], enu[-1, 2]
    east_m, up_m = enu[:, 0] - ref_east, enu[:, 2] - ref_up

    fig2, ax2 = plt.subplots(figsize=(9.5, 6.4))
    ax2.plot(east_m, up_m, "-", c="gray", lw=1.2, alpha=0.7, zorder=4)
    sc2 = ax2.scatter(east_m, up_m, c=tilts, cmap="viridis", s=70, zorder=5, edgecolor="k", linewidths=0.5)
    ax2.scatter(east_m[0], up_m[0], marker="X", s=80, c="red", edgecolor="k", linewidths=0.8,
                zorder=6, label=f"vertical (max block, {records[0]['blocked_fraction']*100:.0f}%)")
    ax2.scatter(east_m[-1], up_m[-1], marker="o", s=80, c="deepskyblue", edgecolor="k", linewidths=0.8,
                zorder=6, label=f"horizontal (no block, {records[-1]['blocked_fraction']*100:.1f}%) = origin")
    fig2.colorbar(sc2, ax=ax2, label="tilt (0=vertical/max block, 1=horizontal/none)")
    ax2.axhline(0, c="0.85", lw=0.8, zorder=1); ax2.axvline(0, c="0.85", lw=0.8, zorder=1)
    ax2.set_xlabel("east offset from unblocked centroid [m]")
    ax2.set_ylabel("up offset from unblocked centroid [m]")
    ax2.set_title(f"{heliostat_id}: centroid trajectory relative to the unblocked position\n"
                  f"(Deflectometry ON, sample {args.sun_sample})")
    ax2.legend(loc="best", fontsize=8)
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(PLOT_DIR / "centroid_trajectory_meters.png", dpi=140)
    plt.close(fig2)

    up_delta = (enu[0, 2] - enu[-1, 2]) * 1000
    direction = "DOWN (reversed)" if up_delta < 0 else "UP (intuitive)"
    print(f"\ndelta_up = {up_delta:.2f} mm -> {direction}")

    (PLOT_DIR / "centroid_vs_occlusion.json").write_text(json.dumps({
        "sun_sample": args.sun_sample, "blockers": blocker_names, "records": records, "hel_dist_m": hel_dist_m,
    }, indent=2))
    print(f"wrote plots to {PLOT_DIR}")


if __name__ == "__main__":
    main()
