"""Full per-sample centroid-scatter + flux-image pair, for a heliostat that
only has a standalone `scenarios/one_heliostat_scenarios/<ID>/scenario.h5`
(no `scenarios/neighbourhoods/<ID>/` scenario, so
`be25_centroid_scatter_no_blocking.py` / `be25_centroid_flux_examples.py`
don't apply). Same measurement and same plot style as those two scripts,
just sourced from the standalone scenario used by
`field_centroid_scatter_no_blocking.py`, over the FULL 99 sun positions
(that script only used a reduced subset per heliostat to keep the field-wide
cost bounded).

Usage
-----
    python standalone_centroid_scatter_and_flux.py AA24
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
from types import SimpleNamespace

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

from train import _load_scenario, _one_hot_active  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402
from validate_blocking_flux import load_train_sun_positions  # noqa: E402
from field_centroid_scatter_no_blocking import _ensure_calibration, SCENARIOS_DIR  # noqa: E402
from be25_centroid_scatter_no_blocking import (  # noqa: E402
    ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, apply_sunshape,
)

log = logging.getLogger(__name__)

TARGET_NAME = "solar_tower_juelich_lower"


def _trace(scenario, hg, hel_idx, sun, target_index, aim_point, device, seed=7):
    n_hel = hg.number_of_heliostats
    mask = _one_hot_active(hel_idx, 1, n_hel, device)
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
        flux, _, _, _ = ray_tracer.trace_rays(
            incident_ray_directions=sun.view(1, 4), active_heliostats_mask=mask,
            target_area_indices=torch.tensor([target_index], device=device), device=device,
        )
    bitmap_res = ray_tracer.bitmap_resolution
    bc = get_center_of_mass(bitmaps=flux, device=device)
    centroid_enu = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=bc, bitmap_resolution=bitmap_res,
        solar_tower=scenario.solar_tower, target_area_indices=torch.tensor([target_index], device=device),
        device=device,
    )[0, :3].cpu().numpy()
    return flux[0].detach().cpu().numpy(), centroid_enu, bitmap_res


def _enu_to_plate_meters(point_enu: np.ndarray, center_enu: np.ndarray, width: float,
                          height: float) -> tuple[float, float]:
    """Physical position on the target plate, in metres from its BOTTOM-LEFT corner
    (x = east/right, y = up), the project's standard flux-image convention.
    """
    x_m = (point_enu[0] - center_enu[0]) + width / 2.0
    y_m = (point_enu[2] - center_enu[2]) + height / 2.0
    return x_m, y_m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heliostat_id")
    parser.add_argument("--surface-points", type=int, default=50)
    parser.add_argument("--rays", type=int, default=50)
    parser.add_argument("--flux-rays", type=int, default=500)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()
    hid = args.heliostat_id

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    device = torch.device("cpu")
    cfg = SimpleNamespace(SURFACE_POINTS_PER_FACET=args.surface_points)
    scenario_path = SCENARIOS_DIR / hid / "scenario.h5"
    scenario, hg, hel_dist_m, hel_idx = _load_scenario(hid, cfg, device, scenario_path=scenario_path)
    scenario.set_number_of_rays(args.rays)

    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    aim_point = scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=torch.tensor([target_index], device=device), device=device
    )[0]
    aim_enu = aim_point[:3].detach().cpu().numpy()

    sunshape_std_mrad = _ensure_calibration(hid) or ARTIST_DEFAULT_SUNSHAPE_STD_MRAD
    apply_sunshape(scenario, args.rays, sunshape_std_mrad, device)
    log.info(f"{hid}: sunshape std {sunshape_std_mrad:.3f} mrad")

    samples = load_train_sun_positions()
    records = []
    for i, s in enumerate(samples):
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
        flux, cent, bitmap_res = _trace(scenario, hg, hel_idx, sun, target_index, aim_point, device)
        if float(flux.sum()) <= 0.0:
            print(f"[{i + 1}/{len(samples)}] {s['sample_id']}  UNREACHABLE -- excluded")
            continue
        east_mrad = float((cent[0] - aim_enu[0]) / hel_dist_m * 1000.0)
        up_mrad = float((cent[2] - aim_enu[2]) / hel_dist_m * 1000.0)
        dist_mrad = float(np.linalg.norm(cent - aim_enu) / hel_dist_m * 1000.0)
        records.append({
            "sample_id": s["sample_id"], "sun_azimuth_deg": s["sun_azimuth_deg"],
            "sun_elevation_deg": s["sun_elevation_deg"],
            "aim_error_mrad": dist_mrad, "east_offset_mrad": east_mrad, "up_offset_mrad": up_mrad,
        })
        print(f"[{i + 1}/{len(samples)}] {s['sample_id']}  az={s['sun_azimuth_deg']:6.1f} "
              f"el={s['sun_elevation_deg']:5.1f}  dist={dist_mrad:.4f}  east={east_mrad:+.4f}  up={up_mrad:+.4f}")

    out_dir = args.output_dir or (_src.parents[0] / "outputs" / "new_mapping_function" / "centroid_scatter" / hid)
    out_dir.mkdir(parents=True, exist_ok=True)

    aim_err = np.array([r["aim_error_mrad"] for r in records])
    east_off = np.array([r["east_offset_mrad"] for r in records])
    up_off = np.array([r["up_offset_mrad"] for r in records])
    az = np.array([r["sun_azimuth_deg"] for r in records])

    (out_dir / "centroid_scatter.json").write_text(json.dumps({
        "heliostat_id": hid, "surface": f"real deflectometry (scenarios/one_heliostat_scenarios/{hid}/scenario.h5)",
        "hel_dist_m": hel_dist_m, "surface_points_per_facet": args.surface_points,
        "rays_per_surface_point": args.rays, "sunshape_std_mrad": sunshape_std_mrad,
        "records": records,
        "summary": {
            "aim_error_mean_mrad": float(aim_err.mean()), "aim_error_std_mrad": float(aim_err.std()),
            "aim_error_median_mrad": float(np.median(aim_err)), "aim_error_max_mrad": float(aim_err.max()),
            "east_offset_mean_mrad": float(east_off.mean()), "up_offset_mean_mrad": float(up_off.mean()),
        },
    }, indent=2))

    # ---------------------------------------------------------------- scatter plot
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.2, 7.6))
    lim = float(np.max(np.abs(np.concatenate([east_off, up_off]))) * 1.3)
    sc = ax.scatter(east_off, up_off, c=az, cmap="viridis", s=40, edgecolor="k", linewidths=0.5, zorder=3)
    ax.axhline(0, color="0.6", lw=0.8, zorder=1)
    ax.axvline(0, color="0.6", lw=0.8, zorder=1)
    ax.scatter([0], [0], marker="+", s=220, color="black", linewidths=2.0, zorder=5, label="true aim point (0, 0)")
    ax.scatter([east_off.mean()], [up_off.mean()], marker="D", s=120, color="red", edgecolor="k",
               linewidths=1.0, zorder=4, label=f"mean centroid ({east_off.mean():+.4f}, {up_off.mean():+.4f}) mrad")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("east offset [mrad]  (west <- 0 -> east)")
    ax.set_ylabel("up offset [mrad]  (down <- 0 -> up)")
    ax.set_title(f"Centroid position relative to the true aim point ({len(records)} sun positions)")
    ax.legend(fontsize=9, loc="upper left")
    fig.colorbar(sc, ax=ax, label="sun azimuth [deg]", fraction=0.046, pad=0.04)
    ax.grid(alpha=0.25)
    cm_per_0p1_mrad = 0.1e-3 * hel_dist_m * 100.0
    ax.annotate(
        f"distance from origin: mean {aim_err.mean():.4f}, median {np.median(aim_err):.4f}, "
        f"max {aim_err.max():.4f} mrad\n"
        f"0.1 mrad ≈ {cm_per_0p1_mrad:.2f} cm at the target (heliostat-to-target distance {hel_dist_m:.0f} m)",
        xy=(0.02, -0.11), xycoords="axes fraction", ha="left", va="top", fontsize=9, color="#555555",
    )
    fig.suptitle(f"{hid}: how much does the centroid scatter around the true reflection axis? (no blocking)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    scatter_path = out_dir / "centroid_scatter.png"
    fig.savefig(scatter_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {scatter_path}")

    # ---------------------------------------------------------------- flux examples
    most_east = max(records, key=lambda r: r["east_offset_mrad"])
    most_west = min(records, key=lambda r: r["east_offset_mrad"])
    scenario.set_number_of_rays(args.flux_rays)
    apply_sunshape(scenario, args.flux_rays, sunshape_std_mrad, device)
    width, height = target_plate_dimensions(scenario, target_index)
    sample_lookup = {s["sample_id"]: s for s in samples}

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    for ax, rec, title in ((axes[0], most_east, "furthest EAST of true aim"),
                           (axes[1], most_west, "furthest WEST of true aim")):
        s = sample_lookup[rec["sample_id"]]
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
        flux, centroid_enu, bitmap_res = _trace(scenario, hg, hel_idx, sun, target_index, aim_point, device)
        dist_mrad = float(np.linalg.norm(centroid_enu - aim_enu) / hel_dist_m * 1000.0)
        aim_xy = _enu_to_plate_meters(aim_enu, aim_enu, width, height)
        centroid_xy = _enu_to_plate_meters(centroid_enu, aim_enu, width, height)

        # Physical units, metres from the target plate's BOTTOM-LEFT corner, up = up.
        ax.imshow(flux, cmap="inferno", origin="upper", extent=[0, width, 0, height])
        ax.scatter(*aim_xy, marker="+", s=90, color="#00BFFF", linewidths=1.5, zorder=5, label="true aim point")
        ax.scatter(*centroid_xy, marker="x", s=60, color="#FF1493", linewidths=1.5, zorder=5, label="flux centroid")
        ax.set_title(f"{rec['sample_id']}  az={s['sun_azimuth_deg']:.1f} deg  el={s['sun_elevation_deg']:.1f} deg\n"
                     f"{title}: {dist_mrad:.4f} mrad", fontsize=11)
        ax.set_xlabel("east [m] (from target's left edge)")
        ax.set_ylabel("up [m] (from target's bottom edge)")
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.85)

        from mpl_toolkits.axes_grid1.inset_locator import mark_inset, zoomed_inset_axes
        pad_m = max(0.05 * width, 3.0 * abs(centroid_xy[0] - aim_xy[0]), 3.0 * abs(centroid_xy[1] - aim_xy[1]))
        cx, cy = (aim_xy[0] + centroid_xy[0]) / 2.0, (aim_xy[1] + centroid_xy[1]) / 2.0
        x0, x1 = cx - pad_m, cx + pad_m
        y0, y1 = cy - pad_m, cy + pad_m
        axins = zoomed_inset_axes(ax, zoom=width / (x1 - x0) * 0.22, loc="lower left",
                                   bbox_to_anchor=(0.02, 0.02), bbox_transform=ax.transAxes, borderpad=0)
        axins.imshow(flux, cmap="inferno", origin="upper", extent=[0, width, 0, height])
        axins.scatter(*aim_xy, marker="+", s=90, color="#00BFFF", linewidths=1.5, zorder=5)
        axins.scatter(*centroid_xy, marker="x", s=60, color="#FF1493", linewidths=1.5, zorder=5)
        axins.set_xlim(x0, x1)
        axins.set_ylim(y0, y1)
        axins.set_xticks([])
        axins.set_yticks([])
        for spine in axins.spines.values():
            spine.set_edgecolor("white")
            spine.set_linewidth(1.5)
        mark_inset(ax, axins, loc1=1, loc2=3, fc="none", ec="white", lw=1.0, zorder=3)

    fig.suptitle(f"{hid}: two most extreme samples from the no-blocking centroid-scatter sweep",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    flux_path = out_dir / "centroid_flux_examples.png"
    fig.savefig(flux_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {flux_path}")


if __name__ == "__main__":
    main()
