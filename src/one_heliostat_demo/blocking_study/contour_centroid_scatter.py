"""How much does the upper-CONTOUR centroid scatter around the true aim
point, compared to the raw whole-image flux centroid?

Same measurement as `standalone_centroid_scatter_and_flux.py` (no blocking,
real deflectometry, nominal/ideal kinematics, calibrated per-heliostat
sunshape, over the same 99 sun positions), but the position measured is the
centre of mass of Wortberg's soft UPPER CONTOUR (`ContourExtractor` +
`contour_center_of_mass` from `artist_extensions/contour_loss.py`) instead of
the raw flux centroid. Both are computed on the SAME flux image per sample so
the two series are directly comparable.

Usage
-----
    python contour_centroid_scatter.py AA24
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
_ext = _src / "artist_extensions"
for _p in (str(_src), str(_sh), str(_here), str(_ext)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import set_logger_config  # noqa: E402

from contour_loss import ContourExtractor, contour_center_of_mass  # noqa: E402
from train import _load_scenario, _one_hot_active  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402
from validate_blocking_flux import load_train_sun_positions  # noqa: E402
from field_centroid_scatter_no_blocking import _ensure_calibration, SCENARIOS_DIR  # noqa: E402
from be25_centroid_scatter_no_blocking import (  # noqa: E402
    ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, apply_sunshape,
)

log = logging.getLogger(__name__)

TARGET_NAME = "solar_tower_juelich_lower"


def _trace(scenario, hg, hel_idx, sun, target_index, aim_point, device, extractor, seed=7):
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
        target_idx_t = torch.tensor([target_index], device=device)

        bc = get_center_of_mass(bitmaps=flux, device=device)
        centroid_enu = bitmap_coordinates_to_target_coordinates(
            bitmap_coordinates=bc, bitmap_resolution=bitmap_res,
            solar_tower=scenario.solar_tower, target_area_indices=target_idx_t, device=device,
        )[0, :3].cpu().numpy()

        contour = extractor(flux)
        cc = contour_center_of_mass(contour)
        contour_enu = bitmap_coordinates_to_target_coordinates(
            bitmap_coordinates=cc, bitmap_resolution=bitmap_res,
            solar_tower=scenario.solar_tower, target_area_indices=target_idx_t, device=device,
        )[0, :3].cpu().numpy()

    return flux[0].detach().cpu().numpy(), centroid_enu, contour_enu, bitmap_res


def _enu_to_plate_meters(point_enu: np.ndarray, center_enu: np.ndarray, width: float,
                          height: float) -> tuple[float, float]:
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
    extractor = ContourExtractor()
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
        flux, cent, cont, bitmap_res = _trace(
            scenario, hg, hel_idx, sun, target_index, aim_point, device, extractor
        )
        if float(flux.sum()) <= 0.0:
            print(f"[{i + 1}/{len(samples)}] {s['sample_id']}  UNREACHABLE -- excluded")
            continue
        if float(flux.max()) <= 0.0:
            print(f"[{i + 1}/{len(samples)}] {s['sample_id']}  empty flux -- excluded")
            continue

        east_c = float((cent[0] - aim_enu[0]) / hel_dist_m * 1000.0)
        up_c = float((cent[2] - aim_enu[2]) / hel_dist_m * 1000.0)
        dist_c = float(np.linalg.norm(cent - aim_enu) / hel_dist_m * 1000.0)

        east_k = float((cont[0] - aim_enu[0]) / hel_dist_m * 1000.0)
        up_k = float((cont[2] - aim_enu[2]) / hel_dist_m * 1000.0)
        dist_k = float(np.linalg.norm(cont - aim_enu) / hel_dist_m * 1000.0)

        records.append({
            "sample_id": s["sample_id"], "sun_azimuth_deg": s["sun_azimuth_deg"],
            "sun_elevation_deg": s["sun_elevation_deg"],
            "centroid_aim_error_mrad": dist_c, "centroid_east_offset_mrad": east_c,
            "centroid_up_offset_mrad": up_c,
            "contour_aim_error_mrad": dist_k, "contour_east_offset_mrad": east_k,
            "contour_up_offset_mrad": up_k,
        })
        print(f"[{i + 1}/{len(samples)}] {s['sample_id']}  az={s['sun_azimuth_deg']:6.1f} "
              f"el={s['sun_elevation_deg']:5.1f}  centroid_dist={dist_c:.4f}  contour_dist={dist_k:.4f}")

    out_dir = args.output_dir or (_src.parents[0] / "outputs" / "new_mapping_function" / "centroid_scatter" / hid)
    out_dir.mkdir(parents=True, exist_ok=True)

    cen_dist = np.array([r["centroid_aim_error_mrad"] for r in records])
    cen_east = np.array([r["centroid_east_offset_mrad"] for r in records])
    cen_up = np.array([r["centroid_up_offset_mrad"] for r in records])
    con_dist = np.array([r["contour_aim_error_mrad"] for r in records])
    con_east = np.array([r["contour_east_offset_mrad"] for r in records])
    con_up = np.array([r["contour_up_offset_mrad"] for r in records])
    az = np.array([r["sun_azimuth_deg"] for r in records])

    (out_dir / "contour_scatter.json").write_text(json.dumps({
        "heliostat_id": hid,
        "surface": f"real deflectometry (scenarios/one_heliostat_scenarios/{hid}/scenario.h5)",
        "hel_dist_m": hel_dist_m, "surface_points_per_facet": args.surface_points,
        "rays_per_surface_point": args.rays, "sunshape_std_mrad": sunshape_std_mrad,
        "contour_extractor": {"tau": extractor.tau, "eta": extractor.eta,
                               "smoothing_rounds": extractor.smoothing_rounds},
        "records": records,
        "summary": {
            "centroid_dist_mean_mrad": float(cen_dist.mean()), "centroid_dist_max_mrad": float(cen_dist.max()),
            "contour_dist_mean_mrad": float(con_dist.mean()), "contour_dist_max_mrad": float(con_dist.max()),
        },
    }, indent=2))

    # ---------------------------------------------------------------- overlay scatter
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.6, 7.8))
    lim = float(np.max(np.abs(np.concatenate([cen_east, cen_up, con_east, con_up]))) * 1.3)

    for xe, ye, xk, yk in zip(cen_east, cen_up, con_east, con_up):
        ax.plot([xe, xk], [ye, yk], color="0.75", lw=0.6, zorder=1)

    ax.scatter(cen_east, cen_up, c=az, cmap="viridis", s=34, marker="o", edgecolor="k",
               linewidths=0.4, zorder=3, label="whole-image centroid")
    sc = ax.scatter(con_east, con_up, c=az, cmap="viridis", s=34, marker="^", edgecolor="k",
                     linewidths=0.4, zorder=3, label="upper-contour centroid")

    ax.axhline(0, color="0.6", lw=0.8, zorder=1)
    ax.axvline(0, color="0.6", lw=0.8, zorder=1)
    ax.scatter([0], [0], marker="+", s=220, color="black", linewidths=2.0, zorder=5, label="true aim point (0, 0)")
    ax.scatter([cen_east.mean()], [cen_up.mean()], marker="D", s=110, color="red", edgecolor="k",
               linewidths=1.0, zorder=4, label=f"mean centroid ({cen_east.mean():+.3f}, {cen_up.mean():+.3f})")
    ax.scatter([con_east.mean()], [con_up.mean()], marker="D", s=110, color="orange", edgecolor="k",
               linewidths=1.0, zorder=4, label=f"mean contour ({con_east.mean():+.3f}, {con_up.mean():+.3f})")

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("east offset [mrad]  (west <- 0 -> east)")
    ax.set_ylabel("up offset [mrad]  (down <- 0 -> up)")
    ax.set_title(f"Centroid vs. upper-contour position relative to true aim ({len(records)} sun positions)")
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.9)
    fig.colorbar(sc, ax=ax, label="sun azimuth [deg]", fraction=0.046, pad=0.04)
    ax.grid(alpha=0.25)
    cm_per_0p1_mrad = 0.1e-3 * hel_dist_m * 100.0
    ax.annotate(
        f"dist from origin -- centroid: mean {cen_dist.mean():.4f}, max {cen_dist.max():.4f} mrad | "
        f"contour: mean {con_dist.mean():.4f}, max {con_dist.max():.4f} mrad\n"
        f"0.1 mrad ~ {cm_per_0p1_mrad:.2f} cm at the target (heliostat-to-target distance {hel_dist_m:.0f} m)",
        xy=(0.02, -0.11), xycoords="axes fraction", ha="left", va="top", fontsize=9, color="#555555",
    )
    fig.suptitle(f"{hid}: does the upper-contour centroid scatter differently than the raw centroid? (no blocking)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    scatter_path = out_dir / "contour_scatter.png"
    fig.savefig(scatter_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {scatter_path}")

    # ---------------------------------------------------------------- flux examples (contour markers)
    most_east = max(records, key=lambda r: r["contour_east_offset_mrad"])
    most_west = min(records, key=lambda r: r["contour_east_offset_mrad"])
    scenario.set_number_of_rays(args.flux_rays)
    apply_sunshape(scenario, args.flux_rays, sunshape_std_mrad, device)
    width, height = target_plate_dimensions(scenario, target_index)
    sample_lookup = {s["sample_id"]: s for s in samples}

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    for ax, rec, title in ((axes[0], most_east, "furthest EAST (contour)"),
                           (axes[1], most_west, "furthest WEST (contour)")):
        s = sample_lookup[rec["sample_id"]]
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
        flux, centroid_enu, contour_enu, bitmap_res = _trace(
            scenario, hg, hel_idx, sun, target_index, aim_point, device, extractor
        )
        dist_k = float(np.linalg.norm(contour_enu - aim_enu) / hel_dist_m * 1000.0)
        aim_xy = _enu_to_plate_meters(aim_enu, aim_enu, width, height)
        centroid_xy = _enu_to_plate_meters(centroid_enu, aim_enu, width, height)
        contour_xy = _enu_to_plate_meters(contour_enu, aim_enu, width, height)

        ax.imshow(flux, cmap="inferno", origin="upper", extent=[0, width, 0, height])
        ax.scatter(*aim_xy, marker="+", s=90, color="#00BFFF", linewidths=1.5, zorder=5, label="true aim point")
        ax.scatter(*centroid_xy, marker="x", s=55, color="#FF1493", linewidths=1.5, zorder=5, label="whole-image centroid")
        ax.scatter(*contour_xy, marker="^", s=55, color="#FFD400", edgecolor="k", linewidths=0.6, zorder=5,
                   label="upper-contour centroid")
        ax.set_title(f"{rec['sample_id']}  az={s['sun_azimuth_deg']:.1f} deg  el={s['sun_elevation_deg']:.1f} deg\n"
                     f"{title}: {dist_k:.4f} mrad", fontsize=11)
        ax.set_xlabel("east [m] (from target's left edge)")
        ax.set_ylabel("up [m] (from target's bottom edge)")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

    fig.suptitle(f"{hid}: two most extreme samples from the upper-contour centroid-scatter sweep",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    flux_path = out_dir / "contour_flux_examples.png"
    fig.savefig(flux_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {flux_path}")


if __name__ == "__main__":
    main()
