"""How much does BE25's flux centroid scatter around the TRUE aim point?

No blocking involved. This is the baseline the supervisor's notes ask for
first: "how much the centroid is scattering around the reflection axis" --
a question about the mirror and the kinematics alone, before any occlusion
is added. If kinematics are exactly known (no injected error) and BE25 is
commanded to aim at a fixed, known point, a perfectly flat mirror would put
the flux centroid exactly there (up to sunshape blur, which is symmetric and
centroid-neutral). BE25's real DEFLECTOMETRY-fitted surface is not flat, so
its centroid can land somewhere else, and that gap can change from one sun
position to the next. This script measures exactly that gap, across the same
99 real TRAIN sun positions used in the blocking-ceiling sweep, with BE25's
real mirror surface (scenarios/neighbourhoods/BE25/scenario.h5 -- NOT the
full-field scenario used for the blocking ceiling sweep, whose BE25 surface
is idealized/flat; see blocking_ceiling.json for that scenario's provenance).

Two things reported per sample:
  aim_error_mrad  -- distance from the commanded aim point to the flux
                     centroid, i.e. the "centroid vs. true reflection axis"
                     gap the supervisor's notes ask about.
  mc_noise_mrad   -- repeat the same trace with a different random seed and
                     re-measure the centroid, to check the ray-count is high
                     enough that this Monte Carlo sampling noise is small
                     relative to the physical (mirror-shape) signal above.

Usage
-----
    python be25_centroid_scatter_no_blocking.py
    python be25_centroid_scatter_no_blocking.py --surface-points 50 --rays 50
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
from artist.scene.sun import Sun  # noqa: E402
from artist.util import set_logger_config  # noqa: E402

from blocking_utils import one_hot_mask  # noqa: E402
from heliostat_context import load_neighbourhood_scenario  # noqa: E402
from validate_blocking_flux import load_train_sun_positions  # noqa: E402
from utils.synth_data import apply_perturbations  # noqa: E402

log = logging.getLogger(__name__)

TARGET_NAME = "solar_tower_juelich_lower"
ARTIST_DEFAULT_SUNSHAPE_STD_MRAD = 2.09

# Known synthetic-dataset perturbation files for heliostats already used
# elsewhere in this project's Stage-0 pipeline (see synth_data.py), so
# "use the real kinematic error this heliostat's synthetic dataset was
# generated with" doesn't require re-sampling a fresh one.
KNOWN_PERTURBATION_DATASETS = {
    "BA72": _here.parents[2] / "datasets" / "synthetic" / "ba72_occlusion" / "perturbations.json",
    "BE25": _here.parents[2] / "datasets" / "synthetic" / "be25_receiver_occlusion" / "perturbations.json",
}


def load_stored_perturbation(path: pathlib.Path, heliostat_id: str, n_hel: int, hel_idx: int,
                              device: torch.device) -> dict:
    """Build a full [n_hel, ...] perturbation dict (zeros except at hel_idx) from a
    stored per-heliostat synthetic-dataset perturbations.json entry, ready for
    `synth_data.apply_perturbations`.
    """
    data = json.loads(path.read_text())
    if heliostat_id not in data:
        raise KeyError(f"{heliostat_id} not found in {path}")
    spec = data[heliostat_id]
    shapes = {
        "rotation": 4, "actuator_angle": 2, "actuator_stroke": 2,
        "actuator_offset": 2, "translation": 9, "base_position": 3,
    }
    key_map = {
        "rotation": "rotation_rad", "actuator_angle": "actuator_angle_rad",
        "actuator_stroke": "actuator_stroke_m", "actuator_offset": "actuator_offset_m",
        "translation": "translation_m", "base_position": "base_position_m",
    }
    out = {}
    for key, width in shapes.items():
        full = torch.zeros(n_hel, width, device=device)
        full[hel_idx] = torch.tensor(spec[key_map[key]], dtype=torch.float32, device=device)
        out[key] = full
    return out


def calibrated_sunshape_std_mrad(heliostat_id: str) -> float | None:
    """Look up this heliostat's real-data-calibrated sunshape std, if it exists.

    Reads the bbox-crossing median from `sunshape_ideal_aim_calibration_generic.py`'s
    output (the convention already established project-wide, see
    feedback_realdata_flux_plots_calibrated_sunshape.md: "always override the
    default 2.09 mrad sunshape with the heliostat's calibrated value"). Returns
    None if no calibration has been run for this heliostat yet.
    """
    path = (
        _here.parents[2] / "outputs" / "new_mapping_function"
        / f"{heliostat_id.lower()}_real_data" / "sunshape_ideal_aim_calibration"
        / "ideal_aim_calibration_results.json"
    )
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    crossings = [
        r["crossing_std_bbox_mrad"] for r in data["results"] if r["crossing_std_bbox_mrad"] is not None
    ]
    if not crossings:
        return None
    return float(np.median(crossings))


def apply_sunshape(scenario, n_rays: int, std_mrad: float, device: torch.device) -> None:
    cov = (std_mrad / 1000.0) ** 2
    scenario.light_sources.light_source_list[0] = Sun(
        number_of_rays=n_rays,
        distribution_parameters={"distribution_type": "normal", "mean": 0.0, "covariance": cov},
        device=device,
    )


def _trace_centroid(scenario, hg, hel_idx, sun, target_index, aim_point, device, seed):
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
        flux, _, _, _ = ray_tracer.trace_rays(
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
    reachable = bool(flux.sum().item() > 0.0)
    return cent[:3].cpu().numpy(), reachable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heliostat-id", default="BE25")
    parser.add_argument("--surface-points", type=int, default=50)
    parser.add_argument("--rays", type=int, default=50)
    parser.add_argument("--sunshape-std-mrad", type=float, default=None,
                         help="Override the auto-looked-up calibrated sunshape std (mrad).")
    parser.add_argument("--perturbation-json", type=pathlib.Path, default=None,
                         help="Synthetic-dataset perturbations.json to apply (kinematic error). "
                              "Defaults to KNOWN_PERTURBATION_DATASETS[heliostat_id] if available. "
                              "Pass --no-perturbation to force ideal/nominal kinematics instead.")
    parser.add_argument("--no-perturbation", action="store_true",
                         help="Force ideal/nominal kinematics even if a known perturbation dataset exists.")
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()
    HELIOSTAT_ID = args.heliostat_id

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    device = torch.device("cpu")
    scenario = load_neighbourhood_scenario(
        HELIOSTAT_ID, "real", device, surface_points_per_facet=args.surface_points
    )
    scenario.set_number_of_rays(args.rays)

    sunshape_std_mrad = args.sunshape_std_mrad or calibrated_sunshape_std_mrad(HELIOSTAT_ID)
    if sunshape_std_mrad is None:
        log.warning(
            f"No calibrated sunshape found for {HELIOSTAT_ID}; using ARTIST's default "
            f"{ARTIST_DEFAULT_SUNSHAPE_STD_MRAD} mrad. Run sunshape_ideal_aim_calibration_generic.py "
            f"{HELIOSTAT_ID} first to calibrate it against real data."
        )
        sunshape_std_mrad = ARTIST_DEFAULT_SUNSHAPE_STD_MRAD
    apply_sunshape(scenario, args.rays, sunshape_std_mrad, device)
    log.info(f"sunshape std: {sunshape_std_mrad:.3f} mrad (ARTIST default is {ARTIST_DEFAULT_SUNSHAPE_STD_MRAD})")

    hg = scenario.heliostat_field.heliostat_groups[0]
    hel_idx = hg.names.index(HELIOSTAT_ID)

    perturbation_path = None if args.no_perturbation else (
        args.perturbation_json or KNOWN_PERTURBATION_DATASETS.get(HELIOSTAT_ID)
    )
    perturbation_applied = False
    if perturbation_path is not None:
        pert = load_stored_perturbation(perturbation_path, HELIOSTAT_ID, hg.number_of_heliostats, hel_idx, device)
        apply_perturbations(hg.kinematics, pert, device)
        perturbation_applied = True
        log.info(f"Applied kinematic perturbation from {perturbation_path}")
    else:
        log.info(f"No perturbation applied for {HELIOSTAT_ID}; ideal/nominal kinematics")
    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    aim_point = scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=torch.tensor([target_index], device=device), device=device
    )[0]
    hel_dist_m = float(np.linalg.norm(
        (aim_point[:3] - hg.positions[hel_idx, :3]).detach().cpu().numpy()
    ))
    log.info(f"{HELIOSTAT_ID}: row {hel_idx}, target '{TARGET_NAME}' idx {target_index}, hel_dist_m={hel_dist_m:.2f}")

    samples = load_train_sun_positions()
    log.info(f"{len(samples)} sun samples, surface_points/facet={args.surface_points}, rays={args.rays}")

    aim_enu = aim_point[:3].detach().cpu().numpy()
    records = []
    n_unreachable = 0
    for i, s in enumerate(samples):
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
        centroid_a, reachable_a = _trace_centroid(scenario, hg, hel_idx, sun, target_index, aim_point, device, seed=7)
        centroid_b, reachable_b = _trace_centroid(scenario, hg, hel_idx, sun, target_index, aim_point, device, seed=13)

        if not (reachable_a and reachable_b):
            # BA72-style actuator failure: "No valid motor position combination"
            # for this sun position, flux sum is exactly 0 and the reported
            # centroid is a degenerate artifact (pixel origin), not a real
            # physical signal. Exclude rather than let it dominate the mean/std.
            n_unreachable += 1
            print(f"[{i + 1}/{len(samples)}] {s['sample_id']}  az={s['sun_azimuth_deg']:6.1f} el={s['sun_elevation_deg']:5.1f}  "
                  f"UNREACHABLE (no valid motor position) -- excluded")
            continue

        aim_error_mrad = float(np.linalg.norm(centroid_a - aim_enu) / hel_dist_m * 1000.0)
        mc_noise_mrad = float(np.linalg.norm(centroid_a - centroid_b) / hel_dist_m * 1000.0)
        # Signed offsets in ENU: index 0 = East (+) / West (-), index 2 = Up (+) / Down (-).
        east_offset_mrad = float((centroid_a[0] - aim_enu[0]) / hel_dist_m * 1000.0)
        up_offset_mrad = float((centroid_a[2] - aim_enu[2]) / hel_dist_m * 1000.0)

        records.append({
            "sample_id": s["sample_id"],
            "sun_azimuth_deg": s["sun_azimuth_deg"],
            "sun_elevation_deg": s["sun_elevation_deg"],
            "aim_error_mrad": aim_error_mrad,
            "mc_noise_mrad": mc_noise_mrad,
            "east_offset_mrad": east_offset_mrad,
            "up_offset_mrad": up_offset_mrad,
        })
        print(
            f"[{i + 1}/{len(samples)}] {s['sample_id']}  az={s['sun_azimuth_deg']:6.1f} el={s['sun_elevation_deg']:5.1f}  "
            f"aim_error={aim_error_mrad:.4f} mrad  east={east_offset_mrad:+.4f}  up={up_offset_mrad:+.4f}  "
            f"mc_noise={mc_noise_mrad:.5f} mrad"
        )
    if n_unreachable:
        log.warning(f"{n_unreachable}/{len(samples)} sun positions unreachable for {HELIOSTAT_ID}, excluded")

    out_dir = args.output_dir or (
        _src.parents[0] / "outputs" / "new_mapping_function" / "centroid_scatter" / HELIOSTAT_ID
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    aim_err = np.array([r["aim_error_mrad"] for r in records])
    mc_noise = np.array([r["mc_noise_mrad"] for r in records])
    east_off = np.array([r["east_offset_mrad"] for r in records])
    up_off = np.array([r["up_offset_mrad"] for r in records])

    summary = {
        "heliostat_id": HELIOSTAT_ID,
        "surface": f"real deflectometry (scenarios/neighbourhoods/{HELIOSTAT_ID}/scenario.h5)",
        "hel_dist_m": hel_dist_m,
        "surface_points_per_facet": args.surface_points,
        "rays_per_surface_point": args.rays,
        "sunshape_std_mrad": sunshape_std_mrad,
        "perturbation_applied": perturbation_applied,
        "perturbation_json": str(perturbation_path) if perturbation_path else None,
        "n_unreachable_excluded": n_unreachable,
        "records": records,
        "summary": {
            "aim_error_mean_mrad": float(aim_err.mean()),
            "aim_error_std_mrad": float(aim_err.std()),
            "aim_error_min_mrad": float(aim_err.min()),
            "aim_error_max_mrad": float(aim_err.max()),
            "aim_error_median_mrad": float(np.median(aim_err)),
            "mc_noise_mean_mrad": float(mc_noise.mean()),
            "mc_noise_max_mrad": float(mc_noise.max()),
            "signal_to_noise_ratio": float(aim_err.mean() / max(mc_noise.mean(), 1e-12)),
            "east_offset_mean_mrad": float(east_off.mean()),
            "up_offset_mean_mrad": float(up_off.mean()),
        },
    }
    (out_dir / "centroid_scatter.json").write_text(json.dumps(summary, indent=2))

    # ---------------------------------------------------------------- plot
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    az = np.array([r["sun_azimuth_deg"] for r in records])
    order = np.argsort(az)

    # Single panel: where does the centroid land, per sample, if the point
    # where the mirror's ideal normal reflection intersects the target (the
    # commanded aim point) is treated as the origin (0, 0)?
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

    pert_note = "kinematic perturbation applied" if perturbation_applied else "ideal/nominal kinematics"
    fig.suptitle(
        f"{HELIOSTAT_ID}: how much does the centroid scatter around the true reflection axis? "
        f"(no blocking, {pert_note})",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    plot_path = out_dir / "centroid_scatter.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\nPerturbation: {'applied from ' + str(perturbation_path) if perturbation_applied else 'none (ideal/nominal kinematics)'}")
    print(f"Centroid-to-true-aim gap: mean {aim_err.mean():.4f} mrad, std {aim_err.std():.4f} mrad, "
          f"median {np.median(aim_err):.4f} mrad, max {aim_err.max():.4f} mrad")
    print(f"Mean direction: east {east_off.mean():+.4f} mrad ({'east' if east_off.mean() > 0 else 'west'}), "
          f"up {up_off.mean():+.4f} mrad ({'up' if up_off.mean() > 0 else 'down'})")
    print(f"Monte Carlo noise floor: mean {mc_noise.mean():.5f} mrad, max {mc_noise.max():.5f} mrad "
          f"(signal/noise = {summary['summary']['signal_to_noise_ratio']:.1f}x)")
    print(f"Wrote {plot_path}")
    print(f"Wrote {out_dir / 'centroid_scatter.json'}")


if __name__ == "__main__":
    main()
