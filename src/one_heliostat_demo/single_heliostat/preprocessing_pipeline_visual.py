"""
Visual walkthrough of the preprocessing sensitivity check, for one sample.

Shows the actual images at each step, side by side:
  1. Raw 25x25-mesh flux (the speckled, standard-fidelity training image)
  2. The same image after light blur (sigma=1.25) + normalize (current pipeline)
  3. The same image after the contour loss's denoise step + normalize (the
     "fancy" preprocessing being considered)
  4. The 100x100-mesh reference image (normalize only, already smooth)
  5. The REAL measured flux for this exact same sample (same sun position,
     same incident ray direction) — the actual thing the simulation is
     trying to approximate.

A red cross marks the intensity-weighted centroid on every panel, so the
"does preprocessing move the centroid" question from
preprocessing_sensitivity_check.py is visible directly on the images, not
just as a number.

Usage
-----
  python preprocessing_pipeline_visual.py [--heliostat-id AD39] [--sample-index 0]
"""

import argparse
import logging
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent   # single_heliostat/
_src  = _here.parent.parent                         # src/
sys.path.insert(0, str(_src))
sys.path.insert(0, str(_here))

from artist.scenario.scenario import Scenario
from artist.scene.sun import Sun
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from artist.util import constants as _const, get_device, set_logger_config
from artist.util import setup_distributed_environment
from artist.flux import get_center_of_mass
from artist.io.paint_calibration_parser import PaintCalibrationDataParser

from utils.evaluation import build_heliostat_data_mapping

import preprocessing_sensitivity_check as psc

log = logging.getLogger(__name__)

_CALIB_STD_CANDIDATES_MRAD = (2.09, 3.0, 4.0, 5.0, 6.0, 8.0)
_CALIB_RAYS = 50


def _to_display(flux: torch.Tensor) -> np.ndarray:
    """[1,H,W] or [H,W] tensor -> H,W numpy array normalized to [0,1] for imshow."""
    x = flux.squeeze()
    x = x / (x.max() + 1e-8)
    return x.detach().cpu().numpy()


def _centroid_pixel(flux: torch.Tensor, device) -> tuple[float, float]:
    """Intensity-weighted centroid in (col, row) pixel coordinates, for plotting."""
    bitmap_coords = get_center_of_mass(bitmaps=flux, device=device)  # (e_px, u_px)
    e_px, u_px = bitmap_coords[0, 0].item(), bitmap_coords[0, 1].item()
    return e_px, u_px


def _flux_variance_trace(flux_2d: np.ndarray) -> float | None:
    """Sum of the row- and column-variance of the intensity distribution.

    A scale-free measure of "how spread out" the flux is, used to fit the
    sunshape width without depending on any intensity threshold.
    """
    fsum = flux_2d.sum()
    if fsum < 1e-12:
        return None
    h, w = flux_2d.shape
    cols = np.arange(w, dtype=np.float64).reshape(1, -1)
    rows = np.arange(h, dtype=np.float64).reshape(-1, 1)
    col_bar = (flux_2d * cols).sum() / fsum
    row_bar = (flux_2d * rows).sum() / fsum
    var_x = (flux_2d * (cols - col_bar) ** 2).sum() / fsum
    var_y = (flux_2d * (rows - row_bar) ** 2).sum() / fsum
    return float(var_x + var_y)


def _set_sunshape(scenario, n_rays: int, std_mrad: float, device) -> None:
    """Replace the scenario's sunshape with an isotropic normal of the given std."""
    cov = (std_mrad / 1000.0) ** 2
    scenario.light_sources.light_source_list[0] = Sun(
        number_of_rays=n_rays,
        distribution_parameters={"distribution_type": "normal", "mean": 0.0, "covariance": cov},
        device=device,
    )


def _calibrate_sunshape_std(
    real_flux: torch.Tensor,
    scenario,
    heliostat_group,
    incident_ray: torch.Tensor,
    real_centroid_enu: torch.Tensor,
    target_mask: torch.Tensor,
    device,
) -> float:
    """Fit the sunshape std that reproduces this sample's REAL spot spread.

    Aims exactly at the real measured centroid (ideal aim), so the fit is not
    confounded by any pointing/kinematic error -- only sunshape width and the
    real mirror surface determine the predicted spot shape. Same method as
    ad39_sunshape_ideal_aim_calibration.py, scoped to one sample.
    """
    active_mask = torch.tensor([1], device=device, dtype=torch.long)
    var_measured = _flux_variance_trace(real_flux.squeeze().float().cpu().numpy())

    variances = []
    for std_mrad in _CALIB_STD_CANDIDATES_MRAD:
        _set_sunshape(scenario, _CALIB_RAYS, std_mrad, device)
        scenario.set_number_of_rays(_CALIB_RAYS)
        with torch.no_grad():
            heliostat_group.activate_heliostats(active_heliostats_mask=active_mask, device=device)
            heliostat_group.align_surfaces_with_incident_ray_directions(
                aim_points=real_centroid_enu, incident_ray_directions=incident_ray,
                active_heliostats_mask=active_mask, device=device,
            )
            ray_tracer = HeliostatRayTracer(
                scenario=scenario, heliostat_group=heliostat_group, blocking_active=False,
                world_size=1, rank=0, batch_size=1, random_seed=7,
            )
            flux, _, _, _ = ray_tracer.trace_rays(
                incident_ray_directions=incident_ray, active_heliostats_mask=active_mask,
                target_area_indices=target_mask, device=device,
            )
        variances.append(_flux_variance_trace(flux[0].float().cpu().numpy()))

    std_arr = np.array(_CALIB_STD_CANDIDATES_MRAD)
    x_design = std_arr**2
    variances = np.array(variances, dtype=np.float64)
    A = np.vstack([np.ones_like(x_design), x_design]).T
    (a_fit, k_fit), *_ = np.linalg.lstsq(A, variances, rcond=None)

    if k_fit <= 0 or var_measured is None or var_measured < a_fit:
        log.warning("Sunshape fit degenerate, falling back to ARTIST default (2.09 mrad).")
        return 2.09
    return float(np.sqrt((var_measured - a_fit) / k_fit))


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize the preprocessing pipeline on one sample.")
    parser.add_argument("--heliostat-id", default="AD39")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--ref-surface-points", type=int, default=100)
    parser.add_argument("--ref-rays", type=int, default=10)
    parser.add_argument("--test-surface-points", type=int, default=None)
    parser.add_argument("--test-rays", type=int, default=None)
    parser.add_argument("--light-blur-sigma", type=float, default=1.25)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()

    import config as cfg  # noqa: PLC0415

    heliostat_id = args.heliostat_id
    test_surface_points = args.test_surface_points or cfg.SURFACE_POINTS_PER_FACET
    test_rays = args.test_rays or cfg.TRAIN_RAYS
    output_dir = args.output_dir or (
        cfg.BASE_DIR / "outputs" / "new_mapping_function" / "preprocessing_sensitivity_check" / heliostat_id
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)

    scenario_path = pathlib.Path(cfg.SCENARIO_PATH_TEMPLATE.format(heliostat_id=heliostat_id))
    n_groups = Scenario.get_number_of_heliostat_groups_from_hdf5(scenario_path)
    device = get_device()

    with setup_distributed_environment(number_of_heliostat_groups=n_groups, device=device) as ddp:
        device = ddp[_const.device]

        log.info(f"Loading REFERENCE scenario ({args.ref_surface_points}x{args.ref_surface_points} pts/facet)")
        ref_scenario = psc._load_scenario(scenario_path, args.ref_surface_points, device)
        log.info(f"Loading TEST scenario ({test_surface_points}x{test_surface_points} pts/facet)")
        test_scenario = psc._load_scenario(scenario_path, test_surface_points, device)

        heliostat_group = ref_scenario.heliostat_field.heliostat_groups[0]

        mapping = build_heliostat_data_mapping(
            benchmark_csv=cfg.BENCHMARK_CSV,
            calibration_properties_dir=cfg.CALIBRATION_DIR,
            flux_image_dir=cfg.REAL_FLUX_DIR,
            split="train",
        )
        hel_mapping = [(hid, cal, flx) for hid, cal, flx in mapping if hid == heliostat_id]
        if not hel_mapping:
            raise RuntimeError(f"{heliostat_id} not found in train split of {cfg.BENCHMARK_CSV}")

        paint_parser = PaintCalibrationDataParser()
        measured_flux, real_centroid_enu, incident_rays, _, _, target_mask = (
            paint_parser.parse_data_for_reconstruction(
                heliostat_data_mapping=hel_mapping,
                heliostat_group=heliostat_group,
                scenario=ref_scenario,
                device=device,
            )
        )
        i = args.sample_index
        # measured_flux[i] is the REAL measurement this same sample's incident ray
        # direction was extracted from — same sun position, not just a similar one.
        real_flux = measured_flux[i : i + 1]
        real_centroid_i = real_centroid_enu[i : i + 1]
        incident_rays = incident_rays[i : i + 1]
        target_mask = target_mask[i : i + 1]
        log.info(f"Using sample #{i} for {heliostat_id}")

        log.info("Calibrating sunshape width to match this sample's real measured spot size ...")
        calibrated_std_mrad = _calibrate_sunshape_std(
            real_flux, test_scenario, test_scenario.heliostat_field.heliostat_groups[0],
            incident_rays, real_centroid_i, target_mask, device,
        )
        print(f"Calibrated sunshape std: {calibrated_std_mrad:.3f} mrad (ARTIST default is 2.09 mrad)")
        _set_sunshape(ref_scenario, args.ref_rays, calibrated_std_mrad, device)
        _set_sunshape(test_scenario, test_rays, calibrated_std_mrad, device)

        log.info("Rendering reference (high-fidelity) flux ...")
        flux_ref, _ = psc._render(ref_scenario, args.ref_rays, incident_rays, target_mask, device)
        log.info("Rendering test (standard-fidelity) flux ...")
        flux_test, _ = psc._render(test_scenario, test_rays, incident_rays, target_mask, device)

        flux_raw_disp = _to_display(flux_test)
        raw_c = _centroid_pixel(flux_test, device)
        raw_enu = psc._centroid_enu(flux_test, test_scenario, target_mask, device)

        flux_light = psc._light_blur_normalize(flux_test, args.light_blur_sigma, device)
        light_disp = _to_display(flux_light)
        light_c = _centroid_pixel(flux_light, device)
        light_enu = psc._centroid_enu(flux_light, test_scenario, target_mask, device)

        extractor = psc.ContourExtractor(
            tau=cfg.CONTOUR_TAU,
            eta=cfg.CONTOUR_ETA,
            smoothing_rounds=cfg.CONTOUR_SMOOTHING_ROUNDS,
            gaussian_sigma=cfg.CONTOUR_GAUSS_SIGMA,
            gaussian_kernel_size=cfg.CONTOUR_GAUSS_KSIZE,
        ).to(device)
        flux_fancy = psc._fancy_denoise_normalize(flux_test, extractor)
        fancy_disp = _to_display(flux_fancy)
        fancy_c = _centroid_pixel(flux_fancy, device)
        fancy_enu = psc._centroid_enu(flux_fancy, test_scenario, target_mask, device)

        ref_normalized = flux_ref / (flux_ref.amax(dim=(-2, -1), keepdim=True) + 1e-8)
        ref_disp = _to_display(ref_normalized)
        ref_c = _centroid_pixel(ref_normalized, device)
        ref_enu = psc._centroid_enu(ref_normalized, ref_scenario, target_mask, device)

        real_disp = _to_display(real_flux)
        real_c = _centroid_pixel(real_flux.float(), device)
        real_enu = psc._centroid_enu(real_flux.float(), ref_scenario, target_mask, device)

        # Heliostat-to-target range, for the metres -> mrad conversion.
        hel_pos = heliostat_group.positions[0, :3].float()
        aim_point = ref_scenario.solar_tower.get_centers_of_target_areas(target_mask, device=device)
        range_m = torch.norm(aim_point[:, :3] - hel_pos, dim=-1).item()

    def _dist_mrad_cm(a_enu: torch.Tensor, b_enu: torch.Tensor) -> tuple[float, float]:
        d_m = torch.norm(a_enu[:, :3] - b_enu[:, :3], dim=-1).item()
        return (d_m / range_m) * 1000.0, d_m * 100.0

    def _xlabel(enu: torch.Tensor) -> str:
        m_ref, cm_ref = _dist_mrad_cm(enu, ref_enu)
        return f"to reference: {m_ref:.4f} mrad / {cm_ref:.2f} cm"

    # -- Plot -------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
    })

    panels = [
        (flux_raw_disp, raw_c, f"Raw ({test_surface_points}x{test_surface_points}, {test_rays} rays)", _xlabel(raw_enu)),
        (light_disp, light_c, "Light blur + normalize", _xlabel(light_enu)),
        (fancy_disp, fancy_c, "Contour denoise + normalize", _xlabel(fancy_enu)),
        (
            ref_disp, ref_c,
            f"Reference ({args.ref_surface_points}x{args.ref_surface_points}, {args.ref_rays} rays)",
            _xlabel(ref_enu),
        ),
        (real_disp, real_c, "Real measurement\n(same sun position)", _xlabel(real_enu)),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(18.5, 5.0))
    for ax, (img, (cx, cy), title, xlabel) in zip(axes, panels):
        ax.imshow(img, cmap="inferno", vmin=0.0, vmax=1.0, origin="upper")
        ax.plot(cx, cy, marker="+", markersize=16, markeredgewidth=2.2, color="#4dd0e1")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"{heliostat_id}, sample #{args.sample_index}: how each preprocessing choice reshapes the image\n"
        f"sunshape calibrated to this sample's real spot size: {calibrated_std_mrad:.2f} mrad "
        f"(ARTIST default: 2.09 mrad)",
        fontsize=13.5, fontweight="bold", y=1.08,
    )
    fig.text(0.5, -0.05, "cyan cross = intensity-weighted centroid", ha="center", fontsize=10, color="#555555")
    fig.tight_layout()
    plot_path = output_dir / f"pipeline_visual_sample{args.sample_index}.png"
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    for _, _, title, xlabel in panels:
        print(f"--- {title.replace(chr(10), ' ')} ---")
        print(xlabel.replace("\n", " | "))

    log.info(f"Wrote {plot_path}")
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
