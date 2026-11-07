"""
Preprocessing sensitivity check: does the contour loss's "fancy" denoise step
move the centroid, compared to the current light-blur preprocessing?

Question
--------
The training images are grainy (low ray count / coarse mesh -> Monte Carlo
speckle). Real measured flux looks smooth. The contour loss's ContourExtractor
denoises the predicted flux (normalize -> q rounds of up/down interpolation +
Gaussian blur -> re-normalize) before doing anything contour-specific. This
script checks, with NO contour extraction involved at all, whether swapping
that denoise step in for the current light Gaussian blur changes where the
intensity-weighted centroid ends up.

Method
------
For the same real incident-ray geometry (same heliostat, same true kinematics,
aimed at the receiver centre -- no perturbation, so mesh resolution is the
only thing that changes the rendered image):

  1. Render a HIGH-fidelity reference image (fine mesh, e.g. 100x100 surface
     points per facet) and take its centroid directly (already smooth, no
     preprocessing needed beyond normalize).
  2. Render the STANDARD low-fidelity image (whatever mesh/ray count is
     actually used for training) and take its centroid two ways:
       (a) current light Gaussian blur (sigma=1.25) + normalize
       (b) the contour loss's denoise stage (ContourExtractor._normalize ->
           _denoise -> _normalize), stopped there -- no threshold, erosion,
           or Sobel step, so this is purely the image-cleanup half of the
           pipeline, not the contour extraction itself.
  3. Compare (a) and (b) to the reference centroid, in both metres (ENU
     distance on the target plane) and mrad (divided by heliostat-to-target
     range), across many real sun-position samples.

Usage
-----
  python preprocessing_sensitivity_check.py [--heliostat-id AC33]
      [--n-samples 30] [--ref-surface-points 100] [--ref-rays 10]
      [--test-surface-points 25] [--test-rays 10] [--output-dir PATH]
"""

import argparse
import logging
import pathlib
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import FuncFormatter


def _plain_decimal_log_axis(ax) -> None:
    """Force plain decimal tick labels (0.001, not 1e-3) on a log-scale y-axis."""
    fmt = FuncFormatter(lambda y, _pos: f"{y:.5f}".rstrip("0").rstrip("."))
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _pos: ""))

_here = pathlib.Path(__file__).resolve().parent   # single_heliostat/
_src  = _here.parent.parent                         # src/
sys.path.insert(0, str(_src))
sys.path.insert(0, str(_here))

from artist.scenario.scenario import Scenario
from artist.util import constants as _const, get_device, set_logger_config
from artist.util import setup_distributed_environment
from artist.flux import get_center_of_mass
from artist.geometry import bitmap_coordinates_to_target_coordinates

from artist_extensions.contour_loss import ContourExtractor
from utils.evaluation import build_heliostat_data_mapping
from utils.synth_data import _forward_pass

from artist.io.paint_calibration_parser import PaintCalibrationDataParser

log = logging.getLogger(__name__)


def _load_scenario(scenario_path: pathlib.Path, surface_points_per_facet: int, device):
    with h5py.File(scenario_path, "r") as fh:
        return Scenario.load_scenario_from_hdf5(
            scenario_file=fh,
            device=device,
            number_of_surface_points_per_facet=torch.tensor(
                [surface_points_per_facet, surface_points_per_facet]
            ),
        )


def _render(scenario, n_rays: int, incident_rays, target_mask, device):
    """Render flux + ENU centroid (from the ray tracer's own bitmap centroid)."""
    heliostat_group = scenario.heliostat_field.heliostat_groups[0]
    active_mask = torch.tensor([incident_rays.shape[0]], device=device, dtype=torch.long)
    base_pos_delta = torch.zeros(1, 3, device=device)

    old_rays = scenario.light_sources.light_source_list[0].number_of_rays
    scenario.set_number_of_rays(n_rays)
    centroids, flux = _forward_pass(
        scenario, heliostat_group, incident_rays, active_mask, target_mask,
        base_pos_delta, device,
    )
    scenario.set_number_of_rays(old_rays)
    return flux, centroids


def _gaussian_kernel(sigma: float, ksize: int, device) -> torch.Tensor:
    ax = torch.arange(ksize, dtype=torch.float32, device=device) - (ksize - 1) / 2
    g1 = torch.exp(-(ax**2) / (2 * sigma**2))
    g1 = g1 / g1.sum()
    return torch.outer(g1, g1).view(1, 1, ksize, ksize)


def _light_blur_normalize(flux: torch.Tensor, sigma: float, device) -> torch.Tensor:
    """Current pipeline: per-image min-max normalize, then a single small Gaussian blur."""
    import torch.nn.functional as F

    x = flux.unsqueeze(1)  # [N,1,H,W]
    mn = x.amin(dim=(-2, -1), keepdim=True)
    mx = x.amax(dim=(-2, -1), keepdim=True)
    x = (x - mn) / (mx - mn + 1e-8)
    ksize = max(3, int(2 * round(3 * sigma) + 1))
    kernel = _gaussian_kernel(sigma, ksize, device)
    x = F.conv2d(x, kernel, padding=ksize // 2)
    return x.squeeze(1)


def _fancy_denoise_normalize(flux: torch.Tensor, extractor: ContourExtractor) -> torch.Tensor:
    """Contour loss's denoise stage only: normalize -> denoise -> re-normalize.

    Stops before the sigmoid threshold / erosion / Sobel steps -- this is
    purely the image-cleanup half of ContourExtractor.forward, not contour
    extraction.
    """
    x = flux.unsqueeze(1)
    x = extractor._normalize(x)
    x = extractor._denoise(x)
    x = extractor._normalize(x)
    return x.squeeze(1)


def _centroid_enu(flux: torch.Tensor, scenario, target_mask, device) -> torch.Tensor:
    heliostat_group = scenario.heliostat_field.heliostat_groups[0]
    ray_tracer_res = scenario.light_sources.light_source_list[0]  # not used, kept for clarity
    bitmap_coords = get_center_of_mass(bitmaps=flux, device=device)
    return bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=bitmap_coords,
        bitmap_resolution=torch.tensor(flux.shape[-2:][::-1], device=device),
        solar_tower=scenario.solar_tower,
        target_area_indices=target_mask,
        device=device,
    )


_COLOR_POINTS   = "#4c72b0"
_COLOR_DIFF     = "#c44e52"
_COLOR_SIGNAL   = "#4c72b0"
_COLOR_DIAGONAL = "#999999"


def _make_presentation_plot(
    dist_light_mrad: np.ndarray,
    dist_fancy_mrad: np.ndarray,
    heliostat_id: str,
    light_blur_sigma: float,
    cfg,
    plot_path: pathlib.Path,
) -> None:
    """Two panels: (A) do the two preprocessing choices agree per sample,
    (B) is any disagreement between them small or large next to the actual
    signal (distance to the high-fidelity reference).
    """
    plt.rcParams.update({
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
    })

    diff_mrad = np.abs(dist_light_mrad - dist_fancy_mrad)
    lo = 0.0
    hi = max(dist_light_mrad.max(), dist_fancy_mrad.max()) * 1.1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    # --- Panel A: agreement scatter -----------------------------------------
    ax1.plot([lo, hi], [lo, hi], "--", color=_COLOR_DIAGONAL, linewidth=1.5, zorder=1)
    ax1.scatter(dist_light_mrad, dist_fancy_mrad, s=55, color=_COLOR_POINTS,
                edgecolor="white", linewidth=0.6, zorder=2)
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_aspect("equal")
    ax1.set_xlabel("light blur + normalize (mrad)")
    ax1.set_ylabel("contour denoise + normalize (mrad)")
    ax1.set_title("Same centroid, either way")
    ax1.text(
        0.05, 0.92, "each point = one sample\non the dashed line = perfect agreement",
        transform=ax1.transAxes, fontsize=9.5, color="#555555", va="top",
    )

    # --- Panel B: is the disagreement even relevant -------------------------
    bars = ["distance to\nreference image", "disagreement between\nthe two methods"]
    means = [np.mean(np.concatenate([dist_light_mrad, dist_fancy_mrad])), np.mean(diff_mrad)]
    colors = [_COLOR_SIGNAL, _COLOR_DIFF]
    ax2.bar(bars, means, color=colors, width=0.55)
    ax2.set_yscale("log")
    _plain_decimal_log_axis(ax2)
    ax2.set_ylabel("mrad (log scale)")
    ax2.set_title("The disagreement is negligible")
    for i, v in enumerate(means):
        ax2.text(i, v * 1.3, f"{v:.5f}", ha="center", fontsize=10)
    ratio = means[0] / means[1] if means[1] > 0 else float("inf")
    ax2.text(
        0.5, 0.02, f"~{ratio:.0f}x smaller",
        transform=ax2.transAxes, ha="center", fontsize=10.5, color=_COLOR_DIFF, fontweight="bold",
    )

    fig.suptitle(
        f"{heliostat_id}: does the contour loss's denoise step move the centroid?",
        fontsize=14, fontweight="bold", y=1.03,
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _stats(x: np.ndarray) -> dict:
    return {"mean": float(np.mean(x)), "median": float(np.median(x)), "std": float(np.std(x))}


def run_for_heliostat(heliostat_id: str, args, cfg, device) -> dict:
    """Render + compare both preprocessing choices for one heliostat.

    Returns a dict with dist_light_mrad, dist_fancy_mrad (both np.ndarray),
    n_samples, test_surface_points, test_rays.
    """
    test_surface_points = args.test_surface_points or cfg.SURFACE_POINTS_PER_FACET
    test_rays = args.test_rays or cfg.TRAIN_RAYS

    scenario_path = pathlib.Path(cfg.SCENARIO_PATH_TEMPLATE.format(heliostat_id=heliostat_id))

    log.info(f"[{heliostat_id}] Loading REFERENCE scenario ({args.ref_surface_points}x{args.ref_surface_points} pts/facet)")
    ref_scenario = _load_scenario(scenario_path, args.ref_surface_points, device)
    log.info(f"[{heliostat_id}] Loading TEST scenario ({test_surface_points}x{test_surface_points} pts/facet)")
    test_scenario = _load_scenario(scenario_path, test_surface_points, device)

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
    _, _, incident_rays, _, _, target_mask = paint_parser.parse_data_for_reconstruction(
        heliostat_data_mapping=hel_mapping,
        heliostat_group=heliostat_group,
        scenario=ref_scenario,
        device=device,
    )
    n_samples = min(args.n_samples, incident_rays.shape[0])
    incident_rays = incident_rays[:n_samples]
    target_mask = target_mask[:n_samples]
    log.info(f"[{heliostat_id}] Using {n_samples} real sun-position samples")

    # Heliostat-to-target range, for the metres -> mrad conversion.
    hel_pos = heliostat_group.positions[0, :3].float()
    aim_points = ref_scenario.solar_tower.get_centers_of_target_areas(target_mask, device=device)
    ranges = torch.norm(aim_points[:, :3] - hel_pos, dim=-1)  # [n_samples]

    log.info(f"[{heliostat_id}] Rendering reference (high-fidelity) flux ...")
    flux_ref, _ = _render(ref_scenario, args.ref_rays, incident_rays, target_mask, device)
    log.info(f"[{heliostat_id}] Rendering test (standard-fidelity) flux ...")
    flux_test, _ = _render(test_scenario, test_rays, incident_rays, target_mask, device)

    # Reference centroid: normalize only, no blur needed (already smooth).
    ref_normalized = flux_ref / (flux_ref.amax(dim=(-2, -1), keepdim=True) + 1e-8)
    centroid_ref = _centroid_enu(ref_normalized, ref_scenario, target_mask, device)

    # Test centroid A: current light blur + normalize.
    flux_light = _light_blur_normalize(flux_test, args.light_blur_sigma, device)
    centroid_light = _centroid_enu(flux_light, test_scenario, target_mask, device)

    # Test centroid B: contour loss's denoise stage (normalize -> denoise -> normalize).
    extractor = ContourExtractor(
        tau=cfg.CONTOUR_TAU,
        eta=cfg.CONTOUR_ETA,
        smoothing_rounds=cfg.CONTOUR_SMOOTHING_ROUNDS,
        gaussian_sigma=cfg.CONTOUR_GAUSS_SIGMA,
        gaussian_kernel_size=cfg.CONTOUR_GAUSS_KSIZE,
    ).to(device)
    flux_fancy = _fancy_denoise_normalize(flux_test, extractor)
    centroid_fancy = _centroid_enu(flux_fancy, test_scenario, target_mask, device)

    dist_light_m = torch.norm(centroid_light[:, :3] - centroid_ref[:, :3], dim=-1)
    dist_fancy_m = torch.norm(centroid_fancy[:, :3] - centroid_ref[:, :3], dim=-1)
    dist_light_mrad = ((dist_light_m / ranges) * 1000.0).cpu().numpy()
    dist_fancy_mrad = ((dist_fancy_m / ranges) * 1000.0).cpu().numpy()

    return {
        "dist_light_mrad": dist_light_mrad,
        "dist_fancy_mrad": dist_fancy_mrad,
        "n_samples": n_samples,
        "test_surface_points": test_surface_points,
        "test_rays": test_rays,
    }


def _make_multi_heliostat_plot(results: dict[str, dict], plot_path: pathlib.Path) -> None:
    """One figure summarizing agreement across several heliostats.

    Grouped bars with per-heliostat labels for a handful of heliostats;
    switches to a rank-sorted scatter (no per-heliostat x-labels, they would
    not fit) once there are too many to label individually.
    """
    plt.rcParams.update({
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
    })

    hel_ids = list(results.keys())
    n = len(hel_ids)
    means_light = np.array([np.mean(results[h]["dist_light_mrad"]) for h in hel_ids])
    means_fancy = np.array([np.mean(results[h]["dist_fancy_mrad"]) for h in hel_ids])
    means_diff = np.array([
        np.mean(np.abs(results[h]["dist_light_mrad"] - results[h]["dist_fancy_mrad"]))
        for h in hel_ids
    ])
    means_signal = (means_light + means_fancy) / 2

    if n <= 15:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

        x = np.arange(n)
        width = 0.35
        ax1.bar(x - width / 2, means_light, width, label="light blur + normalize", color=_COLOR_POINTS)
        ax1.bar(x + width / 2, means_fancy, width, label="contour denoise + normalize", color="#dd8452")
        ax1.set_xticks(x)
        ax1.set_xticklabels(hel_ids)
        ax1.set_ylabel("mean centroid distance\nto reference (mrad)")
        ax1.set_title("Same result, every heliostat")
        ax1.legend(fontsize=9.5, frameon=False)

        ax2.bar(x - width / 2, means_signal, width, label="distance to reference", color=_COLOR_SIGNAL)
        ax2.bar(x + width / 2, means_diff, width, label="disagreement between methods", color=_COLOR_DIFF)
        ax2.set_yscale("log")
        _plain_decimal_log_axis(ax2)
        ax2.set_xticks(x)
        ax2.set_xticklabels(hel_ids)
        ax2.set_ylabel("mrad (log scale)")
        ax2.set_title("Disagreement stays negligible")
        ax2.legend(fontsize=9.5, frameon=False)
    else:
        # Too many heliostats to label individually — sort by signal size and
        # plot by rank instead, so the shape of the distribution is still readable.
        order = np.argsort(means_signal)
        rank = np.arange(n)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

        lo = 0.0
        hi = max(means_light.max(), means_fancy.max()) * 1.1
        ax1.plot([lo, hi], [lo, hi], "--", color=_COLOR_DIAGONAL, linewidth=1.5, zorder=1)
        ax1.scatter(means_light, means_fancy, s=40, color=_COLOR_POINTS,
                    edgecolor="white", linewidth=0.5, zorder=2)
        ax1.set_xlim(lo, hi)
        ax1.set_ylim(lo, hi)
        ax1.set_aspect("equal")
        ax1.set_xlabel("light blur + normalize (mrad)")
        ax1.set_ylabel("contour denoise + normalize (mrad)")
        ax1.set_title(f"Same result, every heliostat (n={n})")
        ax1.text(
            0.05, 0.92, "each point = one heliostat's mean\non the dashed line = perfect agreement",
            transform=ax1.transAxes, fontsize=9, color="#555555", va="top",
        )

        ax2.scatter(rank, means_signal[order], s=28, color=_COLOR_SIGNAL, label="distance to reference")
        ax2.scatter(rank, means_diff[order], s=28, color=_COLOR_DIFF, label="disagreement between methods")
        ax2.set_yscale("log")
        _plain_decimal_log_axis(ax2)
        ax2.set_xlabel(f"heliostats, sorted by distance to reference (n={n})")
        ax2.set_ylabel("mrad (log scale)")
        ax2.set_title("Disagreement stays negligible")
        ax2.legend(fontsize=9.5, frameon=False)

    fig.suptitle(
        f"Does the contour loss's denoise step move the centroid? ({n} heliostats)",
        fontsize=14, fontweight="bold", y=1.03,
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocessing sensitivity check (centroid shift).")
    parser.add_argument("--heliostat-id", default=None, help="Single heliostat (legacy).")
    parser.add_argument(
        "--heliostat-ids", default=None,
        help="Comma-separated heliostat IDs, e.g. AC33,AY37,BA72,AA23,AD39",
    )
    parser.add_argument("--n-samples", type=int, default=30)
    parser.add_argument("--ref-surface-points", type=int, default=100)
    parser.add_argument("--ref-rays", type=int, default=10)
    parser.add_argument("--test-surface-points", type=int, default=None)
    parser.add_argument("--test-rays", type=int, default=None)
    parser.add_argument("--light-blur-sigma", type=float, default=1.25)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()

    import config as cfg  # noqa: PLC0415

    if args.heliostat_ids:
        heliostat_ids = [h.strip() for h in args.heliostat_ids.split(",") if h.strip()]
    elif args.heliostat_id:
        heliostat_ids = [args.heliostat_id]
    else:
        heliostat_ids = [cfg.HELIOSTAT_ID]

    base_output_dir = args.output_dir or (
        cfg.BASE_DIR / "outputs" / "new_mapping_function" / "preprocessing_sensitivity_check"
    )
    base_output_dir.mkdir(parents=True, exist_ok=True)

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)

    first_scenario_path = pathlib.Path(cfg.SCENARIO_PATH_TEMPLATE.format(heliostat_id=heliostat_ids[0]))
    n_groups = Scenario.get_number_of_heliostat_groups_from_hdf5(first_scenario_path)
    device = get_device()

    results: dict[str, dict] = {}
    with setup_distributed_environment(number_of_heliostat_groups=n_groups, device=device) as ddp:
        device = ddp[_const.device]
        for heliostat_id in heliostat_ids:
            r = run_for_heliostat(heliostat_id, args, cfg, device)
            results[heliostat_id] = r

            hel_output_dir = base_output_dir / heliostat_id
            hel_output_dir.mkdir(parents=True, exist_ok=True)
            plot_path = hel_output_dir / "preprocessing_sensitivity.png"
            _make_presentation_plot(
                r["dist_light_mrad"], r["dist_fancy_mrad"], heliostat_id,
                args.light_blur_sigma, cfg, plot_path,
            )

            stats_light = _stats(r["dist_light_mrad"])
            stats_fancy = _stats(r["dist_fancy_mrad"])
            max_diff = float(np.max(np.abs(r["dist_light_mrad"] - r["dist_fancy_mrad"])))

            summary_path = hel_output_dir / "SUMMARY.md"
            with open(summary_path, "w") as fh:
                fh.write(f"# Preprocessing sensitivity check: {heliostat_id}\n\n")
                fh.write(
                    "Reference: {rp}x{rp} surface points/facet, {rr} rays, normalize only.\n"
                    "Test: {tp}x{tp} surface points/facet, {tr} rays (the standard training settings).\n\n".format(
                        rp=args.ref_surface_points, rr=args.ref_rays,
                        tp=r["test_surface_points"], tr=r["test_rays"],
                    )
                )
                fh.write(f"Samples: {r['n_samples']} real sun positions for {heliostat_id} (train split).\n\n")
                fh.write("## Centroid distance to the high-fidelity reference (mrad)\n\n")
                fh.write("| preprocessing | mean | median | std |\n|---|---|---|---|\n")
                fh.write(
                    f"| light blur (sigma={args.light_blur_sigma}) + normalize "
                    f"| {stats_light['mean']:.4f} | {stats_light['median']:.4f} | {stats_light['std']:.4f} |\n"
                )
                fh.write(
                    f"| contour denoise (sigma={cfg.CONTOUR_GAUSS_SIGMA}, ksize={cfg.CONTOUR_GAUSS_KSIZE}, "
                    f"q={cfg.CONTOUR_SMOOTHING_ROUNDS}) + normalize "
                    f"| {stats_fancy['mean']:.4f} | {stats_fancy['median']:.4f} | {stats_fancy['std']:.4f} |\n\n"
                )
                fh.write(f"Max disagreement between the two methods: {max_diff:.6f} mrad.\n\n")
                fh.write(f"Plot: {plot_path.name}\n")

            print(f"[{heliostat_id}] light blur : mean={stats_light['mean']:.6f} mrad, std={stats_light['std']:.6f} mrad")
            print(f"[{heliostat_id}] fancy      : mean={stats_fancy['mean']:.6f} mrad, std={stats_fancy['std']:.6f} mrad")
            print(f"[{heliostat_id}] max diff   : {max_diff:.8f} mrad")

    if len(heliostat_ids) > 1:
        combined_plot_path = base_output_dir / "preprocessing_sensitivity_all.png"
        _make_multi_heliostat_plot(results, combined_plot_path)

        combined_summary_path = base_output_dir / "SUMMARY_ALL.md"
        with open(combined_summary_path, "w") as fh:
            fh.write("# Preprocessing sensitivity check across heliostats\n\n")
            fh.write(
                "Reference: {rp}x{rp} surface points/facet, {rr} rays.\n"
                "Test: standard training settings per heliostat (see per-heliostat SUMMARY.md).\n\n".format(
                    rp=args.ref_surface_points, rr=args.ref_rays,
                )
            )
            fh.write("| heliostat | mean dist. to reference (mrad) | mean disagreement (mrad) | ratio |\n")
            fh.write("|---|---|---|---|\n")
            for h in heliostat_ids:
                dl, df = results[h]["dist_light_mrad"], results[h]["dist_fancy_mrad"]
                signal = float(np.mean(np.concatenate([dl, df])))
                diff = float(np.mean(np.abs(dl - df)))
                ratio = signal / diff if diff > 0 else float("inf")
                fh.write(f"| {h} | {signal:.5f} | {diff:.7f} | {ratio:.0f}x |\n")
            fh.write(f"\nPlot: {combined_plot_path.name}\n")

        log.info(f"Wrote {combined_summary_path}")
        log.info(f"Wrote {combined_plot_path}")


if __name__ == "__main__":
    main()
