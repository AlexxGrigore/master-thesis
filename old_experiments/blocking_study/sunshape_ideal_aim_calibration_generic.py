"""Sunshape calibration via an IDEAL-AIM heliostat, generic over heliostat ID.

Adapted from ba72_sunshape_ideal_aim_calibration.py (see that file for the
full method rationale) to work on any single heliostat, using the plain
one_heliostat_scenarios/<H>/scenario.h5 (no blocking neighbours needed here)
and ALL real PAINT samples pooled across train+validation+test (rather than
one fixed-split benchmark's train rows), since these three heliostats have
no pre-built fixed-split CSV of their own.

The mirror is aimed EXACTLY at the real measured centroid (pure geometric
forward-aim, independent of any kinematic-model quality), so every real
sample can be used with no aim-quality gate. Two crossing estimates per
sample: bbox-threshold area (what contour loss's own thresholding sees --
this is the convention used elsewhere in this project, see
feedback_realdata_flux_plots_calibrated_sunshape.md) and flux-weighted
variance (cross-check only).

Usage
-----
    python sunshape_ideal_aim_calibration_generic.py AY44
"""

from __future__ import annotations

import json
import logging
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

_here = pathlib.Path(__file__).resolve().parent          # blocking_study/
_src = _here.parents[1]                                   # src/
_sh = _src / "one_heliostat_demo" / "single_heliostat"    # single_heliostat/
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.scene.sun import Sun  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

import config as cfg  # noqa: E402
from train import _bitmap_centroid, _load_scenario, _load_split_real, _one_hot_active  # noqa: E402
from artist_extensions.contour_loss import ContourExtractor  # noqa: E402

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]  # master-thesis/

RENDER_SURFACE_POINTS = 50
RENDER_RAYS = 50
CALIB_STD_MRAD = [2.09, 4.0, 6.0, 8.0]
CENTROID_SANITY_PX_WARN = 5.0
MAX_CALIB_SAMPLES = 60  # cap the pool (matches ba72's ~49-sample scale); the
# full real pool for some heliostats runs ~200 samples, which pushed a prior
# run to die silently (likely OOM) partway through -- 60 is ample for a
# stable median and keeps memory/runtime bounded.


def bbox_extent(mask: np.ndarray, level: float = 0.5):
    ys, xs = np.nonzero(mask > level)
    if len(xs) == 0:
        return 0.0, 0.0, 0.0
    return float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1), float((mask > level).sum())


def flux_variance_trace(flux: torch.Tensor) -> float | None:
    f = flux.cpu().float().numpy()
    fsum = f.sum()
    if fsum < 1e-12:
        return None
    h, w = f.shape
    cols = np.arange(w, dtype=np.float64).reshape(1, -1)
    rows = np.arange(h, dtype=np.float64).reshape(-1, 1)
    col_bar = (f * cols).sum() / fsum
    row_bar = (f * rows).sum() / fsum
    var_x = (f * (cols - col_bar) ** 2).sum() / fsum
    var_y = (f * (rows - row_bar) ** 2).sum() / fsum
    return float(var_x + var_y)


def ideal_aim_render(scenario, hg, active_mask, aim_point, sun_dir, target_i, device, std_mrad):
    cov = (std_mrad / 1000.0) ** 2
    new_sun = Sun(
        number_of_rays=RENDER_RAYS,
        distribution_parameters={"distribution_type": "normal", "mean": 0.0, "covariance": cov},
        device=device,
    )
    scenario.light_sources.light_source_list[0] = new_sun
    scenario.set_number_of_rays(RENDER_RAYS)
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=active_mask, device=device)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim_point, incident_ray_directions=sun_dir,
            active_heliostats_mask=active_mask, device=device,
        )
        ray_tracer = HeliostatRayTracer(
            scenario=scenario, heliostat_group=hg, blocking_active=False,
            world_size=1, rank=0, batch_size=1, random_seed=7,
        )
        flux, _, _, _ = ray_tracer.trace_rays(
            incident_ray_directions=sun_dir, active_heliostats_mask=active_mask,
            target_area_indices=target_i, device=device,
        )
        bc = get_center_of_mass(bitmaps=flux, device=device)
        cent = bitmap_coordinates_to_target_coordinates(
            bitmap_coordinates=bc, bitmap_resolution=ray_tracer.bitmap_resolution,
            solar_tower=scenario.solar_tower, target_area_indices=target_i, device=device,
        )[0]
    return flux[0].detach().cpu(), cent.detach().cpu()


def main() -> None:
    heliostat_id = sys.argv[1]
    # Optional overrides for heliostats outside the original 63-heliostat
    # "deflectometry" benchmark split: --scenario-path points at a scenario
    # that actually has this heliostat's real surface (e.g. its neighbourhood
    # scenario), and --benchmark-name points at a split whose real calibration
    # flux data actually includes this heliostat (the "deflectometry" split
    # only covers 63; "benchmark_split-balanced_train-50_validation-10" covers
    # the whole ~1315-heliostat field and is already downloaded locally).
    # Both default to the original behavior, so already-cached calibrations
    # for the original 63 (+AA39) are reproduced exactly, never recomputed.
    scenario_path = _ROOT / "scenarios" / "one_heliostat_scenarios" / heliostat_id / "scenario.h5"
    if "--scenario-path" in sys.argv:
        scenario_path = pathlib.Path(sys.argv[sys.argv.index("--scenario-path") + 1])
    if "--benchmark-name" in sys.argv:
        benchmark_name = sys.argv[sys.argv.index("--benchmark-name") + 1]
        cfg.BENCHMARK_CSV = cfg.PAINT_DIR / "splits" / f"{benchmark_name}.csv"
        cfg.CALIBRATION_DIR = cfg.PAINT_DIR / benchmark_name / "calibration_properties"
        cfg.REAL_FLUX_DIR = cfg.PAINT_DIR / benchmark_name / "flux_image"
    out_dir = _ROOT / "outputs" / "new_mapping_function" / f"{heliostat_id.lower()}_real_data" / "sunshape_ideal_aim_calibration"

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    device = get_device()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg.SURFACE_POINTS_PER_FACET = RENDER_SURFACE_POINTS

    scenario, hg, hel_dist_m, hel_idx = _load_scenario(heliostat_id, cfg, device, scenario_path=scenario_path)
    n_hel = hg.number_of_heliostats
    idx2name = {v: k for k, v in scenario.solar_tower.target_name_to_index.items()}

    pool = []
    for paint_split in ("train", "validation", "test"):
        part = _load_split_real(heliostat_id, cfg, paint_split, hg, scenario, device)
        if part is not None:
            pool.append(part)
    if not pool:
        raise RuntimeError(f"No real PAINT samples found for {heliostat_id}")
    flux_all = torch.cat([p[0] for p in pool], dim=0)
    centroids = torch.cat([p[1] for p in pool], dim=0)
    rays = torch.cat([p[2] for p in pool], dim=0)
    target_mask = torch.cat([p[5] for p in pool], dim=0)
    n_pooled = flux_all.shape[0]
    if n_pooled > MAX_CALIB_SAMPLES:
        keep = torch.linspace(0, n_pooled - 1, MAX_CALIB_SAMPLES).round().long().unique()
        flux_all, centroids, rays, target_mask = (
            flux_all[keep], centroids[keep], rays[keep], target_mask[keep]
        )
    n_train = flux_all.shape[0]
    log.info(f"{heliostat_id}: pooled real samples (train+val+test): {n_pooled}, using {n_train}")

    active_mask = _one_hot_active(hel_idx, 1, n_hel, device)
    extractor = ContourExtractor(
        tau=cfg.CONTOUR_TAU, eta=cfg.CONTOUR_ETA, smoothing_rounds=cfg.CONTOUR_SMOOTHING_ROUNDS,
        gaussian_sigma=cfg.CONTOUR_GAUSS_SIGMA, gaussian_kernel_size=cfg.CONTOUR_GAUSS_KSIZE,
    )
    std_arr = np.array(CALIB_STD_MRAD)
    x_design = std_arr ** 2

    results = []
    bad_aim_sanity = []
    for k in range(n_train):
        gt_flux = flux_all[k].float().cpu()
        sun_i = rays[k : k + 1]
        aim_i = centroids[k : k + 1]
        target_i = target_mask[k : k + 1]
        target_name = idx2name[int(target_i.item())]

        gt_col, gt_row = _bitmap_centroid(gt_flux)
        gt_steps = dict(extractor.intermediate_steps(gt_flux))
        gt_w, gt_h, gt_area = bbox_extent(gt_steps["Soft mask"])
        var_measured = flux_variance_trace(gt_flux)
        if gt_col is None or var_measured is None or gt_area == 0:
            continue

        areas, variances = [], []
        pred_centroid_px_first = None
        for i, std_mrad in enumerate(CALIB_STD_MRAD):
            pred_flux, _pred_cent_enu = ideal_aim_render(
                scenario, hg, active_mask, aim_i, sun_i, target_i, device, std_mrad
            )
            if pred_flux.shape != gt_flux.shape:
                pred_flux = F.interpolate(
                    pred_flux[None, None], size=tuple(gt_flux.shape), mode="bilinear", align_corners=False,
                )[0, 0]
            pred_col, pred_row = _bitmap_centroid(pred_flux)
            if i == 0:
                pred_centroid_px_first = (pred_col, pred_row)
            pred_steps = dict(extractor.intermediate_steps(pred_flux))
            _pw, _ph, pr_area = bbox_extent(pred_steps["Soft mask"])
            areas.append(pr_area)
            variances.append(flux_variance_trace(pred_flux))
        areas = np.array(areas, dtype=np.float64)
        variances = np.array(variances, dtype=np.float64)

        if pred_centroid_px_first[0] is not None:
            aim_miss_px = float(np.hypot(gt_col - pred_centroid_px_first[0], gt_row - pred_centroid_px_first[1]))
            if aim_miss_px > CENTROID_SANITY_PX_WARN:
                bad_aim_sanity.append({"index": k, "aim_miss_px": aim_miss_px})
        else:
            aim_miss_px = None

        ratio_area = areas / gt_area
        if ratio_area[-1] < 1.0:
            crossing_bbox = None
        elif ratio_area[0] > 1.0:
            crossing_bbox = float(std_arr[0])
        else:
            crossing_bbox = float(np.interp(1.0, ratio_area, std_arr))

        A = np.vstack([np.ones_like(x_design), x_design]).T
        (a_fit, k_fit), *_ = np.linalg.lstsq(A, variances, rcond=None)
        pred_fit = a_fit + k_fit * x_design
        ss_res = float(np.sum((variances - pred_fit) ** 2))
        ss_tot = float(np.sum((variances - variances.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        if k_fit <= 0 or var_measured < a_fit:
            crossing_var = None
        else:
            crossing_var = float(np.sqrt((var_measured - a_fit) / k_fit))

        results.append({
            "index": k, "target_area_name": target_name, "aim_miss_px": aim_miss_px,
            "gt_area": gt_area, "areas_sim": areas.tolist(), "crossing_std_bbox_mrad": crossing_bbox,
            "var_measured": var_measured, "variances_sim": variances.tolist(),
            "fit_r2": r2, "crossing_std_variance_mrad": crossing_var,
        })
        log.info(f"[{k}] target={target_name}  aim_miss_px={aim_miss_px}  "
                 f"crossing_bbox={crossing_bbox}  crossing_var={crossing_var}  R2={r2:.4f}")

    with open(out_dir / "ideal_aim_calibration_results.json", "w") as fh:
        json.dump({
            "heliostat_id": heliostat_id, "split": "train+val+test pool", "n_train_total": n_train,
            "n_analyzed": len(results), "n_aim_sanity_warnings": len(bad_aim_sanity),
            "aim_sanity_warnings": bad_aim_sanity,
            "calib_std_mrad": CALIB_STD_MRAD, "results": results,
        }, fh, indent=2)

    bbox_vals = [r["crossing_std_bbox_mrad"] for r in results if r["crossing_std_bbox_mrad"] is not None]
    var_vals = [r["crossing_std_variance_mrad"] for r in results if r["crossing_std_variance_mrad"] is not None]
    log.info(f"n_train={n_train}  n_analyzed={len(results)}  n_aim_sanity_warnings={len(bad_aim_sanity)}")
    if bbox_vals:
        arr = np.array(bbox_vals)
        log.info(f"BBOX method:     n={len(arr)} mean={arr.mean():.3f} median={np.median(arr):.3f} std={arr.std():.3f}")
    if var_vals:
        arr = np.array(var_vals)
        log.info(f"VARIANCE method: n={len(arr)} mean={arr.mean():.3f} median={np.median(arr):.3f} std={arr.std():.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5))
    if bbox_vals:
        axes[0].hist(bbox_vals, bins=12, color="#1f78b4", edgecolor="black", alpha=0.7, label="bbox-threshold method")
        axes[0].axvline(np.median(bbox_vals), color="#1f78b4", linestyle="--")
    if var_vals:
        axes[0].hist(var_vals, bins=12, color="#e31a1c", edgecolor="black", alpha=0.5, label="variance method")
        axes[0].axvline(np.median(var_vals), color="#e31a1c", linestyle="--")
    axes[0].set_xlabel("crossing std [mrad]")
    axes[0].set_ylabel("count")
    axes[0].set_title(f"Ideal-aim calibration, ALL {len(results)}/{n_train} pooled real samples")
    axes[0].legend(fontsize=8)

    miss_px = [r["aim_miss_px"] for r in results if r["aim_miss_px"] is not None]
    axes[1].hist(miss_px, bins=15, color="0.5", edgecolor="black")
    axes[1].axvline(CENTROID_SANITY_PX_WARN, color="red", linestyle="--", label=f"{CENTROID_SANITY_PX_WARN} px")
    axes[1].set_xlabel("ideal-aim centroid miss [px] (sanity check)")
    axes[1].set_ylabel("count")
    axes[1].set_title("Aim-quality sanity check (should be ~0)")
    axes[1].legend(fontsize=8)

    fig.suptitle(f"{heliostat_id}: sunshape calibration via ideal-aim heliostat (pooled real data)")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_dir / "ideal_aim_calibration_summary.png", dpi=150)
    plt.close(fig)

    log.info(f"Outputs written to {out_dir}")


if __name__ == "__main__":
    main()
