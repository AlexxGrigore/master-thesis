"""Visualize the GT contour vs. the predicted contour, for one sample, in
both predicted-surface conditions -- to check whether contour loss's worse
no-deflectometry accuracy (see `aim_recovery_loss_comparison.py`) is an
optimization/discontinuity problem, or a genuine shape mismatch between the
predicted (ideal template) and GT (real surface) contours.

For each condition (predicted branch = ideal flat template, or = the SAME
real deflectometry surface as GT), this:
  1. Optimizes the predicted reflection axis against contour loss (same
     procedure as aim_recovery_loss_comparison.py), for this one sample.
  2. Extracts the soft upper contour (ContourExtractor) from both the GT
     flux and the final predicted flux.
  3. Overlays both contours (as outlines) on top of the GT flux image, so
     any shape mismatch or discontinuity is directly visible.

Usage
-----
    python contour_overlay_explainer.py AA24
    python contour_overlay_explainer.py AA24 --sample-id 0035
"""

from __future__ import annotations

import argparse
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

from artist.util import set_logger_config  # noqa: E402

from contour_loss import ContourExtractor, WortbergContourLoss, build_contour_ground_truth  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402
from validate_blocking_flux import load_train_sun_positions  # noqa: E402
from field_centroid_scatter_no_blocking import _ensure_calibration  # noqa: E402
from be25_centroid_scatter_no_blocking import ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, apply_sunshape  # noqa: E402
from aim_recovery_loss_comparison import (  # noqa: E402
    _load_scenario, _measured_flux, _predicted_flux, IDEAL_SCENARIOS_DIR, REAL_SCENARIOS_DIR, TARGET_NAME,
)

log = logging.getLogger(__name__)


def _optimize_contour(real_scenario, real_hg, real_hel_idx, pred_scenario, pred_hg, pred_hel_idx,
                       sun, target_index, aim_point, device, steps, lr, extractor, contour_loss):
    measured_flux, bitmap_res = _measured_flux(real_scenario, real_hg, real_hel_idx, sun, target_index, aim_point, device)
    gt = build_contour_ground_truth(
        measured_flux, extractor, bitmap_res, pred_scenario.solar_tower,
        torch.tensor([target_index], device=device), device,
    )
    delta = torch.zeros(2, device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        candidate_aim = aim_point.clone()
        candidate_aim[0] = candidate_aim[0] + delta[0]
        candidate_aim[2] = candidate_aim[2] + delta[1]
        pred_flux, _ = _predicted_flux(pred_scenario, pred_hg, pred_hel_idx, sun, target_index, candidate_aim, device)
        total, _ = contour_loss(
            prediction=pred_flux, gt_contours=gt.contours, gt_distance_maps=gt.distance_maps,
            gt_com_enu=gt.com_enu, target_area_indices=torch.tensor([target_index], device=device),
            bitmap_resolution=bitmap_res, solar_tower=pred_scenario.solar_tower, device=device,
        )
        total.mean().backward()
        opt.step()
    with torch.no_grad():
        candidate_aim = aim_point.clone()
        candidate_aim[0] = candidate_aim[0] + delta[0]
        candidate_aim[2] = candidate_aim[2] + delta[1]
        final_flux, _ = _predicted_flux(pred_scenario, pred_hg, pred_hel_idx, sun, target_index, candidate_aim, device)
    return measured_flux, final_flux, bitmap_res, delta.detach().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heliostat_id")
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--surface-points", type=int, default=25)
    parser.add_argument("--rays", type=int, default=20)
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

    real_scenario, real_hg, hel_dist_m, real_hel_idx = _load_scenario(
        hid, cfg, device, scenario_path=REAL_SCENARIOS_DIR / hid / "scenario.h5"
    )
    ideal_scenario, ideal_hg, _, ideal_hel_idx = _load_scenario(
        hid, cfg, device, scenario_path=IDEAL_SCENARIOS_DIR / hid / "scenario_ideal.h5"
    )
    # Second, INDEPENDENT copy of the real scenario for the "deflectometry" predicted branch.
    real_scenario2, real_hg2, _, real_hel_idx2 = _load_scenario(
        hid, cfg, device, scenario_path=REAL_SCENARIOS_DIR / hid / "scenario.h5"
    )
    for sc in (real_scenario, ideal_scenario, real_scenario2):
        sc.set_number_of_rays(args.rays)

    sunshape_std_mrad = _ensure_calibration(hid) or ARTIST_DEFAULT_SUNSHAPE_STD_MRAD
    for sc in (real_scenario, ideal_scenario, real_scenario2):
        apply_sunshape(sc, args.rays, sunshape_std_mrad, device)

    target_index = real_scenario.solar_tower.target_name_to_index[TARGET_NAME]
    aim_point = real_scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=torch.tensor([target_index], device=device), device=device
    )[0]

    samples = load_train_sun_positions()
    sample = next(s for s in samples if s["sample_id"] == args.sample_id) if args.sample_id else samples[0]
    sun = torch.tensor(sample["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
    log.info(f"{hid}: sample {sample['sample_id']} (az={sample['sun_azimuth_deg']:.1f}, el={sample['sun_elevation_deg']:.1f})")

    extractor = ContourExtractor()
    contour_loss = WortbergContourLoss(extractor, weight_coarse=1e-4, weight_gravity=0.3)

    conditions = [
        ("WITHOUT deflectometry (predicted = ideal template)", ideal_scenario, ideal_hg, ideal_hel_idx),
        ("WITH deflectometry (predicted = SAME real surface as GT)", real_scenario2, real_hg2, real_hel_idx2),
    ]

    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8))

    for ax, (title, pred_scenario, pred_hg, pred_hel_idx) in zip(axes, conditions):
        measured_flux, final_flux, bitmap_res, delta = _optimize_contour(
            real_scenario, real_hg, real_hel_idx, pred_scenario, pred_hg, pred_hel_idx,
            sun, target_index, aim_point, device, args.steps, args.lr, extractor, contour_loss,
        )
        err_mrad = float(np.linalg.norm(delta) / hel_dist_m * 1000.0)

        # Re-render at high ray count purely for a clean visual.
        real_scenario.set_number_of_rays(args.flux_rays)
        pred_scenario.set_number_of_rays(args.flux_rays)
        apply_sunshape(real_scenario, args.flux_rays, sunshape_std_mrad, device)
        apply_sunshape(pred_scenario, args.flux_rays, sunshape_std_mrad, device)
        measured_flux_hi, bitmap_res_hi = _measured_flux(real_scenario, real_hg, real_hel_idx, sun, target_index, aim_point, device)
        candidate_aim = aim_point.clone()
        candidate_aim[0] = candidate_aim[0] + float(delta[0])
        candidate_aim[2] = candidate_aim[2] + float(delta[1])
        with torch.no_grad():
            final_flux_hi, _ = _predicted_flux(pred_scenario, pred_hg, pred_hel_idx, sun, target_index, candidate_aim, device)
        real_scenario.set_number_of_rays(args.rays)
        pred_scenario.set_number_of_rays(args.rays)
        apply_sunshape(real_scenario, args.rays, sunshape_std_mrad, device)
        apply_sunshape(pred_scenario, args.rays, sunshape_std_mrad, device)

        gt_contour = extractor(measured_flux_hi).detach().numpy()[0]
        pred_contour = extractor(final_flux_hi).detach().numpy()[0]

        width, height = target_plate_dimensions(real_scenario, target_index)
        flux_img = measured_flux_hi[0].detach().numpy()
        ax.imshow(flux_img, cmap="gray", origin="upper", extent=[0, width, 0, height], alpha=0.75)
        gt_mask = np.ma.masked_where(gt_contour < 0.5 * gt_contour.max(), gt_contour)
        pred_mask = np.ma.masked_where(pred_contour < 0.5 * pred_contour.max(), pred_contour)
        ax.imshow(gt_mask, cmap="Blues", origin="upper", extent=[0, width, 0, height], alpha=0.9, vmin=0)
        ax.imshow(pred_mask, cmap="Reds", origin="upper", extent=[0, width, 0, height], alpha=0.9, vmin=0)

        from matplotlib.patches import Patch
        ax.legend(handles=[
            Patch(facecolor="#3b6bb5", label="GT contour (from real surface)"),
            Patch(facecolor="#c0392b", label="predicted contour (final)"),
        ], loc="upper right", fontsize=8.5, framealpha=0.9)
        ax.set_xlabel("east [m]")
        ax.set_ylabel("up [m]")
        ax.set_title(f"{title}\nfinal reflection-axis error: {err_mrad:.4f} mrad", fontsize=10.5)

    fig.suptitle(f"{hid}, sample {sample['sample_id']}: GT contour vs. predicted contour, with/without deflectometry",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()

    out_dir = args.output_dir or (_src.parents[0] / "outputs" / "new_mapping_function" / "aim_recovery_comparison" / hid)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"contour_overlay_{sample['sample_id']}.png"
    fig.savefig(out_path, dpi=155, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
