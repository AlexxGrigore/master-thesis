"""Worked example for ONE sun-position sample, explaining exactly how
`aim_recovery_loss_comparison.py` predicts the reflection axis using the
projection and contour losses (the centroid method needs no explanation: it's
just the flux's own center of mass, already shown by `centroid_scatter.png`).

Terminology note: "GT image" below means the SIMULATED ground-truth flux this
script itself renders (real deflectometry surface, aimed at the true
reflection axis) -- not a real captured image from the PAINT dataset.

Shows, for one sample:
  - the simulated GT image (real deflectometry surface, aimed at the TRUE
    reflection axis -- fixed, never changes during optimization);
  - the PREDICTED image (ideal/flat-mirror template) at the very first
    optimization step (predicted axis = true axis, zero offset) -- this is
    what the optimizer starts from, and visibly differs from the GT image
    because the real mirror is not a perfect ideal surface;
  - the PREDICTED image at the LAST step, after gradient descent has moved
    the predicted reflection axis to minimize the loss against the GT image
    -- for projection and for contour separately;
  - the actual optimization trajectory of the predicted reflection axis
    (east/up, mrad) for both losses, in the same coordinate convention as the
    centroid-scatter plot, so the predicted axes can be compared directly
    to the true axis (origin) and to the closed-form centroid;
  - the loss value at each step, showing the optimization actually converges.

Usage
-----
    python aim_recovery_explainer.py AA24
    python aim_recovery_explainer.py AA24 --sample-id 0035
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
from projection_loss import MultiScaleProjectionLoss  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402
from validate_blocking_flux import load_train_sun_positions  # noqa: E402
from field_centroid_scatter_no_blocking import _ensure_calibration  # noqa: E402
from be25_centroid_scatter_no_blocking import ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, apply_sunshape  # noqa: E402
from aim_recovery_loss_comparison import (  # noqa: E402
    _load_scenario, _measured_flux, _predicted_flux, _centroid_enu,
    REAL_SCENARIOS_DIR, IDEAL_SCENARIOS_DIR, TARGET_NAME,
)

log = logging.getLogger(__name__)


def _plate_xy(point_enu, center_enu, width, height):
    return (point_enu[0] - center_enu[0]) + width / 2.0, (point_enu[2] - center_enu[2]) + height / 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heliostat_id")
    parser.add_argument("--sample-id", default=None, help="Defaults to the first TRAIN sample.")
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
    real_scenario.set_number_of_rays(args.rays)
    ideal_scenario.set_number_of_rays(args.rays)

    sunshape_std_mrad = _ensure_calibration(hid) or ARTIST_DEFAULT_SUNSHAPE_STD_MRAD
    apply_sunshape(real_scenario, args.rays, sunshape_std_mrad, device)
    apply_sunshape(ideal_scenario, args.rays, sunshape_std_mrad, device)

    target_index = real_scenario.solar_tower.target_name_to_index[TARGET_NAME]
    aim_point = real_scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=torch.tensor([target_index], device=device), device=device
    )[0]
    aim_enu = aim_point[:3].detach().numpy()

    samples = load_train_sun_positions()
    sample = next(s for s in samples if s["sample_id"] == args.sample_id) if args.sample_id else samples[0]
    sun = torch.tensor(sample["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
    log.info(f"{hid}: explaining sample {sample['sample_id']} (az={sample['sun_azimuth_deg']:.1f}, "
             f"el={sample['sun_elevation_deg']:.1f})")

    measured_flux, bitmap_res = _measured_flux(real_scenario, real_hg, real_hel_idx, sun, target_index, aim_point, device)
    measured_centroid = _centroid_enu(measured_flux, bitmap_res, real_scenario, target_index, device).detach().numpy()

    extractor = ContourExtractor()
    projection_loss = MultiScaleProjectionLoss(
        scales=(16, 32, 64), scale_weights=(0.5, 0.3, 0.2), projection_weight=1.0,
        projection_delta=0.02, pixel_delta=0.02,
    )
    contour_loss = WortbergContourLoss(extractor, weight_coarse=1e-4, weight_gravity=0.3)
    gt = build_contour_ground_truth(
        measured_flux, extractor, bitmap_res, ideal_scenario.solar_tower,
        torch.tensor([target_index], device=device), device,
    )

    def _optimize_tracked(kind):
        delta = torch.zeros(2, device=device, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=args.lr)
        history_delta = [np.array([0.0, 0.0])]
        history_loss = []
        first_pred = None
        for step in range(args.steps):
            opt.zero_grad()
            candidate_aim = aim_point.clone()
            candidate_aim[0] = candidate_aim[0] + delta[0]
            candidate_aim[2] = candidate_aim[2] + delta[1]
            pred_flux, _ = _predicted_flux(ideal_scenario, ideal_hg, ideal_hel_idx, sun, target_index, candidate_aim, device)
            if step == 0:
                first_pred = pred_flux.detach().clone()
            if kind == "projection":
                loss = projection_loss(pred_flux, measured_flux).mean()
            else:
                total, _ = contour_loss(
                    prediction=pred_flux, gt_contours=gt.contours, gt_distance_maps=gt.distance_maps,
                    gt_com_enu=gt.com_enu, target_area_indices=torch.tensor([target_index], device=device),
                    bitmap_resolution=bitmap_res, solar_tower=ideal_scenario.solar_tower, device=device,
                )
                loss = total.mean()
            loss.backward()
            history_loss.append(float(loss.detach()))
            opt.step()
            history_delta.append(delta.detach().numpy().copy())
        candidate_aim = aim_point.clone()
        candidate_aim[0] = candidate_aim[0] + delta[0]
        candidate_aim[2] = candidate_aim[2] + delta[1]
        with torch.no_grad():
            last_pred, _ = _predicted_flux(ideal_scenario, ideal_hg, ideal_hel_idx, sun, target_index, candidate_aim, device)
        return np.array(history_delta), history_loss, first_pred, last_pred.detach()

    proj_hist, proj_loss_hist, proj_first, proj_last = _optimize_tracked("projection")
    cont_hist, cont_loss_hist, cont_first, cont_last = _optimize_tracked("contour")

    # High-resolution flux images purely for the visual panels (optimization above stays cheap).
    real_scenario.set_number_of_rays(args.flux_rays)
    ideal_scenario.set_number_of_rays(args.flux_rays)
    apply_sunshape(real_scenario, args.flux_rays, sunshape_std_mrad, device)
    apply_sunshape(ideal_scenario, args.flux_rays, sunshape_std_mrad, device)
    measured_flux_hi, _ = _measured_flux(real_scenario, real_hg, real_hel_idx, sun, target_index, aim_point, device)
    ideal_start_hi, _ = _predicted_flux(ideal_scenario, ideal_hg, ideal_hel_idx, sun, target_index, aim_point, device)
    proj_final_aim = aim_point.clone()
    proj_final_aim[0] = proj_final_aim[0] + float(proj_hist[-1, 0])
    proj_final_aim[2] = proj_final_aim[2] + float(proj_hist[-1, 1])
    cont_final_aim = aim_point.clone()
    cont_final_aim[0] = cont_final_aim[0] + float(cont_hist[-1, 0])
    cont_final_aim[2] = cont_final_aim[2] + float(cont_hist[-1, 1])
    with torch.no_grad():
        proj_final_hi, _ = _predicted_flux(ideal_scenario, ideal_hg, ideal_hel_idx, sun, target_index, proj_final_aim, device)
        cont_final_hi, _ = _predicted_flux(ideal_scenario, ideal_hg, ideal_hel_idx, sun, target_index, cont_final_aim, device)
    width, height = target_plate_dimensions(real_scenario, target_index)

    # ---------------------------------------------------------------- plot
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.42, wspace=0.35)

    flux_panels = [
        ("Simulated GT image\n(real surface, at the TRUE reflection axis)", measured_flux_hi[0]),
        ("Predicted image, step 0\n(ideal surface, prediction = true axis)", ideal_start_hi[0]),
        ("Predicted image, final\n(projection-optimized prediction)", proj_final_hi[0]),
        ("Predicted image, final\n(contour-optimized prediction)", cont_final_hi[0]),
    ]
    for col, (title, flux) in enumerate(flux_panels):
        ax = fig.add_subplot(gs[0, col])
        f = flux.detach().cpu().numpy()
        ax.imshow(f, cmap="inferno", origin="upper", extent=[0, width, 0, height])
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([]); ax.set_yticks([])

    ax_traj = fig.add_subplot(gs[1, 0:2])
    proj_east_mrad = proj_hist[:, 0] / hel_dist_m * 1000.0
    proj_up_mrad = proj_hist[:, 1] / hel_dist_m * 1000.0
    cont_east_mrad = cont_hist[:, 0] / hel_dist_m * 1000.0
    cont_up_mrad = cont_hist[:, 1] / hel_dist_m * 1000.0
    cen_east_mrad = (measured_centroid[0] - aim_enu[0]) / hel_dist_m * 1000.0
    cen_up_mrad = (measured_centroid[2] - aim_enu[2]) / hel_dist_m * 1000.0

    ax_traj.plot(proj_east_mrad, proj_up_mrad, "-", color="#4c72b0", lw=1.6, zorder=3,
                 label="projection: optimization path")
    ax_traj.plot(cont_east_mrad, cont_up_mrad, "-", color="#55a868", lw=1.6, zorder=3,
                 label="contour: optimization path")
    ax_traj.scatter([0], [0], marker="+", s=200, color="black", linewidths=2.0, zorder=6, label="true reflection axis (0, 0)")
    ax_traj.scatter([cen_east_mrad], [cen_up_mrad], marker="x", s=90, color="#c44e52", linewidths=2.0,
                     zorder=6, label="centroid (closed form)")
    ax_traj.scatter([proj_east_mrad[-1]], [proj_up_mrad[-1]], marker="^", s=110, color="#4c72b0",
                     edgecolor="k", linewidths=1.0, zorder=6, label="projection: predicted axis")
    ax_traj.scatter([cont_east_mrad[-1]], [cont_up_mrad[-1]], marker="s", s=100, color="#55a868",
                     edgecolor="k", linewidths=1.0, zorder=6, label="contour: predicted axis")
    ax_traj.axhline(0, color="0.75", lw=0.7, zorder=1)
    ax_traj.axvline(0, color="0.75", lw=0.7, zorder=1)
    ax_traj.set_xlabel("east offset [mrad]")
    ax_traj.set_ylabel("up offset [mrad]")
    ax_traj.set_title("Where the predicted reflection axis moves during optimization\n"
                       "(same coordinates as the centroid-scatter plot)", fontsize=10)
    ax_traj.legend(fontsize=7.5, loc="best")
    ax_traj.grid(alpha=0.25)
    ax_traj.set_aspect("equal")

    ax_loss = fig.add_subplot(gs[1, 2:4])
    ax_loss.plot(range(1, len(proj_loss_hist) + 1), proj_loss_hist, color="#4c72b0", label="projection loss")
    ax_loss.set_xlabel("optimization step")
    ax_loss.set_ylabel("projection loss", color="#4c72b0")
    ax_loss.tick_params(axis="y", labelcolor="#4c72b0")
    ax_loss2 = ax_loss.twinx()
    ax_loss2.plot(range(1, len(cont_loss_hist) + 1), cont_loss_hist, color="#55a868", label="contour loss")
    ax_loss2.set_ylabel("contour loss", color="#55a868")
    ax_loss2.tick_params(axis="y", labelcolor="#55a868")
    ax_loss.set_title("Both losses converge (each optimizes its OWN predicted\n"
                       "reflection axis to best match the simulated GT image)", fontsize=10)
    ax_loss.grid(alpha=0.25)

    fig.suptitle(
        f"{hid}, sample {sample['sample_id']}: how projection/contour loss predicts the reflection axis",
        fontsize=13.5, fontweight="bold",
    )
    out_dir = args.output_dir or (_src.parents[0] / "outputs" / "new_mapping_function" / "aim_recovery_comparison" / hid)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"aim_recovery_explainer_{sample['sample_id']}.png"
    fig.savefig(out_path, dpi=155, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
