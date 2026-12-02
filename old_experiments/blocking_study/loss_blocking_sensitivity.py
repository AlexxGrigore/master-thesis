"""Loss-function sensitivity to blocking severity, at ZERO true pointing error.

For a fixed BA72 pose (trained Stage-1 kinematics, real deflectometry
surface, one sun position), the REFERENCE is the fully unblocked flux (the
two nearest-neighbour blockers stowed horizontal). The same two blockers are
then swept from horizontal (0% blocking) to vertical (max blocking) in
N_STEPS levels, plus one extra labelled point where they are aimed
REALISTICALLY at the receiver (``aimed_neighbour_surfaces``) instead of
synthetically tilted -- at most 1-2 real neighbours are ever actually aimed
at the receiver at once, so this is the point that matters physically, while
the tilt sweep is the controlled probe around it.

The kinematic parameters are IDENTICAL at every step (the reference render
and every blocked render use the same trained Stage-1 state) -- so any
nonzero loss reported against the reference is entirely attributable to
blocking, not a real pointing error. This isolates each candidate Stage-2
loss's spurious sensitivity to blocking alone, decoupled from whether the
kinematics are actually right (which real-data comparisons can't do).

Run for two sun positions -- noon (net centroid shift DOWN) and sunrise (net
UP), per project_blocking_direction_nonmonotonic.md -- to see both regimes
in one experiment.

Per loss, reports:
  - raw value
  - normalized to the loss's OWN value at max blocking (10-step sweep) -- a
    dimensionless, calibration-free sensitivity curve comparable across
    losses regardless of native units
  - where a physically-grounded conversion exists, an mrad reading:
      focal_spot -> exact (already a physical distance)
      contour    -> symmetric Chamfer distance between extracted contours
      projection -> raw-L1 (not smooth-L1) CDF-difference integral along the
                     e/u (not diagonal) directions only, via the 1D
                     Wasserstein-1 identity: W1 = integral |F_pred - F_ref|
      pixel      -> no conversion, raw value only

Also renders the reference twice (independent Monte Carlo draws, same
everything else) to report a noise floor per loss -- the value each loss
reports from pure ray-tracing noise alone, with zero blocking and zero
pointing error.

Usage
-----
    python loss_blocking_sensitivity.py
"""
from __future__ import annotations

import json
import logging
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.ndimage import distance_transform_edt, gaussian_filter  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_sh = _src / "one_heliostat_demo" / "single_heliostat"
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

from artist_extensions.contour_loss import (  # noqa: E402
    ContourExtractor,
    WortbergContourLoss,
    build_contour_ground_truth,
)
from artist_extensions.projection_loss import MultiScaleProjectionLoss  # noqa: E402

from blocking_utils import (  # noqa: E402
    aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces, one_hot_mask,
)
from brute_blocking import capture_target_intersections, exact_blocking  # noqa: E402
from heliostat_context import (  # noqa: E402
    TARGET_NAME, default_out_dir, default_stage1_checkpoint, load_neighbourhood_scenario,
    load_stage1_kinematics, looks_reachable, target_plate_dimensions,
)
from sun_positions import sunrise_noon_sunset_candidates  # noqa: E402
from validate_blocking_flux import identify_blockers  # noqa: E402

log = logging.getLogger(__name__)

HELIOSTAT_ID = "BA72"
POSE_LABELS = ("sunrise", "noon")
N_STEPS = 10
SURFACE_POINTS = 50
RAYS = 10
BLUR_SIGMA = 1.25


def main() -> None:
    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    device = get_device()
    scenario = load_neighbourhood_scenario(HELIOSTAT_ID, "real", device, surface_points_per_facet=SURFACE_POINTS)
    scenario.set_number_of_rays(RAYS)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kinematic = hg.kinematics
    hel_idx = hg.names.index(HELIOSTAT_ID)
    n_hel = hg.number_of_heliostats
    load_stage1_kinematics(kinematic, default_stage1_checkpoint(HELIOSTAT_ID), device)

    # Blockers are resolved PER POSE below via identify_blockers (geometric cone
    # test against this pose's own sun direction) -- nearest_neighbour_names
    # (pure distance) is NOT reliable here: for BA72/noon it picked BA71+AZ72,
    # and AZ72 is not a real blocker for this sun direction at all, so tilting
    # it did nothing and blocked_fraction stayed pinned near the OTHER real
    # blockers' constant contribution (verified: stuck at ~31-33% across the
    # whole tilt sweep instead of ranging from ~0% to ~40%).
    blocker_rows: list[int] = []  # set inside the per-pose loop

    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    tgt = torch.tensor([target_index], device=device)
    aim_point = scenario.solar_tower.get_centers_of_target_areas(target_area_indices=tgt, device=device)
    mask = one_hot_mask(hel_idx, 1, n_hel, device)
    width_m, height_m = target_plate_dimensions(scenario, target_index)

    hel_pos = hg.positions[hel_idx, :3].detach().cpu().numpy()
    target_pos = aim_point.view(-1)[:3].detach().cpu().numpy()
    hel_dist_m = float(np.linalg.norm(hel_pos - target_pos))
    to_target_direction = torch.tensor(target_pos - hel_pos, dtype=torch.float)
    log.info(f"hel_dist_m={hel_dist_m:.2f}  target_plate={width_m:.2f}m x {height_m:.2f}m")

    bitmap_res = torch.tensor([256, 256], device=device)
    extractor = ContourExtractor(tau=0.58, eta=70.0, smoothing_rounds=2, gaussian_sigma=3.0, gaussian_kernel_size=13)
    wortberg = WortbergContourLoss(extractor, weight_coarse=1e-4, weight_gravity=0.3)
    projection = MultiScaleProjectionLoss(
        scales=(16, 32, 64), scale_weights=(0.5, 0.3, 0.2),
        projection_weight=0.7, projection_delta=0.02, pixel_delta=0.02,
    )

    def _probe_reachable(sun: torch.Tensor) -> bool:
        """No-blocking check that BA72's own alignment (independent of blocker tilt) actually
        lands on the target for this sun sample -- matches centroid_trajectory_tilt_sweep.py."""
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

    def _render(sun: torch.Tensor, tilt: float | None, seed: int = 7):
        """tilt=None -> blockers aimed realistically at the receiver ("aimed" case)."""
        surfaces = aimed_neighbour_surfaces(hg, scenario, sun[0], target_index, device)
        if tilt is not None:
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
                world_size=1, rank=0, batch_size=1, random_seed=seed,
            )
            ray_tracer.blocking_active = True
            ray_tracer.blocking_heliostat_surfaces_active = surfaces
            with exact_blocking():
                flux_out, _, _, bf = ray_tracer.trace_rays(
                    incident_ray_directions=sun, active_heliostats_mask=mask,
                    target_area_indices=tgt, device=device,
                )
        # row 0 -> physical TOP once flipped -- see feedback_flux_bitmap_up_down_flip.md
        flux = torch.flip(flux_out[0].detach().cpu(), dims=[0])
        flux_blurred = torch.from_numpy(gaussian_filter(flux.numpy(), sigma=BLUR_SIGMA)).float()
        return flux_blurred, float(1.0 - bf.item())

    # ---------------------------------------------------------------- #
    # Per-loss computation                                                #
    # ---------------------------------------------------------------- #
    def _px_to_mrad_scale() -> tuple[float, float]:
        px_m_e = width_m / 255.0
        px_m_u = height_m / 255.0
        return px_m_e, px_m_u

    px_m_e, px_m_u = _px_to_mrad_scale()

    def focal_spot_mrad(ref: torch.Tensor, pred: torch.Tensor) -> float:
        bc_ref = get_center_of_mass(bitmaps=ref.unsqueeze(0))
        bc_pred = get_center_of_mass(bitmaps=pred.unsqueeze(0))
        e_ref_m, u_ref_m = float(bc_ref[0, 0]) * px_m_e, float(bc_ref[0, 1]) * px_m_u
        e_pred_m, u_pred_m = float(bc_pred[0, 0]) * px_m_e, float(bc_pred[0, 1]) * px_m_u
        dist_m = math.hypot(e_pred_m - e_ref_m, u_pred_m - u_ref_m)
        return dist_m / hel_dist_m * 1000.0

    def pixel_raw(ref: torch.Tensor, pred: torch.Tensor) -> float:
        r = ref.clamp_min(0.0)
        p = pred.clamp_min(0.0)
        r = r / r.sum().clamp_min(1e-12)
        p = p / p.sum().clamp_min(1e-12)
        return float(((p - r) ** 2).sum())

    def contour_raw_and_chamfer(ref: torch.Tensor, pred: torch.Tensor) -> tuple[float, float | None]:
        gt = build_contour_ground_truth(
            ref.unsqueeze(0), extractor, bitmap_res, scenario.solar_tower, tgt, torch.device("cpu"),
        )
        total, _ = wortberg(
            pred.unsqueeze(0), gt.contours, gt.distance_maps, gt.com_enu,
            tgt, bitmap_res, scenario.solar_tower, torch.device("cpu"),
        )
        raw = float(total[0])

        pred_c = extractor(pred.unsqueeze(0))
        ref_bin = (gt.contours[0].numpy() > extractor.tau)
        pred_bin = (pred_c[0].numpy() > extractor.tau)
        if not ref_bin.any() or not pred_bin.any():
            return raw, None
        d_to_ref = distance_transform_edt(~ref_bin)
        d_to_pred = distance_transform_edt(~pred_bin)
        chamfer_px = 0.5 * (float(d_to_ref[pred_bin].mean()) + float(d_to_pred[ref_bin].mean()))
        chamfer_m = chamfer_px * 0.5 * (px_m_e + px_m_u)
        return raw, chamfer_m / hel_dist_m * 1000.0

    def projection_raw_and_cdf_mrad(ref: torch.Tensor, pred: torch.Tensor) -> tuple[float, float]:
        raw = float(projection(pred.unsqueeze(0), ref.unsqueeze(0))[0])

        ref_n = projection._normalize_image(ref.unsqueeze(0))
        pred_n = projection._normalize_image(pred.unsqueeze(0))
        w1_terms = []
        for scale in projection.scales:
            ref_s = F.adaptive_avg_pool2d(ref_n.unsqueeze(1), (scale, scale)).squeeze(1)
            pred_s = F.adaptive_avg_pool2d(pred_n.unsqueeze(1), (scale, scale)).squeeze(1)
            for direction, spacing_m in (("e", width_m / scale), ("u", height_m / scale)):
                p_ref = projection._normalize_projection(projection._projection(ref_s, scale, direction))
                p_pred = projection._normalize_projection(projection._projection(pred_s, scale, direction))
                diff = p_pred.cumsum(dim=-1)[..., :-1] - p_ref.cumsum(dim=-1)[..., :-1]
                w1_m = spacing_m * float(diff.abs().sum())
                w1_terms.append(w1_m)
        w1_mrad = float(np.mean(w1_terms)) / hel_dist_m * 1000.0
        return raw, w1_mrad

    # ---------------------------------------------------------------- #
    # Run                                                                 #
    # ---------------------------------------------------------------- #
    samples = sunrise_noon_sunset_candidates()
    out_dir = default_out_dir(HELIOSTAT_ID, "loss_blocking_sensitivity")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for pose_label in POSE_LABELS:
        candidates = samples[pose_label]
        sun_record = candidates[0]
        sun = torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float, device=device).view(1, 4)
        for fallback in candidates[1:]:
            if _probe_reachable(sun):
                break
            log.warning(f"[{pose_label}] sample {sun_record['sample_id']} unreachable for {HELIOSTAT_ID}, "
                        f"falling back to sample {fallback['sample_id']}")
            sun_record = fallback
            sun = torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float, device=device).view(1, 4)
        log.info(f"=== pose={pose_label}  az={sun_record['sun_azimuth_deg']:.0f}  el={sun_record['sun_elevation_deg']:.0f} ===")

        blocker_rows = identify_blockers(scenario, hg, hel_idx, sun[0], target_index, aim_point, device)
        blocker_names = [hg.names[r] for r in blocker_rows]
        log.info(f"[{pose_label}] blockers (identify_blockers): {blocker_names}")

        tilts = np.linspace(1.0, 0.0, N_STEPS)
        ref_flux, ref_bf = _render(sun, tilt=1.0, seed=7)
        ref_flux_noise, _ = _render(sun, tilt=1.0, seed=13)  # independent MC draw, same everything else

        noise_floor = {
            "focal_spot_mrad": focal_spot_mrad(ref_flux, ref_flux_noise),
            "pixel_raw": pixel_raw(ref_flux, ref_flux_noise),
        }
        c_raw, c_cham = contour_raw_and_chamfer(ref_flux, ref_flux_noise)
        noise_floor["contour_raw"], noise_floor["contour_chamfer_mrad"] = c_raw, c_cham
        p_raw, p_w1 = projection_raw_and_cdf_mrad(ref_flux, ref_flux_noise)
        noise_floor["projection_raw"], noise_floor["projection_cdf_mrad"] = p_raw, p_w1
        log.info(f"[{pose_label}] noise floor: {noise_floor}")

        records = []
        for tilt in tilts:
            flux, bf = _render(sun, tilt=float(tilt))
            rec = {"tilt": float(tilt), "blocked_fraction": bf, "kind": "tilt"}
            rec["focal_spot_mrad"] = focal_spot_mrad(ref_flux, flux)
            rec["pixel_raw"] = pixel_raw(ref_flux, flux)
            rec["contour_raw"], rec["contour_chamfer_mrad"] = contour_raw_and_chamfer(ref_flux, flux)
            rec["projection_raw"], rec["projection_cdf_mrad"] = projection_raw_and_cdf_mrad(ref_flux, flux)
            records.append(rec)
            log.info(f"[{pose_label}] tilt={tilt:.2f} bf={bf*100:.1f}%  "
                      f"focal={rec['focal_spot_mrad']:.3f}mrad  pixel={rec['pixel_raw']:.4f}  "
                      f"contour_raw={rec['contour_raw']:.4f} cham={rec['contour_chamfer_mrad']}  "
                      f"proj_raw={rec['projection_raw']:.4f} w1={rec['projection_cdf_mrad']:.3f}mrad")

        flux_aimed, bf_aimed = _render(sun, tilt=None)
        aimed_rec = {"tilt": None, "blocked_fraction": bf_aimed, "kind": "aimed"}
        aimed_rec["focal_spot_mrad"] = focal_spot_mrad(ref_flux, flux_aimed)
        aimed_rec["pixel_raw"] = pixel_raw(ref_flux, flux_aimed)
        aimed_rec["contour_raw"], aimed_rec["contour_chamfer_mrad"] = contour_raw_and_chamfer(ref_flux, flux_aimed)
        aimed_rec["projection_raw"], aimed_rec["projection_cdf_mrad"] = projection_raw_and_cdf_mrad(ref_flux, flux_aimed)
        log.info(f"[{pose_label}] AIMED bf={bf_aimed*100:.1f}%  {aimed_rec}")

        all_results[pose_label] = {
            "sun_azimuth_deg": sun_record["sun_azimuth_deg"], "sun_elevation_deg": sun_record["sun_elevation_deg"],
            "noise_floor": noise_floor, "records": records, "aimed": aimed_rec,
            "blocker_names": blocker_names,
        }

    with open(out_dir / "loss_blocking_sensitivity.json", "w") as f:
        json.dump(all_results, f, indent=2)
    log.info(f"wrote {out_dir / 'loss_blocking_sensitivity.json'}")

    _plot(all_results, out_dir)


def _plot(all_results: dict, out_dir: pathlib.Path) -> None:
    loss_keys_raw = ["focal_spot_mrad", "pixel_raw", "contour_raw", "projection_raw"]
    loss_labels = {"focal_spot_mrad": "focal_spot", "pixel_raw": "pixel", "contour_raw": "contour", "projection_raw": "projection"}
    mrad_keys = ["focal_spot_mrad", "contour_chamfer_mrad", "projection_cdf_mrad"]
    mrad_labels = {"focal_spot_mrad": "focal_spot", "contour_chamfer_mrad": "contour (Chamfer)", "projection_cdf_mrad": "projection (CDF/W1)"}
    colors = {"focal_spot": "#2e86ab", "pixel": "#c9a227", "contour": "#e07a5f", "projection": "#8e5ea2"}

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for col, pose_label in enumerate(all_results):
        res = all_results[pose_label]
        records = res["records"]
        bf = np.array([r["blocked_fraction"] for r in records]) * 100

        ax = axes[0, col]
        for key in loss_keys_raw:
            vals = np.array([r[key] for r in records], dtype=float)
            denom = vals[-1] if abs(vals[-1]) > 1e-12 else vals[np.argmax(np.abs(vals))]
            norm = vals / denom if abs(denom) > 1e-12 else vals
            ax.plot(bf, norm, "-o", ms=4, label=loss_labels[key], color=colors[loss_labels[key]])
        aimed_bf = res["aimed"]["blocked_fraction"] * 100
        ax.axvline(aimed_bf, color="0.4", linestyle=":", label=f"aimed-at-receiver ({aimed_bf:.1f}% blocked)")
        ax.axhline(0, color="0.7", linewidth=0.7)
        ax.set_title(f"{pose_label}: normalized to value @ max blocking\n"
                     f"az={res['sun_azimuth_deg']:.0f} el={res['sun_elevation_deg']:.0f}")
        ax.set_xlabel("blocked fraction of rays [%]")
        ax.set_ylabel("loss / loss(max blocking)")
        ax.legend(fontsize=8)

        ax = axes[1, col]
        for key in mrad_keys:
            vals = [r[key] for r in records]
            xs = [b for b, v in zip(bf, vals) if v is not None]
            ys = [v for v in vals if v is not None]
            ax.plot(xs, ys, "-o", ms=4, label=mrad_labels[key], color=colors[mrad_labels[key].split(" ")[0]])
            nf = res["noise_floor"].get(key)
            if nf is not None:
                ax.axhline(nf, color=colors[mrad_labels[key].split(" ")[0]], linestyle="--", linewidth=0.8, alpha=0.5)
        ax.axvline(aimed_bf, color="0.4", linestyle=":")
        ax.set_title(f"{pose_label}: apparent error (mrad)\ndashed = MC noise floor (zero blocking)")
        ax.set_xlabel("blocked fraction of rays [%]")
        ax.set_ylabel("apparent error [mrad]")
        ax.legend(fontsize=8)

    fig.suptitle("BA72 (real surface): loss sensitivity to blocking at ZERO true pointing error", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = out_dir / "loss_blocking_sensitivity.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
