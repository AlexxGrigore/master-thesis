"""Does an image-based loss recover the true aim point more accurately than
the raw centroid?

For each sun-position sample, render the MEASURED flux (real deflectometry
surface, nominal/zero-error kinematics, aimed exactly at the TRUE aim point --
so ground truth is known exactly, by construction). Then recover an estimate
of that aim point three ways, all applied to the SAME measured flux:

  centroid   -- closed form: the flux's own center of mass (this is exactly
                what a centroid-loss-trained model converges to, since an
                unbiased symmetric template's predicted centroid is a linear,
                one-to-one function of its aim point).
  projection -- gradient descent: starting from an IDEAL (flat, defect-free)
                surface template aimed at a candidate point, optimize that
                aim point to minimize `MultiScaleProjectionLoss` (pure
                projection term only, no pixel term) against the measured
                flux.
  contour    -- same optimization, using `WortbergContourLoss` instead.

Since the true aim point is the origin by construction, each method's
recovered offset IS its error -- directly comparable, no proxy needed. Two
things this isolates:
  - mirror-shape-driven bias in each method's recovered position (no
    blocking): does matching the whole image shape avoid the small but real
    bias the raw centroid carries?
  - blocking-driven bias (if the heliostat has an effective real neighbour):
    an asymmetric flux (blocking removes a chunk) is the case the projection/
    contour literature specifically motivates as breaking the centroid.

The predicted (candidate) branch never models blocking, matching a realistic
blind-calibration setup where the neighbours' pose is unknown -- so under the
blocking condition, all three methods face the SAME mismatch (an unblocked
model vs. a blocked observation); the question is which one degrades least.

Usage
-----
    python aim_recovery_loss_comparison.py AA24
    python aim_recovery_loss_comparison.py AA24 --n-samples 12 --steps 60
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

from contour_loss import ContourExtractor, WortbergContourLoss, build_contour_ground_truth  # noqa: E402
from projection_loss import MultiScaleProjectionLoss  # noqa: E402
from train import _load_scenario, _one_hot_active  # noqa: E402
from validate_blocking_flux import identify_blockers, load_train_sun_positions  # noqa: E402
from blocking_utils import aimed_neighbour_surfaces  # noqa: E402
from brute_blocking import exact_blocking  # noqa: E402
from field_centroid_scatter_no_blocking import _ensure_calibration  # noqa: E402
from be25_centroid_scatter_no_blocking import ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, apply_sunshape  # noqa: E402

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]
TARGET_NAME = "solar_tower_juelich_lower"
IDEAL_SCENARIOS_DIR = _ROOT / "scenarios" / "full_field_one_heliostat_scenarios" / "ideal"
REAL_SCENARIOS_DIR = _ROOT / "scenarios" / "full_field_one_heliostat_scenarios" / "deflectometry"


def _measured_flux(scenario, hg, hel_idx, sun, target_index, aim_point, device,
                    blocking_surfaces=None, seed=7):
    """Render the observation: no_grad, optionally with real blocking applied."""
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
        if blocking_surfaces is not None:
            ray_tracer.blocking_active = True
            ray_tracer.blocking_heliostat_surfaces_active = blocking_surfaces.to(device)
            with exact_blocking():
                flux, _, _, _ = ray_tracer.trace_rays(
                    incident_ray_directions=sun.view(1, 4), active_heliostats_mask=mask,
                    target_area_indices=torch.tensor([target_index], device=device), device=device,
                )
        else:
            flux, _, _, _ = ray_tracer.trace_rays(
                incident_ray_directions=sun.view(1, 4), active_heliostats_mask=mask,
                target_area_indices=torch.tensor([target_index], device=device), device=device,
            )
    return flux, ray_tracer.bitmap_resolution


def _predicted_flux(scenario, hg, hel_idx, sun, target_index, aim_point, device, seed=7):
    """Render the candidate: GRADIENT-ENABLED w.r.t. aim_point. Never models blocking
    (a realistic blind-calibration model doesn't know the neighbours' pose)."""
    n_hel = hg.number_of_heliostats
    mask = _one_hot_active(hel_idx, 1, n_hel, device)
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
    return flux, ray_tracer.bitmap_resolution


def _centroid_enu(flux, bitmap_res, scenario, target_index, device):
    bc = get_center_of_mass(bitmaps=flux, device=device)
    return bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=bc, bitmap_resolution=bitmap_res, solar_tower=scenario.solar_tower,
        target_area_indices=torch.tensor([target_index], device=device), device=device,
    )[0, :3]


def _optimize_delta(loss_fn, kind, ideal_scenario, ideal_hg, ideal_hel_idx, sun, target_index,
                     true_aim, measured_flux_resized, bitmap_res, device, steps, lr,
                     gt_contours=None, gt_distance_maps=None, gt_com_enu=None):
    delta = torch.zeros(2, device=device, requires_grad=True)  # (east, up) metres
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        candidate_aim = true_aim.clone()
        candidate_aim[0] = candidate_aim[0] + delta[0]
        candidate_aim[2] = candidate_aim[2] + delta[1]
        pred_flux, _ = _predicted_flux(
            ideal_scenario, ideal_hg, ideal_hel_idx, sun, target_index, candidate_aim, device
        )
        if kind == "centroid":
            pred_c = _centroid_enu(pred_flux, bitmap_res, ideal_scenario, target_index, device)
            meas_c = _centroid_enu(measured_flux_resized, bitmap_res, ideal_scenario, target_index, device)
            loss = ((pred_c - meas_c) ** 2).sum()
        elif kind == "projection":
            loss = loss_fn(pred_flux, measured_flux_resized).mean()
        elif kind == "contour":
            tgt_idx_t = torch.tensor([target_index], device=device)
            total, _ = loss_fn(
                prediction=pred_flux, gt_contours=gt_contours, gt_distance_maps=gt_distance_maps,
                gt_com_enu=gt_com_enu, target_area_indices=tgt_idx_t, bitmap_resolution=bitmap_res,
                solar_tower=ideal_scenario.solar_tower, device=device,
            )
            loss = total.mean()
        else:
            raise ValueError(kind)
        loss.backward()
        opt.step()
    return delta.detach().cpu().numpy(), float(loss.detach())


def run_condition(hid, real_scenario, real_hg, real_hel_idx, ideal_scenario, ideal_hg, ideal_hel_idx,
                   target_index, aim_point, hel_dist_m, device, samples, steps, lr,
                   blockers_surfaces_fn, condition_name):
    projection_loss = MultiScaleProjectionLoss(
        scales=(16, 32, 64), scale_weights=(0.5, 0.3, 0.2), projection_weight=1.0,  # pure projection, no pixel term
        projection_delta=0.02, pixel_delta=0.02,
    )
    extractor = ContourExtractor()
    contour_loss = WortbergContourLoss(extractor, weight_coarse=1e-4, weight_gravity=0.3)

    records = []
    for i, s in enumerate(samples):
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
        blocking_surfaces = blockers_surfaces_fn(sun) if blockers_surfaces_fn is not None else None
        measured_flux, bitmap_res = _measured_flux(
            real_scenario, real_hg, real_hel_idx, sun, target_index, aim_point, device,
            blocking_surfaces=blocking_surfaces,
        )
        if float(measured_flux.sum()) <= 0.0:
            print(f"  [{condition_name}] {s['sample_id']}  UNREACHABLE -- excluded")
            continue
        measured_centroid = _centroid_enu(measured_flux, bitmap_res, real_scenario, target_index, device)
        aim_enu = aim_point[:3]
        centroid_err_mrad = float(torch.norm(measured_centroid - aim_enu) / hel_dist_m * 1000.0)
        centroid_east_mrad = float((measured_centroid[0] - aim_enu[0]) / hel_dist_m * 1000.0)
        centroid_up_mrad = float((measured_centroid[2] - aim_enu[2]) / hel_dist_m * 1000.0)

        gt = build_contour_ground_truth(
            measured_flux, extractor, bitmap_res, ideal_scenario.solar_tower,
            torch.tensor([target_index], device=device), device,
        )

        proj_delta, proj_loss = _optimize_delta(
            projection_loss, "projection", ideal_scenario, ideal_hg, ideal_hel_idx, sun, target_index,
            aim_point, measured_flux, bitmap_res, device, steps, lr,
        )
        cont_delta, cont_loss = _optimize_delta(
            contour_loss, "contour", ideal_scenario, ideal_hg, ideal_hel_idx, sun, target_index,
            aim_point, measured_flux, bitmap_res, device, steps, lr,
            gt_contours=gt.contours, gt_distance_maps=gt.distance_maps, gt_com_enu=gt.com_enu,
        )

        def _mrad(delta):
            return float(np.linalg.norm(delta) / hel_dist_m * 1000.0)

        rec = {
            "sample_id": s["sample_id"], "sun_azimuth_deg": s["sun_azimuth_deg"],
            "sun_elevation_deg": s["sun_elevation_deg"],
            "centroid_err_mrad": centroid_err_mrad, "centroid_east_mrad": centroid_east_mrad,
            "centroid_up_mrad": centroid_up_mrad,
            "projection_err_mrad": _mrad(proj_delta),
            "projection_east_mrad": float(proj_delta[0] / hel_dist_m * 1000.0),
            "projection_up_mrad": float(proj_delta[1] / hel_dist_m * 1000.0),
            "projection_final_loss": proj_loss,
            "contour_err_mrad": _mrad(cont_delta),
            "contour_east_mrad": float(cont_delta[0] / hel_dist_m * 1000.0),
            "contour_up_mrad": float(cont_delta[1] / hel_dist_m * 1000.0),
            "contour_final_loss": cont_loss,
        }
        records.append(rec)
        print(f"  [{condition_name}] [{i + 1}/{len(samples)}] {s['sample_id']}  "
              f"centroid={centroid_err_mrad:.4f}  projection={rec['projection_err_mrad']:.4f}  "
              f"contour={rec['contour_err_mrad']:.4f} mrad")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heliostat_id")
    parser.add_argument("--n-samples", type=int, default=12)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--surface-points", type=int, default=25)
    parser.add_argument("--rays", type=int, default=20)
    parser.add_argument("--predicted-surface", choices=["ideal", "deflectometry"], default="ideal",
                         help="Surface used for the PREDICTED (candidate) branch. 'ideal' (default) is the "
                              "flat/defect-free template -- the realistic blind-calibration setup, where the "
                              "model doesn't know the true mirror shape. 'deflectometry' uses the SAME real "
                              "deflectometry surface as the GT branch (a separately-loaded copy, not the same "
                              "object) -- an ablation that removes the surface-shape mismatch entirely, to check "
                              "whether an image-based loss's advantage over centroid survives even with a "
                              "perfect digital twin of the mirror, or was mostly about surface-mismatch robustness.")
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()
    hid = args.heliostat_id

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    device = torch.device("cpu")
    cfg = SimpleNamespace(SURFACE_POINTS_PER_FACET=args.surface_points)

    real_path = REAL_SCENARIOS_DIR / hid / "scenario.h5"
    if args.predicted_surface == "ideal":
        pred_path = IDEAL_SCENARIOS_DIR / hid / "scenario_ideal.h5"
    else:
        pred_path = real_path
    real_scenario, real_hg, hel_dist_m, real_hel_idx = _load_scenario(hid, cfg, device, scenario_path=real_path)
    ideal_scenario, ideal_hg, _, ideal_hel_idx = _load_scenario(hid, cfg, device, scenario_path=pred_path)
    real_scenario.set_number_of_rays(args.rays)
    ideal_scenario.set_number_of_rays(args.rays)

    sunshape_std_mrad = _ensure_calibration(hid) or ARTIST_DEFAULT_SUNSHAPE_STD_MRAD
    apply_sunshape(real_scenario, args.rays, sunshape_std_mrad, device)
    apply_sunshape(ideal_scenario, args.rays, sunshape_std_mrad, device)
    log.info(f"{hid}: sunshape std {sunshape_std_mrad:.3f} mrad, hel_dist_m={hel_dist_m:.1f}")

    target_index = real_scenario.solar_tower.target_name_to_index[TARGET_NAME]
    aim_point = real_scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=torch.tensor([target_index], device=device), device=device
    )[0]

    all_samples = load_train_sun_positions()
    idx = np.linspace(0, len(all_samples) - 1, args.n_samples).round().astype(int)
    samples = [all_samples[i] for i in sorted(set(idx.tolist()))]

    # Check whether this heliostat has any real blocker at all -- if not,
    # skip the blocking condition instead of silently reproducing no-blocking.
    noon = max(samples, key=lambda s: s["sun_elevation_deg"])
    noon_sun = torch.tensor(noon["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
    blocker_rows = identify_blockers(real_scenario, real_hg, real_hel_idx, noon_sun, target_index, aim_point, device)
    has_blockers = len(blocker_rows) > 0
    if has_blockers:
        names = [str(real_hg.names[r]) for r in blocker_rows]
        log.info(f"{hid}: {len(names)} candidate real blockers: {names}")

    def _blocking_surfaces(sun):
        full = aimed_neighbour_surfaces(real_hg, real_scenario, sun, target_index, device)
        return full[blocker_rows]

    results = {}
    print(f"\n=== {hid}: no-blocking condition ===")
    results["no_blocking"] = run_condition(
        hid, real_scenario, real_hg, real_hel_idx, ideal_scenario, ideal_hg, ideal_hel_idx,
        target_index, aim_point, hel_dist_m, device, samples, args.steps, args.lr,
        blockers_surfaces_fn=None, condition_name="no-blocking",
    )
    if has_blockers:
        print(f"\n=== {hid}: realistic-blocking condition ===")
        results["blocking"] = run_condition(
            hid, real_scenario, real_hg, real_hel_idx, ideal_scenario, ideal_hg, ideal_hel_idx,
            target_index, aim_point, hel_dist_m, device, samples, args.steps, args.lr,
            blockers_surfaces_fn=_blocking_surfaces, condition_name="blocking",
        )
    else:
        log.warning(f"{hid}: no effective real blocker found -- skipping the blocking condition")

    out_name = hid if args.predicted_surface == "ideal" else f"{hid}_predicted_deflectometry"
    out_dir = args.output_dir or (_src.parents[0] / "outputs" / "new_mapping_function" / "aim_recovery_comparison" / out_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps({
        "heliostat_id": hid, "hel_dist_m": hel_dist_m, "sunshape_std_mrad": sunshape_std_mrad,
        "n_samples": len(samples), "steps": args.steps, "lr": args.lr, "has_blockers": has_blockers,
        "predicted_surface": args.predicted_surface,
        "results": results,
    }, indent=2))
    print(f"\nWrote {out_dir / 'results.json'}")

    # ---------------------------------------------------------------- plot
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    conditions = list(results.keys())
    fig, axes = plt.subplots(1, len(conditions), figsize=(7.5 * len(conditions), 6.4), squeeze=False)
    axes = axes[0]
    methods = [("centroid", "#c44e52", "o"), ("projection", "#4c72b0", "^"), ("contour", "#55a868", "s")]

    method_names = [m for m, _, _ in methods]
    positions = np.arange(len(method_names))

    for ax, cond in zip(axes, conditions):
        recs = results[cond]
        errs = {m: np.array([r[f"{m}_err_mrad"] for r in recs]) for m, _, _ in methods}

        box_data = [errs[m] for m in method_names]
        bp = ax.boxplot(box_data, positions=positions, widths=0.32, patch_artist=True,
                         showfliers=False, zorder=3,
                         medianprops=dict(color="black", lw=1.4),
                         whiskerprops=dict(color="0.3"), capprops=dict(color="0.3"))
        for patch, (m, color, _marker) in zip(bp["boxes"], methods):
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
            patch.set_edgecolor(color)

        for m, color, marker in methods:
            x = positions[method_names.index(m)]
            ax.scatter(np.full(len(errs[m]), x), errs[m], color=color, marker=marker, s=32,
                       alpha=0.75, edgecolor="k", linewidths=0.4, zorder=4)
            ax.scatter([x], [errs[m].mean()], color=color, marker="D", s=150, edgecolor="k",
                       linewidths=1.3, zorder=6, label=f"{m} mean")

        ax.set_xticks(positions)
        ax.set_xticklabels(method_names)
        ax.set_xlim(-0.6, len(method_names) - 0.4)
        ax.set_ylabel("reflection-axis error [mrad]  (distance from TRUE reflection axis)")
        ax.set_title(f"{hid}: {cond.replace('_', ' ')} ({len(recs)} samples, paired per sample)")
        ax.grid(alpha=0.25, axis="y")
        ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
        means = ", ".join(f"{m}={errs[m].mean():.4f}" for m, _, _ in methods)
        ax.annotate(f"means (mrad): {means}", xy=(0.02, -0.1), xycoords="axes fraction",
                    fontsize=8.5, color="#555555")

    surface_note = ("predicted branch: ideal/flat template" if args.predicted_surface == "ideal"
                     else "predicted branch: SAME real deflectometry surface as GT (ablation)")
    fig.suptitle(f"{hid}: does an image-based loss predict the reflection axis more accurately than the centroid?\n"
                 f"({surface_note})",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    plot_path = out_dir / "aim_recovery_comparison.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
