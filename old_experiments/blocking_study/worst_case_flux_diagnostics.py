"""Worst-case test-sample diagnostics: GT flux vs predicted flux, side by side,
plus their difference, plus WHERE each one's "aim" actually lands.

For each of the N worst test samples (by centroid mrad, i.e. worst matching
ray-traced flux), shows three panels:
  1. Ground-truth flux, with the GT centroid marked (X) and the model's
     DIRECTION-ONLY predicted landing point marked (+) -- the same kinematic
     comparison `direction_mrad` measures, made spatial.
  2. Predicted flux (ray-traced through the loaded kinematics, oriented from
     the sample's recorded motors), with the same two markers.
  3. GT - predicted difference map (diverging: red = GT has flux there that
     the prediction misses, blue = the reverse).

Title per sample reports centroid_mrad, direction_mrad, AND the direction
error converted to metres at this heliostat's distance (mrad * distance_m /
1000) -- the same physical quantity in a form that matches "how far off, in
the real world" rather than an angle.

Supports REAL PAINT data (the original case -- BA72's oddly-bad Stage-1
baseline vs. AY37's normal one) AND synthetic (--data-mode synthetic) test
splits, and either a Stage-1 whole-tensor checkpoint (--checkpoint) or a
Stage-2 per-heliostat kinematic_parameters.json (--stage2-json). With
--blocking (+ --blocker-names, --fixed-tilt) the forward pass matches
train.py's own blocking-aware `_eval_test` exactly (same
`forward_pass_blocking` call, same fixed-tilt neighbour convention) so the
plotted flux/errors reproduce a blocking arm's own reported numbers. Reuses
train.py's own private loaders/helpers directly rather than re-deriving them.

Three markers, all in bitmap-pixel space:
  * GT centroid (X) -- from the direction to the sample's recorded centroid.
  * predicted direction (+) -- kinematic-only (motors -> normal -> reflected
    direction), no ray tracing, no surface. This is what `direction_mrad`
    measures.
  * predicted flux centroid (o) -- the actual centroid of the ray-traced
    predicted flux image (what `centroid_mrad` measures; can differ from the
    direction marker once mirror-surface/blocking effects are in play).
Two dashed connector lines annotate the two distances: GT<->direction
(= direction_mrad) and GT<->predicted-centroid (= centroid_mrad).

Usage
-----
    python worst_case_flux_diagnostics.py --heliostat-id AY37 \\
        --scenario scenarios/neighbourhoods/AY37/scenario_ideal.h5 \\
        --checkpoint outputs/new_mapping_function/ay37_real_data_ideal/stage1_only/stage1_checkpoint.pt \\
        --n-worst 5 --out-suffix ideal_stage1

    python worst_case_flux_diagnostics.py --heliostat-id AY37 --data-mode synthetic \\
        --scenario scenarios/neighbourhoods/AY37/scenario_ideal.h5 \\
        --dataset-dir datasets/synthetic/ay37_occlusion_ideal/tilt_000/dataset \\
        --stage2-json outputs/new_mapping_function/ay37_occlusion_ideal/stage2_arms/blocking_on_vertical/kinematic_parameters.json \\
        --blocking --blocker-names AW37,AX36,AX37 --fixed-tilt 0.0 \\
        --n-worst 3 --out-suffix blocking_on_vertical
"""

from __future__ import annotations

import argparse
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

from artist.util import get_device, set_logger_config  # noqa: E402
from utils.synth_data import apply_perturbations  # noqa: E402

import config as cfg  # noqa: E402
import train as tr  # noqa: E402
from blocking_utils import apply_stage1_checkpoint, apply_stage2_json, forward_pass_blocking, one_hot_mask  # noqa: E402

log = logging.getLogger(__name__)
_ROOT = _here.parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heliostat-id", required=True)
    parser.add_argument("--scenario", required=True, help="path relative to master-thesis/, or absolute")
    parser.add_argument("--checkpoint", help="stage1_checkpoint.pt (Stage-1 format), same path convention")
    parser.add_argument("--stage2-json", help="kinematic_parameters.json (Stage-2 format); alternative to --checkpoint")
    parser.add_argument("--data-mode", choices=["real", "synthetic"], default="real")
    parser.add_argument("--dataset-dir", help="required when --data-mode synthetic; path relative to master-thesis/ or absolute")
    parser.add_argument("--blocking", action="store_true", help="match train.py's blocking-aware _eval_test forward pass")
    parser.add_argument("--blocker-names", help="comma-separated heliostat names, e.g. AW37,AX36,AX37 (only needed with --fixed-tilt)")
    parser.add_argument("--fixed-tilt", type=float, default=None, help="0=vertical/max-block .. 1=horizontal/stow, for --blocker-names rows")
    parser.add_argument("--blocker-target-name", default=None,
                         help="e.g. 'receiver' -- aim EVERY group member at this target (cfg.BLOCKER_TARGET_NAME "
                              "convention) instead of each sample's own target; combine with --fixed-tilt/"
                              "--blocker-names to still override specific rows to a fixed tilt on top")
    parser.add_argument("--sunshape-std-mrad", type=float, default=None,
                         help="override the scenario's sunshape std (mrad) -- match whatever the arm being "
                              "diagnosed was actually trained with, or the render won't reproduce its flux")
    parser.add_argument("--benchmark", default="benchmark_split-balanced_train-50_validation-20")
    parser.add_argument("--n-worst", type=int, default=5)
    parser.add_argument("--select", choices=["worst", "medium", "best"], default="worst",
                        help="worst = N largest centroid_mrad; best = N smallest; "
                             "medium = N closest to the median.")
    parser.add_argument(
        "--sample-indices",
        type=int,
        nargs="+",
        help="Explicit test-split sample indices to render; overrides --select and --n-worst.",
    )
    parser.add_argument("--surface-points", type=int, default=100)
    parser.add_argument("--rays", type=int, default=10)
    parser.add_argument("--out-suffix", required=True, help="output folder name suffix, e.g. 'ideal_stage1'")
    args = parser.parse_args()

    def _resolve(p: str) -> pathlib.Path:
        pp = pathlib.Path(p)
        return pp if pp.is_absolute() else _ROOT / pp

    if not args.checkpoint and not args.stage2_json:
        parser.error("give --checkpoint or --stage2-json")
    if args.checkpoint and args.stage2_json:
        parser.error(
            "--checkpoint and --stage2-json are mutually exclusive: a Stage-2 "
            "kinematic_parameters.json's deltas are relative to the IDEAL/nominal "
            "scenario (verified empirically), not to whatever checkpoint Stage 2 was "
            "actually seeded from -- stacking a Stage-1 checkpoint underneath double-counts "
            "and silently produces wildly wrong kinematics. Use --stage2-json alone on a "
            "fresh scenario for a Stage-2 result; use --checkpoint alone for a Stage-1 result "
            "(or a Stage-2 stage2_checkpoint.pt, which is whole-tensor format like Stage-1)."
        )
    if args.data_mode == "synthetic" and not args.dataset_dir:
        parser.error("--data-mode synthetic requires --dataset-dir")
    if args.blocking and not args.blocker_names and not args.blocker_target_name:
        parser.error("--blocking requires --blocker-names (fixed-tilt mode) and/or --blocker-target-name (receiver mode)")
    if args.fixed_tilt is not None and not args.blocker_names:
        parser.error("--fixed-tilt requires --blocker-names")

    scenario_path = _resolve(args.scenario)
    heliostat_id = args.heliostat_id

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    out_dir = (
        _ROOT / "outputs" / "new_mapping_function" / "blocking_study" / "worst_case_diagnostics"
        / f"{heliostat_id}_{args.out_suffix}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    import h5py
    from artist.scenario.scenario import Scenario
    with h5py.File(scenario_path) as fh:
        scenario = Scenario.load_scenario_from_hdf5(
            scenario_file=fh, device=device,
            number_of_surface_points_per_facet=torch.tensor([args.surface_points, args.surface_points]),
        )
    scenario.set_number_of_rays(args.rays)
    if args.sunshape_std_mrad is not None:
        from artist.scene.sun import Sun
        old_sun = scenario.light_sources.light_source_list[0]
        old_cov = old_sun.distribution_parameters.get("covariance")
        new_cov = (args.sunshape_std_mrad / 1000.0) ** 2
        scenario.light_sources.light_source_list[0] = Sun(
            number_of_rays=old_sun.number_of_rays,
            distribution_parameters={"distribution_type": "normal", "mean": 0.0, "covariance": new_cov},
            device=device,
        )
        log.info(
            f"Sunshape override: std {(old_cov ** 0.5 * 1000) if old_cov else float('nan'):.3f} "
            f"-> {args.sunshape_std_mrad:.3f} mrad"
        )
    hg = scenario.heliostat_field.heliostat_groups[0]
    hel_idx = hg.names.index(heliostat_id)
    n_hel = hg.number_of_heliostats
    kinematic = hg.kinematics

    if args.checkpoint:
        checkpoint_path = _resolve(args.checkpoint)
        apply_stage1_checkpoint(kinematic, checkpoint_path, heliostat_id, device)
        log.info(f"Loaded checkpoint (whole-tensor format): {checkpoint_path}")
    else:
        stage2_json_path = _resolve(args.stage2_json)
        apply_stage2_json(kinematic, stage2_json_path, hel_idx, device)
        log.info(f"Loaded Stage-2 json (deltas from ideal/nominal): {stage2_json_path}")

    if args.data_mode == "synthetic":
        cfg.DATA_MODE = "synthetic"
        cfg.USE_FIXED_SPLIT = True
        dataset_dir = _resolve(args.dataset_dir)
        _, _, test_data, _ = tr._load_fixed_split_synthetic(
            heliostat_id, dataset_dir, cfg, hg, scenario, device, hel_idx=hel_idx, n_hel=n_hel,
        )
    else:
        cfg.DATA_MODE = "real"
        cfg.USE_FIXED_SPLIT = True
        cfg.BENCHMARK_NAME = args.benchmark
        cfg.BENCHMARK_CSV = _ROOT / "datasets" / "paint" / "splits" / f"{args.benchmark}.csv"
        cfg.CALIBRATION_DIR = _ROOT / "datasets" / "paint" / args.benchmark / "calibration_properties"
        cfg.REAL_FLUX_DIR = _ROOT / "datasets" / "paint" / args.benchmark / "flux_image"
        _, _, test_data, _ = tr._load_fixed_split_real(
            heliostat_id, cfg, hg, scenario, device, hel_idx=hel_idx, n_hel=n_hel,
        )
    if test_data is None:
        raise RuntimeError(f"{heliostat_id}: no test data (data-mode={args.data_mode})")
    test_flux, test_centroids, test_rays, test_motor_pos, test_active_mask, test_target_mask = test_data
    n_test = test_flux.shape[0]
    log.info(f"{n_test} test samples")

    hel_pos = hg.positions[hel_idx, :3].float()
    tower_ref = scenario.solar_tower.target_areas[0].centers[:, :3].float().mean(dim=0)
    hel_dist_m = float(torch.norm(hel_pos - tower_ref.to(device)).item())

    bpd = kinematic._base_position_deviation.detach() if hasattr(kinematic, "_base_position_deviation") \
        else torch.zeros(n_hel, 3, device=device)

    if args.blocking:
        fixed_tilt_rows = [hg.names.index(n) for n in args.blocker_names.split(",")] if args.blocker_names else None
        target_index_override = (
            int(scenario.solar_tower.target_name_to_index[args.blocker_target_name])
            if args.blocker_target_name else None
        )
        log.info(
            f"Blocking ON: fixed_tilt_rows={fixed_tilt_rows} (tilt={args.fixed_tilt})  "
            f"blocker_target={args.blocker_target_name!r} (index={target_index_override})"
        )
        with torch.no_grad():
            pred_cents, pred_flux, _blocked_fracs = forward_pass_blocking(
                scenario, hg, hel_idx, test_rays, test_target_mask, device,
                motor_positions=test_motor_pos, base_pos_delta=bpd,
                fixed_tilt_rows=fixed_tilt_rows, fixed_tilt=args.fixed_tilt,
                target_index_override=target_index_override,
            )
    else:
        with torch.no_grad():
            pred_cents, pred_flux = tr._forward_pass(
                scenario, hg, test_rays, test_active_mask, test_target_mask, bpd, device,
                motor_positions=test_motor_pos,
            )

    errs_centroid_mrad = (
        torch.norm(pred_cents[:, :3] - test_centroids[:, :3], dim=1) / hel_dist_m * 1000
    ).cpu().numpy()
    errs_direction_mrad = tr._direction_error_mrad(
        kinematic, hg, test_motor_pos, test_rays, test_centroids, test_active_mask, bpd, device,
    )
    errs_m = errs_centroid_mrad * hel_dist_m / 1000.0
    errs_direction_m = errs_direction_mrad * hel_dist_m / 1000.0

    # ---- direction-only predicted landing point, and the GT landing point,
    #      both via the same intersection helper so their pixel coordinates
    #      are directly comparable.
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=test_active_mask, device=device)
        rep = bpd.repeat_interleave(test_active_mask, dim=0)
        pad = torch.zeros(rep.shape[0], 1, device=device)
        kinematic.active_heliostat_positions = (
            kinematic.active_heliostat_positions + torch.cat([rep, pad], dim=1)
        )
        origins = kinematic.active_heliostat_positions[:, :3]
        normal = tr._concentrator_normal_from_motors(kinematic, test_motor_pos, device)
        d_in = torch.nn.functional.normalize(test_rays[:, :3].to(device), dim=-1)
        reflected = torch.nn.functional.normalize(
            d_in - 2 * (d_in * normal).sum(-1, keepdim=True) * normal, dim=-1
        )
        measured = torch.nn.functional.normalize(
            test_centroids[:, :3].to(device) - origins, dim=-1
        )
    bh, bw = pred_flux.shape[-2], pred_flux.shape[-1]
    pred_px = tr._intersect_directions_with_target(origins, reflected, scenario, test_target_mask, bh, bw, device)
    gt_px = tr._intersect_directions_with_target(origins, measured, scenario, test_target_mask, bh, bw, device)

    # Synthetic data retains the exact kinematic perturbation used to create
    # every flux image. Replay it in a separate scenario, so the GT normal is
    # independent of the measured flux centroid (and unavailable for real data).
    true_px = None
    true_normal_error_mrad = None
    true_normal_landing_error_mrad = None
    if args.data_mode == "synthetic":
        pert_tensors = tr._load_perturbations(dataset_dir, heliostat_id, device)
        if pert_tensors is not None:
            with h5py.File(scenario_path) as fh:
                true_scenario = Scenario.load_scenario_from_hdf5(
                    scenario_file=fh,
                    device=device,
                    number_of_surface_points_per_facet=torch.tensor(
                        [args.surface_points, args.surface_points]
                    ),
                )
            true_hg = true_scenario.heliostat_field.heliostat_groups[0]
            true_kinematic = true_hg.kinematics
            apply_perturbations(true_kinematic, pert_tensors, device)
            true_hg.activate_heliostats(
                active_heliostats_mask=test_active_mask, device=device
            )
            true_base = pert_tensors["base_position"].repeat_interleave(
                test_active_mask, dim=0
            )
            true_kinematic.active_heliostat_positions = (
                true_kinematic.active_heliostat_positions
                + torch.cat(
                    [true_base, torch.zeros(true_base.shape[0], 1, device=device)],
                    dim=1,
                )
            )
            true_origins = true_kinematic.active_heliostat_positions[:, :3]
            true_normal = tr._concentrator_normal_from_motors(
                true_kinematic, test_motor_pos, device
            )
            true_reflected = torch.nn.functional.normalize(
                d_in - 2 * (d_in * true_normal).sum(-1, keepdim=True) * true_normal,
                dim=-1,
            )
            true_px = tr._intersect_directions_with_target(
                true_origins,
                true_reflected,
                true_scenario,
                test_target_mask,
                bh,
                bw,
                device,
            )
            normal_cross = torch.linalg.cross(normal.double(), true_normal.double(), dim=-1).norm(dim=-1)
            normal_dot = (normal.double() * true_normal.double()).sum(dim=-1)
            true_normal_error_mrad = (
                torch.atan2(normal_cross, normal_dot) * 1000.0
            ).cpu().numpy()
            landing_cross = torch.linalg.cross(
                reflected.double(), true_reflected.double(), dim=-1
            ).norm(dim=-1)
            landing_dot = (reflected.double() * true_reflected.double()).sum(dim=-1)
            true_normal_landing_error_mrad = (
                torch.atan2(landing_cross, landing_dot) * 1000.0
            ).cpu().numpy()

    ranked = np.argsort(-errs_centroid_mrad)  # worst (largest) first
    n = len(ranked)
    if args.sample_indices is not None:
        invalid = [index for index in args.sample_indices if index < 0 or index >= n]
        if invalid:
            parser.error(f"test-split sample index out of range [0, {n - 1}]: {invalid}")
        order = np.asarray(args.sample_indices, dtype=int)
    elif args.select == "worst":
        order = ranked[: args.n_worst]
    elif args.select == "best":
        order = ranked[-args.n_worst:][::-1]  # smallest error first within the "best" group
    else:  # medium: the n_worst ranks straddling the median
        mid = n // 2
        half = args.n_worst // 2
        lo = max(0, mid - half)
        order = ranked[lo: lo + args.n_worst]
    log.info(f"{args.select} {len(order)} by centroid mrad: {[int(i) for i in order]}")

    import json
    errors_path = out_dir.parent / f"{heliostat_id}_{args.out_suffix}_all_errors.json"
    errors_path.write_text(json.dumps({
        "heliostat_id": heliostat_id, "hel_dist_m": hel_dist_m,
        "centroid_mrad": errs_centroid_mrad.tolist(), "direction_mrad": errs_direction_mrad.tolist(),
        "centroid_m": errs_m.tolist(), "direction_m": errs_direction_m.tolist(),
        "normal_to_true_mrad": (
            None if true_normal_error_mrad is None else true_normal_error_mrad.tolist()
        ),
        "normal_landing_to_true_mrad": (
            None
            if true_normal_landing_error_mrad is None
            else true_normal_landing_error_mrad.tolist()
        ),
    }, indent=2))
    log.info(f"wrote {errors_path}")

    for rank, i in enumerate(order):
        gt = test_flux[i].detach().cpu().numpy()
        pr = pred_flux[i].detach().cpu().numpy()
        pr_centroid_px = tr._bitmap_centroid(pred_flux[i].detach())
        # GT (real camera flux) is normalized to max=1 by the loader; predicted
        # (ray-traced) flux is in raw physical intensity units -- NOT comparable
        # 1:1. Display each on its own scale; for the diff, put both on a
        # sum-normalized (shape-only, unit-free) basis first so the difference
        # reflects a real shape/position mismatch, not an arbitrary unit gap.
        gt_vmax = float(gt.max()) or 1.0
        pr_vmax = float(pr.max()) or 1.0
        gt_shape = gt / (gt.sum() or 1.0)
        pr_shape = pr / (pr.sum() or 1.0)
        diff = gt_shape - pr_shape
        dmax = float(np.abs(diff).max()) or 1.0

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        def _mark(ax):
            if gt_px[i] is not None:
                ax.scatter(*gt_px[i], marker="x", s=110, c="deepskyblue", linewidths=2.4, zorder=6,
                           label="GT centroid")
            if pred_px[i] is not None:
                ax.scatter(*pred_px[i], marker="+", s=140, c="lime", linewidths=2.4, zorder=6,
                           label="predicted direction")
            if true_px is not None and true_px[i] is not None:
                ax.scatter(*true_px[i], marker="*", s=130, c="red", edgecolors="white", linewidths=0.8,
                           zorder=7, label="GT perturbed-kinematic landing")
            if pr_centroid_px[0] is not None:
                ax.scatter(*pr_centroid_px, marker="o", s=70, facecolors="none", edgecolors="magenta",
                           linewidths=2.2, zorder=6, label="predicted flux centroid")
            if gt_px[i] is not None and pred_px[i] is not None:
                ax.plot([gt_px[i][0], pred_px[i][0]], [gt_px[i][1], pred_px[i][1]],
                        color="lime", lw=1.1, alpha=0.8, zorder=5)
            if gt_px[i] is not None and pr_centroid_px[0] is not None:
                ax.plot([gt_px[i][0], pr_centroid_px[0]], [gt_px[i][1], pr_centroid_px[1]],
                        color="magenta", lw=1.1, alpha=0.8, zorder=5)
            if true_px is not None and true_px[i] is not None and pred_px[i] is not None:
                ax.plot([true_px[i][0], pred_px[i][0]], [true_px[i][1], pred_px[i][1]],
                        color="red", lw=1.5, ls="--", alpha=0.9, zorder=5)

        im0 = axes[0, 0].imshow(gt, cmap="inferno", origin="upper", vmin=0, vmax=gt_vmax)
        _mark(axes[0, 0])
        axes[0, 0].set_title("Ground-truth flux")
        fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

        im1 = axes[0, 1].imshow(pr, cmap="inferno", origin="upper", vmin=0, vmax=pr_vmax)
        _mark(axes[0, 1])
        axes[0, 1].set_title("Predicted ray-traced flux")
        fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

        marker_points = [point for point in (gt_px[i], pred_px[i], pr_centroid_px) if point[0] is not None]
        if true_px is not None and true_px[i] is not None:
            marker_points.append(true_px[i])
        center = np.mean(np.asarray(marker_points), axis=0)
        half_width = max(25.0, max(np.max(np.abs(np.asarray(point) - center)) for point in marker_points) + 18.0)
        for ax, image, vmax, title in (
            (axes[1, 0], gt, gt_vmax, "Zoom: ground-truth flux"),
            (axes[1, 1], pr, pr_vmax, "Zoom: predicted flux"),
        ):
            ax.imshow(image, cmap="inferno", origin="upper", vmin=0, vmax=vmax)
            _mark(ax)
            ax.set_xlim(center[0] - half_width, center[0] + half_width)
            ax.set_ylim(center[1] + half_width, center[1] - half_width)
            ax.set_title(title)

        for ax in axes.flat:
            ax.set_xlabel("bitmap e [px]"); ax.set_ylabel("bitmap u [px]")
        axes[0, 0].legend(loc="upper right", fontsize=6.5, framealpha=0.85)

        fig.suptitle(
            f"{heliostat_id}, test sample {int(i)} ({args.select} {rank + 1}/{len(order)}) -- "
            f"centroid {errs_centroid_mrad[i]:.2f} mrad ({errs_m[i]:.3f} m)  |  "
            f"direction {errs_direction_mrad[i]:.2f} mrad ({errs_direction_m[i]:.3f} m)"
            + ("  |  normal→true " f"{true_normal_error_mrad[i]:.2f} mrad" if true_normal_error_mrad is not None else ""),
            fontsize=12.5,
        )
        fig.text(
            0.18,
            0.02,
            "Direction-only landing error\n"
            f"{errs_direction_mrad[i]:.2f} mrad  ·  {errs_direction_m[i]:.3f} m",
            ha="center",
            va="center",
            fontsize=9,
            color="#1a7f37",
            bbox=dict(boxstyle="round,pad=0.55", fc="#f1faf3", ec="#1a7f37", lw=1.2),
        )
        fig.text(
            0.82,
            0.02,
            "Ray-traced flux-centroid error\n"
            f"{errs_centroid_mrad[i]:.2f} mrad  ·  {errs_m[i]:.3f} m",
            ha="center",
            va="center",
            fontsize=9,
            color="#a3007d",
            bbox=dict(boxstyle="round,pad=0.55", fc="#fff3fc", ec="#a3007d", lw=1.2),
        )
        if true_normal_error_mrad is not None:
            true_landing_m = true_normal_landing_error_mrad[i] * hel_dist_m / 1000.0
            fig.text(
                0.50,
                0.02,
                "True-normal error (model normal ↔ GT perturbed normal)\n"
                f"{true_normal_error_mrad[i]:.2f} mrad angle  ·  "
                f"{true_landing_m:.3f} m landing separation",
                ha="center",
                va="center",
                fontsize=9,
                color="#b42318",
                bbox=dict(boxstyle="round,pad=0.55", fc="#fff5f4", ec="#b42318", lw=1.2),
            )
        fig.tight_layout(rect=(0, 0.08, 1, 0.93))
        out_path = out_dir / f"{args.select}_{rank + 1:02d}_sample{int(i):03d}.png"
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        print(f"wrote {out_path}  centroid={errs_centroid_mrad[i]:.2f}mrad  direction={errs_direction_mrad[i]:.2f}mrad")

    print(f"\nAll {n_test} test samples, centroid mrad: mean={errs_centroid_mrad.mean():.3f} "
          f"median={np.median(errs_centroid_mrad):.3f}  max={errs_centroid_mrad.max():.3f}")
    print(f"All {n_test} test samples, direction mrad: mean={errs_direction_mrad.mean():.3f} "
          f"median={np.median(errs_direction_mrad):.3f}  max={errs_direction_mrad.max():.3f}")


if __name__ == "__main__":
    main()
