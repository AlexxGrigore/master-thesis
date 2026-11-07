"""BA72: real measured (GT) flux vs. simulated no-blocking vs. simulated blocked.

One real PAINT test sample for BA72 (SAMPLE_INDEX=8, the same well-aimed
sample used in `ba72_contour_real_sample.py`), rendered with the REAL-DATA
Stage-1 kinematics and that sample's own recorded motor positions (so the
simulated pose matches the real capture exactly, via
`align_surfaces_with_motor_positions` -- not the synthetic aim-point method
the other `ba72_*_physical.py` scripts use). BA72's own neighbourhood
scenario, REAL deflectometry surface (this is a real-photo comparison, so the
ideal surface isn't meaningful here). Sunshape overridden with BA72's own
calibrated std (3.36 mrad, `ba72_sunshape_ideal_aim_calibration.py`) instead
of ARTIST's uncalibrated 2.09 mrad default -- see
feedback_realdata_flux_plots_calibrated_sunshape.md: without this, the
predicted spot renders misleadingly tighter than the real GT photo regardless
of pointing accuracy.

Writes two separate figures:
  1. ba72_gt_flux_3panel_<surface>.png -- GT measured flux, simulated
     no-blocking (AZ70/AZ71 horizontal), simulated blocked (AZ70/AZ71
     vertical), side by side.
  2. ba72_centroid_trajectory_<surface>.png -- three panels: the fully-
     blocked flux image at FULL target-plate extent with the centroid
     trajectory overlaid as the neighbour tilt sweeps horizontal -> vertical
     in `--n-steps` steps, a zoomed-in close-up of that same trajectory, and
     centroid-height-vs-blocked-fraction. Always uses the blocked flux as
     background (rather than switching between no-blocking/blocked
     backgrounds) for a single consistent reference image.
All target-plane axes in metres, `origin="lower"` (u increases upward,
bottom-left bitmap origin -- see project_artist_bitmap_to_world_u_sign_bug.md
for why NOT to use `bitmap_coordinates_to_target_coordinates` for this).

Usage
-----
    python ba72_gt_flux_blocking_comparison.py --surface real   # Deflectometry ON
    python ba72_gt_flux_blocking_comparison.py --surface ideal  # Deflectometry OFF
    python ba72_gt_flux_blocking_comparison.py --surface real --n-steps 20
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch.nn.functional as F  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent          # blocking_study/
_src = _here.parents[1]                                   # src/
_sh = _src / "one_heliostat_demo" / "single_heliostat"    # single_heliostat/
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.scene.sun import Sun  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

import config as cfg  # noqa: E402
from train import _load_fixed_split_real, _load_scenario, _one_hot_active  # noqa: E402

from blocking_utils import aimed_neighbour_surfaces  # noqa: E402
from brute_blocking import exact_blocking  # noqa: E402

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]  # master-thesis/
HELIOSTAT_ID = "BA72"
BLOCKER_NAMES = ["AZ70", "AZ71"]
TARGET_NAME = "solar_tower_juelich_lower"
BENCHMARK_NAME = "benchmark_split-balanced_train-50_validation-20"
PAINT_DIR = _ROOT / "datasets" / "paint"
NEIGHBOURHOOD_DIR = _ROOT / "scenarios" / "neighbourhoods" / HELIOSTAT_ID
STAGE1_CHECKPOINT = (
    _ROOT / "outputs" / "new_mapping_function" / "ba72_real_data" / "stage1_only"
    / "stage1_checkpoint.pt"
)
OUT_DIR = _ROOT / "outputs" / "new_mapping_function" / "ba72_occlusion" / "plots"
SAMPLE_INDEX = 8  # well-aimed test sample, per ba72_contour_real_sample.py
RENDER_SURFACE_POINTS = 50
RENDER_RAYS = 50
CALIBRATED_SUNSHAPE_STD_MRAD = 3.36  # ba72_sunshape_ideal_aim_calibration.py, bbox-threshold method
                                      # (see feedback_realdata_flux_plots_calibrated_sunshape.md --
                                      # the ARTIST-default 2.09 mrad sunshape renders real-data
                                      # predicted spots misleadingly tight vs. the real GT photo)


def load_stage1_kinematics(kinematic, device: torch.device) -> None:
    ckpt = torch.load(STAGE1_CHECKPOINT, map_location=device)
    if ckpt.get("heliostat_id") not in (None, HELIOSTAT_ID):
        raise ValueError(f"Checkpoint belongs to {ckpt.get('heliostat_id')!r}, not {HELIOSTAT_ID!r}")
    kinematic.translation_deviation_parameters.data.copy_(ckpt["translation"].to(device))
    kinematic.rotation_deviation_parameters.data.copy_(ckpt["rotation"].to(device))
    kinematic.actuators.optimizable_parameters.data.copy_(ckpt["act_angle"].to(device))
    kinematic.actuators.non_optimizable_parameters.data.copy_(ckpt["act_offset"].to(device))
    kinematic._base_position_deviation = ckpt["base_pos"].clone().to(device)


def _target_name_lookup(scenario, target_index: int) -> str:
    names = []
    for group in scenario.solar_tower.target_areas:
        names.extend(group.names)
    return names[target_index]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-steps", type=int, default=20)
    parser.add_argument("--surface", choices=["real", "ideal"], default="real",
                         help="'real' = BA72's own deflectometry-measured surface (Deflectometry ON), "
                              "'ideal' = the idealized nominal surface (Deflectometry OFF). The GT "
                              "measured-flux panel is unaffected -- it's a real photo either way; only "
                              "the two SIMULATED panels change.")
    args = parser.parse_args()

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    device = get_device()
    if not STAGE1_CHECKPOINT.exists():
        raise FileNotFoundError(f"{STAGE1_CHECKPOINT} missing -- run run_ba72_real_data_stage1.py first.")

    scenario_path = NEIGHBOURHOOD_DIR / ("scenario.h5" if args.surface == "real" else "scenario_ideal.h5")
    surface_label = "ON" if args.surface == "real" else "OFF"

    cfg.DATA_MODE = "real"
    cfg.USE_FIXED_SPLIT = True
    cfg.BENCHMARK_NAME = BENCHMARK_NAME
    cfg.BENCHMARK_CSV = PAINT_DIR / "splits" / f"{BENCHMARK_NAME}.csv"
    cfg.CALIBRATION_DIR = PAINT_DIR / BENCHMARK_NAME / "calibration_properties"
    cfg.REAL_FLUX_DIR = PAINT_DIR / BENCHMARK_NAME / "flux_image"
    cfg.SURFACE_POINTS_PER_FACET = RENDER_SURFACE_POINTS

    scenario, hg, hel_dist_m, hel_idx = _load_scenario(HELIOSTAT_ID, cfg, device, scenario_path=scenario_path)
    n_hel = hg.number_of_heliostats
    blocker_rows = [hg.names.index(b) for b in BLOCKER_NAMES]
    load_stage1_kinematics(hg.kinematics, device)
    log.info(f"Loaded real-data Stage-1 checkpoint {STAGE1_CHECKPOINT}")

    train_data, val_data, test_data, _ = _load_fixed_split_real(
        HELIOSTAT_ID, cfg, hg, scenario, device, hel_idx=hel_idx, n_hel=n_hel
    )
    flux, centroids, rays, motor_pos, _active_mask, target_mask = test_data
    i = SAMPLE_INDEX
    gt_flux = flux[i].float().cpu()
    ray_i = rays[i : i + 1]
    motor_i = motor_pos[i : i + 1]
    target_i = target_mask[i : i + 1]
    target_index = int(target_i.item())
    target_name = {v: k for k, v in scenario.solar_tower.target_name_to_index.items()}[target_index]
    log.info(f"Sample {i}: target={target_name!r}, incident_ray={ray_i[0].tolist()}, motors={motor_i[0].tolist()}")

    planar_areas = next(t for t in scenario.solar_tower.target_areas if hasattr(t, "dimensions"))
    target_name_full = _target_name_lookup(scenario, target_index)
    planar_index = planar_areas.names.index(target_name_full)
    width_m, height_m = planar_areas.dimensions[planar_index].tolist()

    cov = (CALIBRATED_SUNSHAPE_STD_MRAD / 1000.0) ** 2
    scenario.light_sources.light_source_list[0] = Sun(
        number_of_rays=RENDER_RAYS,
        distribution_parameters={"distribution_type": "normal", "mean": 0.0, "covariance": cov},
        device=device,
    )
    log.info(f"Overrode sunshape with BA72's calibrated std = {CALIBRATED_SUNSHAPE_STD_MRAD} mrad")

    active_mask = _one_hot_active(hel_idx, 1, n_hel, device)
    tgt = target_i

    def _render_at_tilt(tilt: float):
        surfaces = aimed_neighbour_surfaces(
            hg, scenario, ray_i[0], target_index, device, fixed_tilt_rows=blocker_rows, fixed_tilt=tilt,
        )
        with torch.no_grad():
            hg.activate_heliostats(active_heliostats_mask=active_mask, device=device)
            hg.align_surfaces_with_motor_positions(
                motor_positions=motor_i, active_heliostats_mask=active_mask, device=device,
            )
            ray_tracer = HeliostatRayTracer(
                scenario=scenario, heliostat_group=hg, blocking_active=False,
                world_size=1, rank=0, batch_size=1, random_seed=7,
            )
            ray_tracer.blocking_active = True
            ray_tracer.blocking_heliostat_surfaces_active = surfaces
            with exact_blocking():
                flux_out, _, _, bf = ray_tracer.trace_rays(
                    incident_ray_directions=ray_i, active_heliostats_mask=active_mask,
                    target_area_indices=tgt, device=device,
                )
        return flux_out[0].detach().cpu(), float(1.0 - bf.item())

    pred_flux_unblocked, bf_unblocked = _render_at_tilt(1.0)
    pred_flux_blocked, bf_blocked = _render_at_tilt(0.0)
    print(f"blocked fraction: unblocked={bf_unblocked:.4f}  vertical-blocked={bf_blocked:.4f}")

    if pred_flux_unblocked.shape != gt_flux.shape:
        pred_flux_unblocked_r = F.interpolate(
            pred_flux_unblocked[None, None], size=tuple(gt_flux.shape), mode="bilinear", align_corners=False,
        )[0, 0]
        pred_flux_blocked_r = F.interpolate(
            pred_flux_blocked[None, None], size=tuple(gt_flux.shape), mode="bilinear", align_corners=False,
        )[0, 0]
        log.info(f"Resized predicted flux {tuple(pred_flux_unblocked.shape)} -> GT shape {tuple(gt_flux.shape)}")
    else:
        pred_flux_unblocked_r, pred_flux_blocked_r = pred_flux_unblocked, pred_flux_blocked

    tilts = np.linspace(1.0, 0.0, args.n_steps)
    records = []
    for tilt in tilts:
        flux_t, bf_t = _render_at_tilt(float(tilt))
        bc = get_center_of_mass(bitmaps=flux_t.unsqueeze(0))
        e_px, u_px = float(bc[0, 0]), float(bc[0, 1])
        res_u, res_e = flux_t.shape
        e_m = e_px / (res_e - 1) * width_m
        u_m = u_px / (res_u - 1) * height_m
        records.append({"tilt": float(tilt), "blocked_fraction": bf_t, "e_m": e_m, "u_m": u_m})
        print(f"tilt={tilt:.3f}  blocked={bf_t*100:5.2f}%  centroid=({e_m:.3f}, {u_m:.3f}) m")

    e_arr = np.array([r["e_m"] for r in records])
    u_arr = np.array([r["u_m"] for r in records])
    tilt_arr = np.array([r["tilt"] for r in records])
    bf_arr = np.array([r["blocked_fraction"] for r in records])

    # GT (PAINT's calibration parser output, already peak-normalized per image) and the
    # simulated flux (raw physical-intensity ray-tracer units) are on unrelated absolute
    # scales -- comparable in SHAPE only. GT gets its own peak; the two simulated panels
    # share the unblocked image's peak so the blocking-related intensity loss stays visible
    # between them (as in ba72_flux_comparison_physical.py).
    gt_peak = float(gt_flux.max())
    pred_peak = float(pred_flux_unblocked_r.max())
    gt_norm = (gt_flux / gt_peak).numpy()
    unblocked_norm = (pred_flux_unblocked_r / pred_peak).numpy()
    blocked_norm = (pred_flux_blocked_r / pred_peak).numpy()
    vmax = 1.0

    total_shift = float(np.hypot(e_arr[-1] - e_arr[0], u_arr[-1] - u_arr[0]))
    direction = "UP" if u_arr[-1] > u_arr[0] else "DOWN"
    header = (
        f"{HELIOSTAT_ID} - real sample {i}, real-data Stage-1 kinematics + real motor positions, "
        f"Deflectometry {surface_label}, sunshape {CALIBRATED_SUNSHAPE_STD_MRAD} mrad (calibrated)"
    )

    # --- Figure 1: the 3 flux images side by side (GT | no blocking | blocked) ---------------
    fig1, (ax_gt, ax_ub, ax_bl) = plt.subplots(1, 3, figsize=(19, 6))
    for ax, img, title in zip(
        [ax_gt, ax_ub, ax_bl], [gt_norm, unblocked_norm, blocked_norm],
        [f"GT measured flux\n(sample {i}, real capture)",
         f"simulated: no blocking\n({'/'.join(BLOCKER_NAMES)} horizontal, {bf_unblocked:.1%} blocked)",
         f"simulated: blocked\n({'/'.join(BLOCKER_NAMES)} vertical, {bf_blocked:.1%} blocked)"],
    ):
        im = ax.imshow(img, cmap="inferno", origin="lower", vmin=0, vmax=vmax,
                        extent=[0, width_m, 0, height_m], aspect="equal")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("target e [m]"); ax.set_ylabel("target u [m] (up)")
        fig1.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig1.suptitle(header, y=1.02)
    fig1.tight_layout(rect=(0, 0, 1, 0.93))
    out1 = OUT_DIR / f"ba72_gt_flux_3panel_{args.surface}.png"
    fig1.savefig(out1, dpi=140, bbox_inches="tight")
    plt.close(fig1)
    print(f"wrote {out1}")

    pad_e = max(0.4, (e_arr.max() - e_arr.min()) * 0.6)
    pad_u = max(0.4, (u_arr.max() - u_arr.min()) * 0.6)

    def _trajectory_figure(bg_flux: torch.Tensor, bg_label: str, bf_here: float, out_name: str):
        fig, (ax_full, ax_zoom, ax_trace) = plt.subplots(
            1, 3, figsize=(21, 6.5), gridspec_kw={"width_ratios": [1.0, 1.0, 0.85]}
        )

        norm_bg = (bg_flux / bg_flux.sum()).numpy()

        def _draw(ax, zoomed: bool):
            ax.imshow(norm_bg, cmap="inferno", origin="lower", extent=[0, width_m, 0, height_m],
                      aspect="equal")
            ax.plot(e_arr, u_arr, "-", c="white", lw=1.2, alpha=0.8, zorder=4)
            sc_ = ax.scatter(e_arr, u_arr, c=tilt_arr, cmap="viridis_r", s=60, zorder=5,
                              label="centroid (colour = tilt)")
            ax.scatter(e_arr[0], u_arr[0], marker="o", s=130, c="deepskyblue", edgecolor="k", linewidths=0.8,
                       zorder=6, label="no blocking (horizontal)")
            ax.scatter(e_arr[-1], u_arr[-1], marker="X", s=130, c="red", edgecolor="k", linewidths=0.8,
                       zorder=6, label="max blocking (vertical)")
            ax.set_xlabel("target e [m] (as seen standing in field, facing tower)")
            ax.set_ylabel("target u [m] (up)")
            ax.set_aspect("equal")
            if zoomed:
                ax.set_xlim(e_arr.min() - pad_e, e_arr.max() + pad_e)
                ax.set_ylim(u_arr.min() - pad_u, u_arr.max() + pad_u)
                ax.set_title(f"Zoomed on the trajectory\n{args.n_steps} steps, horizontal -> vertical")
            else:
                ax.set_xlim(0, width_m); ax.set_ylim(0, height_m)
                ax.set_title(f"Centroid trajectory over FULL {bg_label} flux image ({bf_here:.1%} blocked)\n"
                             f"{args.n_steps} steps, horizontal -> vertical")
            return sc_

        _draw(ax_full, zoomed=False)
        sc = _draw(ax_zoom, zoomed=True)
        ax_zoom.legend(loc="upper right", fontsize=8)
        fig.colorbar(sc, ax=ax_zoom, fraction=0.03, pad=0.02,
                     label="tilt (1=horizontal/no block, 0=vertical/max block)")

        ax_trace.plot(bf_arr * 100, u_arr, "-o", c="tab:blue", ms=4)
        ax_trace.scatter(bf_arr[0] * 100, u_arr[0], marker="o", s=130, c="deepskyblue", edgecolor="k", linewidths=0.8, zorder=5)
        ax_trace.scatter(bf_arr[-1] * 100, u_arr[-1], marker="X", s=130, c="red", edgecolor="k", linewidths=0.8, zorder=5)
        ax_trace.set_title("Centroid height vs. blocked fraction")
        ax_trace.set_xlabel("blocked fraction of rays [%]")
        ax_trace.set_ylabel("target u [m] (up)")

        fig.suptitle(
            f"{header}\ncentroid shift horizontal->vertical = {total_shift * 1000:.1f} mm, direction = {direction}, "
            f"target plate {width_m:.2f} m x {height_m:.2f} m",
            y=1.03,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        out = OUT_DIR / out_name
        fig.savefig(out, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}")

    # --- Figure 2: centroid trajectory, always over the fully-blocked flux image -------------
    _trajectory_figure(pred_flux_blocked_r, "blocked", bf_blocked,
                        f"ba72_centroid_trajectory_{args.surface}.png")

    print(f"total centroid shift = {total_shift*1000:.2f} mm, direction = {direction}")


if __name__ == "__main__":
    main()
