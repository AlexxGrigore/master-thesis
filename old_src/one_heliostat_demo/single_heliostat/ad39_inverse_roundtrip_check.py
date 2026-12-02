"""AD39 (50/20/20 real-data split) — inverse-kinematics round-trip check.

Question: is ARTIST's inverse kinematics (incident_ray_directions_to_orientations,
fixed-point iteration, post #214) now a consistent inverse of its own forward
model on this heliostat's trained parameters?

Self-consistency test, independent of data-fit quality (per
project_stage1_inverse_kinematics_bug.md's AC33 round-trip check):
    1. Forward: recorded motor positions m_c -> normal n_true (via the TRAINED
       Stage-2 kinematic parameters).
    2. Build a self-consistent aim point: where n_true actually reflects the
       recorded incident ray to (not the noisy observed centroid) -- this
       isolates forward/inverse consistency from real calibration error.
    3. Inverse: (incident ray, that aim point) -> predicted motor position m_pred.
    4. Compare m_pred vs m_c directly (the "motor position accuracy" metric),
       and forward(m_pred) vs n_true in mrad (the forward-aim round-trip).

If the inverse is truly a consistent inverse, both errors should be tiny
(sub-mrad / sub-micrometer), regardless of whether AD39's fit is good.

Usage:
    python ad39_inverse_roundtrip_check.py
"""

import pathlib
import sys

import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here.parent.parent))
sys.path.insert(0, str(_here.parent))

import config as cfg  # noqa: E402
import train as tr  # noqa: E402

HELIOSTAT_ID = "AD39"
_ROOT = _here.parents[2]
BENCHMARK_NAME = "benchmark_split-balanced_train-50_validation-20"
PAINT_DIR = _ROOT / "datasets" / "paint"
CKPT_DIR = _ROOT / "outputs" / "new_mapping_function" / "ad39_50_20_20_full" / "AD39"


def _configure_cfg():
    cfg.DATA_MODE = "real"
    cfg.USE_FIXED_SPLIT = True
    cfg.BENCHMARK_NAME = BENCHMARK_NAME
    cfg.BENCHMARK_CSV = PAINT_DIR / "splits" / f"{BENCHMARK_NAME}.csv"
    cfg.CALIBRATION_DIR = PAINT_DIR / BENCHMARK_NAME / "calibration_properties"
    cfg.REAL_FLUX_DIR = PAINT_DIR / BENCHMARK_NAME / "flux_image"
    cfg.HELIOSTAT_ID = HELIOSTAT_ID


def _resolve_scenario_path() -> pathlib.Path:
    scenario_path = pathlib.Path(cfg.SCENARIO_PATH_TEMPLATE.format(heliostat_id=HELIOSTAT_ID))
    if scenario_path.exists():
        return scenario_path
    fallback = _ROOT / "scenarios" / "neighbourhoods" / HELIOSTAT_ID / "scenario.h5"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"No scenario found for {HELIOSTAT_ID}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _configure_cfg()
    scenario_path = _resolve_scenario_path()

    scenario, hg, hel_dist_m, hel_idx = tr._load_scenario(
        HELIOSTAT_ID, cfg, device, scenario_path=scenario_path,
    )
    kinematic = hg.kinematics
    n_hel = hg.number_of_heliostats

    train_data, val_data, test_data, _ = tr._load_fixed_split_real(
        HELIOSTAT_ID, cfg, hg, scenario, device, hel_idx=hel_idx, n_hel=n_hel,
    )

    ckpt = torch.load(CKPT_DIR / "stage2_checkpoint.pt", map_location=device)
    kinematic.translation_deviation_parameters.data.copy_(ckpt["translation"].to(device))
    kinematic.rotation_deviation_parameters.data.copy_(ckpt["rotation"].to(device))
    kinematic.actuators.optimizable_parameters.data.copy_(ckpt["act_angle"].to(device))
    kinematic.actuators.non_optimizable_parameters.data.copy_(ckpt["act_offset"].to(device))
    kinematic._base_position_deviation = ckpt["base_pos"].to(device).clone().requires_grad_(True)

    flux, centroids, rays, motor_pos, active_mask, target_mask = test_data
    N = flux.shape[0]

    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=active_mask, device=device)

        # --- Step 1: forward(m_c) -> true normal, true origin ---------------
        orientations_true = kinematic._compute_orientations_from_motor_positions(
            motor_positions=motor_pos, device=device,
        )
        normals_true = orientations_true @ kinematic.kinematics_standard_orientation
        origins_true = orientations_true @ kinematic.homogeneous_origin

        # --- Step 2: self-consistent aim point = where n_true actually sends
        #     the recorded incident ray (pure geometric reflection, no data noise)
        incident = rays  # already the incoming ray direction, shape [N, 4]
        n3 = torch.nn.functional.normalize(normals_true[:, :3], dim=1)
        i3 = torch.nn.functional.normalize(incident[:, :3], dim=1)
        reflected = i3 - 2.0 * (i3 * n3).sum(dim=1, keepdim=True) * n3
        # Project forward from the mirror origin along the reflected ray to the
        # target plane distance implied by the recorded centroid (keeps the aim
        # point physically on the target plane, matching what incident_ray_
        # directions_to_orientations expects).
        t = torch.norm(centroids[:, :3] - origins_true[:, :3], dim=1, keepdim=True)
        aim_points_3 = origins_true[:, :3] + reflected * t
        aim_points = torch.cat([aim_points_3, torch.ones(N, 1, device=device)], dim=1)

        # --- Step 3: inverse(incident ray, self-consistent aim point) -> m_pred
        kinematic.incident_ray_directions_to_orientations(
            incident_ray_directions=incident, aim_points=aim_points, device=device,
        )
        m_pred = kinematic.active_motor_positions

        # --- Step 4a: motor-position round-trip error ------------------------
        motor_err = (m_pred - motor_pos).abs().cpu().numpy()

        # --- Step 4b: forward-aim round-trip error (forward(m_pred) vs n_true)
        orientations_pred = kinematic._compute_orientations_from_motor_positions(
            motor_positions=m_pred, device=device,
        )
        normals_pred = orientations_pred @ kinematic.kinematics_standard_orientation
        n3p = torch.nn.functional.normalize(normals_pred[:, :3], dim=1)
        cos = (n3 * n3p).sum(dim=1).clamp(-1.0, 1.0)
        angle_mrad = (torch.acos(cos) * 1000.0).cpu().numpy()

    print(f"AD39 inverse-kinematics round-trip check, N={N} test samples")
    print(f"  motor position |m_pred - m_c|  axis0: mean={motor_err[:,0].mean():.6f} max={motor_err[:,0].max():.6f}")
    print(f"  motor position |m_pred - m_c|  axis1: mean={motor_err[:,1].mean():.6f} max={motor_err[:,1].max():.6f}")
    print(f"  forward(m_pred) vs n_true angle [mrad]: mean={angle_mrad.mean():.4f} "
          f"median={np.median(angle_mrad):.4f} max={angle_mrad.max():.4f}")


if __name__ == "__main__":
    main()
