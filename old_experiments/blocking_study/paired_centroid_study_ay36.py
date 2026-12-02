"""Generate and fit paired blocked/unblocked observations of one heliostat (AY36).

Same protocol as paired_centroid_study.py, retargeted at AY36 with its own
blocker set, for the cross-heliostat search for a case where contour loss
converges better than centroid loss under unmodelled blocking.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SRC / "one_heliostat_demo/single_heliostat"), str(SRC)]

import config as defaults
import paired_centroid_config_ay36 as experiment
import train as training
from artist.flux import get_center_of_mass
from artist.geometry import bitmap_coordinates_to_target_coordinates
from artist.io.paint_calibration_parser import PaintCalibrationDataParser
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from blocking_utils import (
    aimed_neighbour_surfaces,
    blocker_rotation_facing_direction,
    manually_rotated_surfaces,
    one_hot_mask,
)
from brute_blocking import exact_blocking
from heliostat_context import load_neighbourhood_scenario

from utils.evaluation import build_heliostat_data_mapping
from utils.synth_data import apply_perturbations, sample_perturbations

ROOT = SRC.parent
DATA = ROOT / "datasets/synthetic/ay36_paired_centroid_50"
OUT = ROOT / "new_outputs/AY36/paired_centroid_50"
SCENARIO = ROOT / "scenarios/neighbourhoods/AY36/scenario.h5"


def configuration(
    *, orientation_only: bool = False, loss_type: str = "focal_spot",
    contour_band_sigma: float = 0.0,
) -> SimpleNamespace:
    """Return an isolated copy of the established training configuration."""
    cfg = SimpleNamespace(
        **{k: v for k, v in vars(defaults).items() if not k.startswith("__")}
    )
    for k, v in dict(
        DATA_MODE="synthetic",
        USE_FIXED_SPLIT=True,
        SWAP_VAL_TEST=False,
        SURFACE_POINTS_PER_FACET=experiment.SURFACE_POINTS,
        TRAIN_RAYS=experiment.RAYS,
        DISPLAY_RAYS=experiment.EVALUATION_RAYS,
        STAGE1_EPOCHS=experiment.STAGE1_EPOCHS,
        STAGE2_EPOCHS=experiment.STAGE2_EPOCHS,
        STAGE2_LOSS=loss_type,
        STAGE2_PARAM_SET="orientation_only" if orientation_only else "all",
        GEOMETRIC_INIT_ORIENTATION_ONLY=False,
        STAGE2_REDUCTION="l2",
        BASE_LR=experiment.LEARNING_RATE,
        MINI_BATCH_SIZE=10,
        PLOT_EVERY=10,
        OPTIMIZE_ACTUATOR_STROKE=False,
        OPTIMIZE_ACTUATOR_OFFSET=True,
        OPTIMIZE_PIVOT_RADIUS=False,
        MIN_ACTIVE_PIXEL_PERCENT=0.0,
        PREDICTED_FLUX_BLUR_SIGMA=0.0,
        _BOUND_ROTATION_TRAIN_RAD=0.005,
        _BOUND_ACTUATOR_ANGLE_TRAIN_RAD=0.005,
        _BOUND_ACTUATOR_OFFSET_TRAIN_M=0.005,
        _BOUND_TRANSLATION_TRAIN_M=0.05,
        _BOUND_BASE_POSITION_TRAIN_M=0.05,
        BLOCKER_TARGET_NAME="receiver",
        CONTOUR_TAU=0.58,
        CONTOUR_ETA=70.0,
        CONTOUR_SMOOTHING_ROUNDS=2,
        CONTOUR_GAUSS_SIGMA=5.0,
        CONTOUR_GAUSS_KSIZE=21,
        CONTOUR_EDGE_THRESHOLD=0.4,
        CONTOUR_DICE_MODE="squared",
        CONTOUR_BAND_SIGMA=contour_band_sigma,
    ).items():
        setattr(cfg, k, v)
    return cfg


def generate() -> None:
    """Generate float-preserved paired observations before any reconstruction."""
    if (DATA / "generation.json").exists():
        print("Reusing completed paired dataset", flush=True)
        return
    device = torch.device("cpu")
    scenario = load_neighbourhood_scenario(
        experiment.HELIOSTAT,
        "real",
        device,
        surface_points_per_facet=experiment.SURFACE_POINTS,
    )
    scenario.set_number_of_rays(experiment.RAYS)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    row = hg.names.index(experiment.HELIOSTAT)
    mask = one_hot_mask(row, 1, hg.number_of_heliostats, device)
    receiver = scenario.solar_tower.target_name_to_index[experiment.BLOCKER_TARGET]
    paint = ROOT / "datasets/paint"
    pool = {}
    source_counts = {}
    parser = PaintCalibrationDataParser()
    for source, split in (("train", "train"), ("validation", "val"), ("test", "test")):
        mapping = build_heliostat_data_mapping(
            benchmark_csv=paint / "splits" / f"{experiment.BENCHMARK}.csv",
            calibration_properties_dir=paint
            / experiment.BENCHMARK
            / "calibration_properties",
            flux_image_dir=paint / experiment.BENCHMARK / "flux_image",
            split=source,
        )
        mapping = [m for m in mapping if m[0] == experiment.HELIOSTAT]
        _, _, rays, _, _, targets = parser.parse_data_for_reconstruction(
            heliostat_data_mapping=mapping,
            heliostat_group=hg,
            scenario=scenario,
            device=device,
        )
        if len(rays) == 0:
            raise RuntimeError(
                f"No source sun positions for {experiment.HELIOSTAT}/{split}"
            )
        source_counts[split] = len(rays)
        # Deterministic reserve sun directions, used only if an original sample
        # is unreachable/empty. Interpolate within this source split only.
        reserve_rays = []
        reserve_targets = []
        for j in range(min(10, len(rays) - 1)):
            direction = 0.55 * rays[j, :3] + 0.45 * rays[j + 1, :3]
            direction = direction / direction.norm()
            reserve_rays.append(torch.cat((direction, torch.zeros(1))))
            reserve_targets.append(targets[j])
        rays = torch.cat((rays, torch.stack(reserve_rays)))
        targets = torch.cat((targets, torch.stack(reserve_targets)))
        pool[split] = (rays, targets)
    sampled = sample_perturbations(1, experiment.BOUNDS, experiment.PERTURBATION_SEED)
    perturbation = {}
    for key, values in sampled.items():
        full = torch.zeros(hg.number_of_heliostats, values.shape[1])
        full[row] = values[0]
        perturbation[key] = full
    apply_perturbations(kin, perturbation, device)
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            translation=kin.translation_deviation_parameters.detach(),
            rotation=kin.rotation_deviation_parameters.detach(),
            act_angle=kin.actuators.optimizable_parameters.detach(),
            act_offset=kin.actuators.non_optimizable_parameters.detach(),
            base_pos=kin._base_position_deviation.detach(),
        ),
        DATA / "truth_checkpoint.pt",
    )
    records = []
    seen = set()
    excluded = []
    for split, (rays, targets) in pool.items():
        wanted = experiment.SPLIT_COUNTS[split]
        preferred = list(range(min(source_counts[split], wanted)))
        order = preferred + [i for i in range(len(rays)) if i not in preferred]
        saved = 0
        for index in order:
            sun = rays[index : index + 1]
            target = targets[index : index + 1]
            fingerprint = tuple(round(float(x), 8) for x in sun[0])
            if fingerprint in seen:
                continue
            aim = scenario.solar_tower.get_centers_of_target_areas(
                target, device=device
            )
            with torch.no_grad():
                surfaces = aimed_neighbour_surfaces(
                    hg,
                    scenario,
                    sun[0],
                    int(target.item()),
                    device,
                    target_index_override=receiver,
                )
                horizontal = blocker_rotation_facing_direction(
                    aim[0, :3] - hg.positions[row, :3], 1.0
                )
                for r, name in enumerate(hg.names):
                    if r != row and name not in experiment.BLOCKERS:
                        surfaces[r] = manually_rotated_surfaces(hg, r, horizontal)
                hg.activate_heliostats(active_heliostats_mask=mask, device=device)
                kin.active_heliostat_positions = (
                    kin.active_heliostat_positions
                    + torch.cat(
                        (
                            kin._base_position_deviation[row : row + 1],
                            torch.zeros(1, 1),
                        ),
                        dim=1,
                    )
                )
                hg.align_surfaces_with_incident_ray_directions(
                    aim_points=aim,
                    incident_ray_directions=sun,
                    active_heliostats_mask=mask,
                    device=device,
                )
                motors = kin.active_motor_positions.detach().clone()
                # Generate through the same forward motor map used in training.
                # Activation restores LOCAL surface points; otherwise the
                # following alignment would rotate the already-aligned surface.
                hg.activate_heliostats(active_heliostats_mask=mask, device=device)
                kin.active_heliostat_positions = (
                    kin.active_heliostat_positions
                    + torch.cat(
                        (
                            kin._base_position_deviation[row : row + 1],
                            torch.zeros(1, 1),
                        ),
                        dim=1,
                    )
                )
                hg.align_surfaces_with_motor_positions(
                    motor_positions=motors, active_heliostats_mask=mask, device=device
                )
                fluxes = {}
                centroids = {}
                fractions = {}
                for condition in ("unblocked", "blocked"):
                    rt = HeliostatRayTracer(
                        scenario=scenario,
                        heliostat_group=hg,
                        blocking_active=False,
                        world_size=1,
                        rank=0,
                        batch_size=1,
                        random_seed=experiment.RAY_SEED,
                    )
                    if condition == "blocked":
                        rt.blocking_active = True
                        rt.blocking_heliostat_surfaces_active = surfaces
                    with exact_blocking():
                        flux, _, _, fraction = rt.trace_rays(
                            incident_ray_directions=sun,
                            active_heliostats_mask=mask,
                            target_area_indices=target,
                            device=device,
                        )
                    fluxes[condition] = flux[0].cpu()
                    fractions[condition] = float(1 - fraction.item())
                    centroids[condition] = bitmap_coordinates_to_target_coordinates(
                        bitmap_coordinates=get_center_of_mass(
                            bitmaps=flux, device=device
                        ),
                        bitmap_resolution=rt.bitmap_resolution,
                        solar_tower=scenario.solar_tower,
                        target_area_indices=target,
                        device=device,
                    )[0].cpu()
            if any(
                not torch.isfinite(f).all()
                or f.sum() <= 0
                or float((f > 0.01 * f.max()).float().mean()) < 0.02
                for f in fluxes.values()
            ):
                excluded.append(
                    dict(
                        split=split,
                        source_index=index,
                        reason="empty or <2% active flux",
                    )
                )
                continue
            seen.add(fingerprint)
            sample_name = f"{saved:04d}"
            for arm in ("unblocked", "blocked"):
                # Test always unblocked; train and validation follow each arm.
                observation = "unblocked" if split == "test" else arm
                folder = DATA / arm / split / experiment.HELIOSTAT / sample_name
                folder.mkdir(parents=True, exist_ok=True)
                calibration = dict(
                    target_area_index=int(target.item()),
                    incident_ray_direction=sun[0].tolist(),
                    focal_spot_enu=centroids[observation].tolist(),
                    motor_position=motors[0].tolist(),
                )
                (folder / "calibration_properties.json").write_text(
                    json.dumps(calibration, indent=2)
                )
                f = fluxes[observation].numpy()
                Image.fromarray(
                    np.clip(f / f.max() * 255, 0, 255).astype(np.uint8)
                ).save(folder / "flux_image.png")
            paired = DATA / "paired" / split
            paired.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                paired / f"{sample_name}.npz",
                **{k: v.numpy() for k, v in fluxes.items()},
                blocked_centroid=centroids["blocked"].numpy(),
                unblocked_centroid=centroids["unblocked"].numpy(),
                sun=sun[0].numpy(),
                motor=motors[0].numpy(),
                target=int(target.item()),
            )
            distance = float(torch.norm(aim[0, :3] - hg.positions[row, :3]))
            rec = dict(
                split=split,
                sample=sample_name,
                source_index=index,
                source_kind="PAINT"
                if index < source_counts[split]
                else "within-split sun interpolation",
                sun=sun[0].tolist(),
                target=int(target.item()),
                blocked_fraction=fractions["blocked"],
                flux_lost_fraction=float(
                    1 - fluxes["blocked"].sum() / fluxes["unblocked"].sum()
                ),
                centroid_shift_mrad=float(
                    (centroids["blocked"][:3] - centroids["unblocked"][:3]).norm()
                    / distance
                    * 1000
                ),
            )
            records.append(rec)
            saved += 1
            print(
                f"Generated {split} {saved}/{wanted}: blocked={rec['blocked_fraction']:.1%}",
                flush=True,
            )
            if saved == wanted:
                break
        if saved != wanted:
            raise RuntimeError(f"Only {saved} valid {split} samples; need {wanted}")
    payload = dict(
        heliostat=experiment.HELIOSTAT,
        counts=experiment.SPLIT_COUNTS,
        benchmark=experiment.BENCHMARK,
        blockers=experiment.BLOCKERS,
        blocker_target=experiment.BLOCKER_TARGET,
        records=records,
        excluded=excluded,
        perturbations={k: v[0].tolist() for k, v in sampled.items()},
        surface_points=experiment.SURFACE_POINTS,
        rays=experiment.RAYS,
    )
    (DATA / "generation.json").write_text(json.dumps(payload, indent=2))
    (OUT / "generation.json").write_text(json.dumps(payload, indent=2))


def fit(stage: str) -> None:
    """Fit shared Stage 1 or a centroid arm using the established training code."""
    orientation_only = stage.endswith("_orientation")
    if "hybrid" in stage:
        loss_type = "hybrid"
    elif "projection" in stage:
        loss_type = "projection"
    elif "contour" in stage:
        loss_type = "contour"
    elif "pixel" in stage:
        loss_type = "pixel"
    else:
        loss_type = "focal_spot"
    blocking_aware = "aware" in stage
    band = "band" in stage
    condition = "blocked" if stage.startswith("blocked") else "unblocked"
    cfg = configuration(
        orientation_only=orientation_only,
        loss_type=loss_type,
        contour_band_sigma=2.0 if band else 0.0,
    )
    if "projection_pure" in stage:
        cfg.PROJECTION_CDF_WEIGHT = 1.0
    if stage == "stage1":
        dataset = DATA / "blocked"
        checkpoint = None
    else:
        dataset = DATA / condition
        checkpoint = OUT / "stage1" / "stage1_checkpoint.pt"
    result = training.run(
        experiment.HELIOSTAT,
        dataset,
        OUT / stage,
        cfg,
        torch.device("cpu"),
        skip_stage2=stage == "stage1",
        stage1_checkpoint=checkpoint,
        scenario_path=SCENARIO,
        blocking=blocking_aware,
        make_plots=True,
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "n_train",
                    "n_val",
                    "n_test",
                    "after_stage1",
                    "after_stage2",
                )
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "generate",
            "stage1",
            "unblocked",
            "blocked",
            "unblocked_orientation",
            "blocked_orientation",
            "blocked_contour_orientation",
            "unblocked_contour_orientation",
            "blocked_aware_orientation",
            "blocked_aware_contour_orientation",
            "blocked_contour_band_orientation",
            "blocked_projection_orientation",
            "blocked_projection_pure_orientation",
            "blocked_aware_projection_orientation",
            "blocked_aware_projection_pure_orientation",
            "blocked_hybrid_orientation",
            "blocked_pixel_orientation",
        ),
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO)
    if args.stage == "generate":
        generate()
    else:
        fit(args.stage)
