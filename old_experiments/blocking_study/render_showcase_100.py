"""Render selected paired showcase images at 100x100 points per facet."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SRC)]

from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from blocking_utils import (
    aimed_neighbour_surfaces,
    blocker_rotation_facing_direction,
    manually_rotated_surfaces,
    one_hot_mask,
)
from brute_blocking import exact_blocking
from heliostat_context import load_neighbourhood_scenario
from paired_centroid_study import DATA, OUT, experiment
from plot_contour_blocking_showcase import contour_points_enu, symmetric_chamfer

from artist_extensions.contour_loss import ContourExtractor

OUTPUT = OUT / "orientation_only/showcase_flux_100.npz"


def restore(kin, checkpoint: dict) -> None:
    """Restore one complete kinematic checkpoint."""
    kin.translation_deviation_parameters.data.copy_(checkpoint["translation"])
    kin.rotation_deviation_parameters.data.copy_(checkpoint["rotation"])
    kin.actuators.optimizable_parameters.data.copy_(checkpoint["act_angle"])
    kin.actuators.non_optimizable_parameters.data.copy_(checkpoint["act_offset"])
    kin._base_position_deviation = checkpoint["base_pos"].clone()


def main() -> None:
    """Render truth and predictions for both selected presentation samples."""
    torch.set_num_threads(1)
    device = torch.device("cpu")
    scenario = load_neighbourhood_scenario(
        experiment.HELIOSTAT, "real", device, surface_points_per_facet=100
    )
    scenario.set_number_of_rays(experiment.RAYS)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    row = hg.names.index(experiment.HELIOSTAT)
    receiver = scenario.solar_tower.target_name_to_index[experiment.BLOCKER_TARGET]
    mask = one_hot_mask(row, 1, hg.number_of_heliostats, device)
    truth = torch.load(DATA / "truth_checkpoint.pt", weights_only=False)
    checkpoints = {
        "centroid": torch.load(
            OUT / "blocked_orientation/stage2_checkpoint.pt", weights_only=False
        ),
        "contour": torch.load(
            OUT / "blocked_contour_orientation/stage2_checkpoint.pt",
            weights_only=False,
        ),
    }
    samples = [np.load(path) for path in sorted((DATA / "paired/test").glob("*.npz"))]
    # Sample 13 is the connected-contour example selected below; use the same
    # sun position in the centroid showcase for a direct visual comparison.
    selected = [("centroid", 13)] + [("contour", i) for i in range(len(samples))]
    output = {}
    candidates = []
    extractor = ContourExtractor(gaussian_sigma=5.0, gaussian_kernel_size=21,
                                 edge_threshold=0.4)
    origin = (hg.positions[row, :3] + truth["base_pos"][row]).numpy()
    for loss_name, index in selected:
        sample = samples[index]
        sun = torch.from_numpy(sample["sun"]).unsqueeze(0)
        motor = torch.from_numpy(sample["motor"]).unsqueeze(0)
        target = torch.tensor([int(sample["target"])])
        aim = scenario.solar_tower.get_centers_of_target_areas(target, device=device)
        restore(kin, truth)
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
        for neighbour_row, name in enumerate(hg.names):
            if neighbour_row != row and name not in experiment.BLOCKERS:
                surfaces[neighbour_row] = manually_rotated_surfaces(
                    hg, neighbour_row, horizontal
                )
        for state, checkpoint in (
            ("gt_unblocked", truth),
            ("gt_blocked", truth),
            ("prediction", checkpoints[loss_name]),
        ):
            restore(kin, checkpoint)
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
                (kin._base_position_deviation[row : row + 1], torch.zeros(1, 1)),
                dim=1,
            )
            hg.align_surfaces_with_motor_positions(motor, mask, device)
            tracer = HeliostatRayTracer(
                scenario=scenario,
                heliostat_group=hg,
                blocking_active=False,
                world_size=1,
                rank=0,
                batch_size=1,
                random_seed=experiment.RAY_SEED,
            )
            if state == "gt_blocked":
                tracer.blocking_active = True
                tracer.blocking_heliostat_surfaces_active = surfaces
            with exact_blocking():
                flux, _, _, _ = tracer.trace_rays(
                    incident_ray_directions=sun,
                    active_heliostats_mask=mask,
                    target_area_indices=target,
                    device=device,
                )
            output[f"{loss_name}_{state}"] = flux[0].detach().numpy()
        output[f"{loss_name}_target"] = int(target.item())
        output[f"{loss_name}_index"] = index
        if loss_name == "contour":
            with torch.no_grad():
                contours = {
                    state: extractor(torch.from_numpy(output[f"contour_{state}"])
                                     .unsqueeze(0))[0].numpy()
                    for state in ("prediction", "gt_blocked", "gt_unblocked")
                }
            points = {state: contour_points_enu(c, int(target.item()), scenario, device)[1]
                      for state, c in contours.items()}
            errors = {condition: symmetric_chamfer(points["prediction"],
                       points[f"gt_{condition}"], origin)
                      for condition in ("blocked", "unblocked")}
            gap = abs(errors["blocked"][1] - errors["unblocked"][1])
            components = {}
            for state, contour in contours.items():
                labels, count = label(contour > 0.4, structure=np.ones((3, 3)))
                sizes = np.bincount(labels.ravel())[1:]
                components[state] = int((sizes >= 3).sum())
            candidates.append(dict(index=index, absolute_gap_mrad=gap, errors=errors,
                                   significant_components=components,
                                   images={k: v.copy() if isinstance(v, np.ndarray) else v
                                           for k, v in output.items() if k.startswith("contour_")}))
            print(f"Sample {index:02d}: absolute gap {gap:.6f} mrad", flush=True)
    eligible = [entry for entry in candidates
                if all(n == 1 for n in entry["significant_components"].values())]
    if not eligible:
        raise RuntimeError("No sample has a single connected contour in all three images")
    winner = min(eligible, key=lambda entry: entry["absolute_gap_mrad"])
    output.update(winner["images"])
    (OUTPUT.parent / "contour_sample_selection_100.json").write_text(json.dumps(
        dict(criterion="minimum absolute angular Chamfer gap among samples with one significant contour component in all three images",
             selected_index=winner["index"],
             candidates=[{k: v for k, v in entry.items() if k != "images"}
                         for entry in candidates]), indent=2))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **output)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
