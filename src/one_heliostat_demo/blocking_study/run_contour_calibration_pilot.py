"""Closed-loop BA72 two-actuator-angle calibration with centroid/contour losses.

Selected local case study: one noon training observation, distinct sun positions
for unblocked evaluation. Only two actuator initial angles are unknown; this is
not a reconstruction of all twenty kinematic deviations. Perturbations (seed
42) are applied BEFORE recording motors and generating flux. Fits start from
the nominal scenario, share initialization/rays, and omit blocking in prediction.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import label

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SRC)]
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from artist.util import indices
from blocking_utils import (
    aimed_neighbour_surfaces,
    blocker_rotation_facing_direction,
    manually_rotated_surfaces,
    one_hot_mask,
)
from brute_blocking import exact_blocking
from heliostat_context import (
    TARGET_NAME,
    load_neighbourhood_scenario,
    target_plate_dimensions,
)
from sun_positions import sunrise_noon_sunset_candidates

from artist_extensions.contour_loss import (
    ContourExtractor,
    WortbergContourLoss,
    build_contour_ground_truth,
    contour_center_of_mass,
)

OUT = SRC.parent / "new_outputs/BA72/contour_calibration_pilot"


def blur(image: torch.Tensor) -> torch.Tensor:
    """Apply common differentiable 1.25-pixel Gaussian preprocessing."""
    x = torch.arange(-5, 6, dtype=image.dtype)
    g = torch.exp(-0.5 * (x / 1.25).square())
    g /= g.sum()
    return F.conv2d(image[:, None], torch.outer(g, g)[None, None], padding=5)[:, 0]


def main() -> None:
    """Generate paired targets, fit four arms, and save an honest convergence GIF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--surface-points", type=int, default=50)
    args = parser.parse_args()
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.ERROR)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    scenario = load_neighbourhood_scenario(
        "BA72", "real", device, surface_points_per_facet=args.surface_points
    )
    scenario.set_number_of_rays(10)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    row = hg.names.index("BA72")
    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    target = torch.tensor([target_index])
    aim = scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=target, device=device
    )
    mask = one_hot_mask(row, 1, hg.number_of_heliostats, device)
    spacing = torch.tensor(target_plate_dimensions(scenario, target_index)) / 256
    hel_pos = hg.positions[row, :3].clone()
    direction = aim[0, :3] - hel_pos
    horizontal = blocker_rotation_facing_direction(direction, 1.0)
    parameters = kin.actuators.optimizable_parameters
    nominal = parameters.detach().clone()
    angle_index = indices.actuator_initial_angle
    generator = torch.Generator().manual_seed(42)
    truth_delta = (torch.rand(2, generator=generator) * 2 - 1) * 0.002
    truth = nominal.clone()
    truth[row, angle_index, :] += truth_delta
    with torch.no_grad():
        parameters.copy_(truth)

    def render(sun, motor, surfaces=None, seed=7):
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        hg.align_surfaces_with_motor_positions(
            motor_positions=motor, active_heliostats_mask=mask, device=device
        )
        rt = HeliostatRayTracer(
            scenario=scenario,
            heliostat_group=hg,
            blocking_active=False,
            world_size=1,
            rank=0,
            batch_size=1,
            random_seed=seed,
        )
        if surfaces is not None:
            rt.blocking_active = True
            rt.blocking_heliostat_surfaces_active = surfaces
        with exact_blocking():
            flux, _, _, factor = rt.trace_rays(
                incident_ray_directions=sun,
                active_heliostats_mask=mask,
                target_area_indices=target,
                device=device,
            )
        return blur(flux.flip(-2)), float(1 - factor.item())

    pool = sunrise_noon_sunset_candidates()
    samples = []
    # First noon sample is training; other noon and sunrise samples are held out.
    candidates = pool["noon"] + pool["sunrise"][:2]
    seen = set()
    with torch.no_grad():
        for record in candidates:
            if record["sample_id"] in seen:
                continue
            seen.add(record["sample_id"])
            sun = torch.tensor(record["incident_ray_direction"] + [0.0])[None]
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            hg.align_surfaces_with_incident_ray_directions(
                aim_points=aim,
                incident_ray_directions=sun,
                active_heliostats_mask=mask,
                device=device,
            )
            motor = kin.active_motor_positions.detach().clone()
            clean, _ = render(sun, motor)
            if not torch.isfinite(clean).all() or clean.sum() <= 0:
                continue
            com = contour_center_of_mass(clean)[0]
            if not bool(((com > 45) & (com < 210)).all()):
                continue
            surfaces = aimed_neighbour_surfaces(
                hg, scenario, sun[0], target_index, device
            )
            for r in range(hg.number_of_heliostats):
                if r != row and hg.names[r] != "AZ70":
                    surfaces[r] = manually_rotated_surfaces(hg, r, horizontal)
            blocked, fraction = render(sun, motor, surfaces)
            samples.append(
                dict(
                    record=record,
                    sun=sun,
                    motor=motor,
                    clean=clean,
                    blocked=blocked,
                    fraction=fraction,
                )
            )
    if len(samples) < 3:
        raise RuntimeError(
            "Need a reachable training sample and at least two held-out positions"
        )
    train = samples[0]
    print(
        f"Prepared {len(samples)} samples; training blocked fraction={train['fraction']:.3%}; "
        f"true actuator perturbations={truth_delta.tolist()}",
        flush=True,
    )
    ext = ContourExtractor(
        tau=0.58,
        eta=70,
        smoothing_rounds=2,
        gaussian_sigma=5,
        gaussian_kernel_size=21,
        edge_threshold=0.4,
    )
    contour_loss = WortbergContourLoss(ext, 0.0001, 0.3, dice_mode="squared")
    contour_connectivity = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, image, title in zip(
        axes,
        (train["clean"], train["blocked"], samples[1]["clean"]),
        (
            "Unblocked training truth",
            "AZ70 aimed: blocked observation",
            "Unblocked held-out truth",
        ),
    ):
        c = ext(image)[0].numpy()
        mask_c = c > ext.edge_threshold
        _, count = label(mask_c, structure=np.ones((3, 3)))
        contour_connectivity.append(dict(image=title, components=int(count)))
        ax.imshow(image[0], origin="upper", cmap="inferno")
        rgba = np.zeros((*mask_c.shape, 4))
        rgba[..., :3] = [0, 1, 1]
        rgba[..., 3] = mask_c * 0.85
        ax.imshow(rgba, origin="upper")
        ax.set(
            xlim=(65, 195),
            ylim=(195, 65),
            title=f"{title}\n{count} connected contour component(s)",
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Pilot upper-contour check: tau=.58, sigma=5, edge threshold=.4")
    fig.savefig(OUT / "pilot_contours.png", dpi=150)
    plt.close(fig)

    def angular_error(pred, reference):
        # Flipped bitmap row increases downward. Target plane uses e and u axes.
        coordinates = contour_center_of_mass(torch.cat((reference, pred)))
        offsets = (coordinates + 0.5) * spacing - 128 * spacing
        points = aim[0, :3][None].repeat(2, 1)
        points[:, 0] += offsets[:, 0]
        points[:, 2] -= offsets[:, 1]
        vectors = F.normalize(points - hel_pos, dim=-1)
        return float(
            torch.atan2(
                torch.linalg.cross(vectors[0], vectors[1]).norm(),
                (vectors[0] * vectors[1]).sum(),
            )
            * 1000
        )

    with torch.no_grad():
        noise_floor = []
        for sample in samples[1:]:
            independent, _ = render(sample["sun"], sample["motor"], seed=19)
            noise_floor.append(angular_error(independent, sample["clean"]))
    histories = {}
    final = {}
    animations = {}
    grad_mask = torch.zeros_like(parameters)
    grad_mask[row, angle_index, :] = 1
    parameters.requires_grad_(True)
    hook = parameters.register_hook(lambda gradient: gradient * grad_mask)
    start = time.time()
    for blocked in (False, True):
        observation = train["blocked"] if blocked else train["clean"]
        gt = build_contour_ground_truth(
            observation,
            ext,
            torch.tensor([256, 256]),
            scenario.solar_tower,
            target,
            device,
        )
        for method in ("centroid", "contour"):
            key = f"{'blocked' if blocked else 'unblocked'}_{method}"
            with torch.no_grad():
                parameters.copy_(nominal)
            optimizer = torch.optim.Adam([parameters], lr=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, args.epochs, eta_min=2e-6
            )
            history = []
            frames = []
            for epoch in range(args.epochs + 1):
                optimizer.zero_grad()
                prediction, _ = render(train["sun"], train["motor"])
                if method == "centroid":
                    residual = (
                        contour_center_of_mass(prediction)
                        - contour_center_of_mass(observation)
                    ) * spacing
                    loss = residual.square().sum()
                else:
                    loss, _ = contour_loss(
                        prediction,
                        gt.contours,
                        gt.distance_maps,
                        gt.com_enu,
                        target,
                        torch.tensor([256, 256]),
                        scenario.solar_tower,
                        device,
                    )
                    loss = loss.mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite objective in {key}, epoch {epoch}")
                with torch.no_grad():
                    error = angular_error(prediction, train["clean"])
                    estimate = (
                        parameters[row, angle_index, :] - nominal[row, angle_index, :]
                    )
                    history.append(
                        dict(
                            epoch=epoch,
                            objective=float(loss),
                            training_unblocked_error_mrad=error,
                            parameter_error_mrad=float(
                                (estimate - truth_delta).norm() * 1000
                            ),
                        )
                    )
                    if epoch % 4 == 0 or epoch == args.epochs:
                        eval_flux, _ = render(
                            samples[1]["sun"], samples[1]["motor"], seed=19
                        )
                        frames.append(
                            (
                                epoch,
                                eval_flux[0].numpy(),
                                angular_error(eval_flux, samples[1]["clean"]),
                            )
                        )
                if epoch == args.epochs:
                    break
                loss.backward()
                optimizer.step()
                scheduler.step()
                with torch.no_grad():
                    delta = (parameters - nominal).clamp(-0.005, 0.005) * grad_mask
                    parameters.copy_(nominal + delta)
                if epoch % 30 == 0:
                    print(key, epoch, history[-1], flush=True)
            with torch.no_grad():
                errors = []
                for sample in samples[1:]:
                    predicted, _ = render(sample["sun"], sample["motor"], seed=19)
                    errors.append(angular_error(predicted, sample["clean"]))
                final[key] = dict(
                    mean_heldout_mrad=float(np.mean(errors)),
                    heldout_mrad=errors,
                    final=history[-1],
                    recovered_angle_delta_rad=(
                        parameters[row, angle_index] - nominal[row, angle_index]
                    ).tolist(),
                )
            histories[key] = history
            animations[key] = frames
            print(key, final[key], flush=True)
    hook.remove()
    payload = dict(
        scope="two actuator initial angles only; selected case; one training image",
        contour=dict(
            tau=0.58,
            sigma=5,
            edge_threshold=0.4,
            dice_mode="squared",
            beta=0.0001,
            gamma=0.3,
        ),
        epochs=args.epochs,
        rays=10,
        surface_points=args.surface_points,
        true_angle_delta_rad=truth_delta.tolist(),
        contour_connectivity=contour_connectivity,
        mean_heldout_noise_floor_mrad=float(np.mean(noise_floor)),
        samples=[
            {
                **s["record"],
                "motor_position": s["motor"][0].tolist(),
                "dataset_target_area_index": target_index,
                "target_name": TARGET_NAME,
                "blocked_fraction": s["fraction"],
                "motor_source": "synthetically recorded after applying true perturbations",
            }
            for s in samples
        ],
        results=final,
        histories=histories,
        elapsed_seconds=time.time() - start,
    )
    (OUT / "results.json").write_text(json.dumps(payload, indent=2))
    np.savez_compressed(
        OUT / "animation_data.npz",
        truth=samples[1]["clean"][0].numpy(),
        **{key: np.stack([f[1] for f in val]) for key, val in animations.items()},
    )
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for key, hist in histories.items():
        ax.plot(
            [h["epoch"] for h in hist],
            [h["parameter_error_mrad"] for h in hist],
            label=key,
        )
    ax.set(
        xlabel="Optimization step",
        ylabel="Two-angle parameter error [mrad]",
        title="BA72 synthetic two-angle calibration — known truth",
    )
    ax.legend()
    fig.savefig(OUT / "parameter_convergence.png", dpi=160)
    plt.close(fig)
    frames = []
    keys = list(animations)
    reference = ext._normalize(
        ext._denoise(ext._normalize(samples[1]["clean"][:, None]))
    )[0, 0].numpy()
    for index in range(len(animations[keys[0]])):
        fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)
        for ax, key in zip(axes.flat, keys):
            epoch, predicted, error = animations[key][index]
            ax.imshow(
                predicted / max(float(predicted.max()), 1e-12),
                cmap="inferno",
                origin="upper",
                vmin=0,
                vmax=1,
            )
            ax.contour(reference, levels=[0.3, 0.58], colors="cyan", linewidths=0.8)
            ax.set(xlim=(65, 195), ylim=(195, 65))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"Trained: {key.replace('_', ' / ')}\nheld-out ray error: {error:.3f} mrad",
                fontsize=10,
            )
        fig.suptitle(
            f"BA72: two-angle calibration | step {epoch}\nUnblocked held-out image; cyan = smoothed true boundary",
            fontsize=12,
        )
        fig.canvas.draw()
        frames.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        )
        plt.close(fig)
    frames[0].save(
        OUT / "convergence.gif",
        save_all=True,
        append_images=frames[1:] + [frames[-1]] * 10,
        duration=140,
        loop=0,
    )
    frames[-1].save(OUT / "final_comparison.png")
    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
