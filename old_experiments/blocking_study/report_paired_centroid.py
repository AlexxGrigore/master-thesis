"""Evaluate frozen kinematics on paired observations and reveal unblocked truth."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from artist.flux import get_center_of_mass
from artist.util import indices
from blocking_utils import one_hot_mask
from heliostat_context import load_neighbourhood_scenario
from paired_centroid_study import DATA, OUT, experiment

from utils.synth_data import _forward_pass


def angular_errors(
    points: np.ndarray, targets: np.ndarray, origin: np.ndarray
) -> np.ndarray:
    """Return exact reflected-ray angular separations from a fixed physical origin."""
    a = points[:, :3] - origin
    b = targets[:, :3] - origin
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1)) * 1000


def main() -> None:
    """Make common-metric curves, a paired test comparison, and a GT-reveal GIF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", choices=("all", "orientation"), default="all"
    )
    args = parser.parse_args()
    suffix = "_orientation" if args.variant == "orientation" else ""
    output = OUT / "orientation_only" if suffix else OUT
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device("cpu")
    scenario = load_neighbourhood_scenario(
        experiment.HELIOSTAT,
        "real",
        device,
        surface_points_per_facet=experiment.SURFACE_POINTS,
    )
    scenario.set_number_of_rays(experiment.EVALUATION_RAYS)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    row = hg.names.index(experiment.HELIOSTAT)
    nominal_angle = kin.actuators.optimizable_parameters.detach().clone()
    nominal_offset = kin.actuators.non_optimizable_parameters.detach().clone()
    truth = torch.load(DATA / "truth_checkpoint.pt", weights_only=False)
    origin = (hg.positions[row, :3] + truth["base_pos"][row]).numpy()
    generation = json.loads((DATA / "generation.json").read_text())
    train_records = [r for r in generation["records"] if r["split"] == "train"]
    representative = sorted(
        range(50), key=lambda i: train_records[i]["centroid_shift_mrad"]
    )[25]
    datasets = {}
    for split in ("train", "val", "test"):
        files = sorted((DATA / "paired" / split).glob("*.npz"))
        arrays = [np.load(f) for f in files]
        datasets[split] = {
            key: np.stack([a[key] for a in arrays]) for key in arrays[0].files
        }

    def restore(checkpoint):
        kin.translation_deviation_parameters.data.copy_(checkpoint["translation"])
        kin.rotation_deviation_parameters.data.copy_(checkpoint["rotation"])
        kin.actuators.optimizable_parameters.data.copy_(checkpoint["act_angle"])
        kin.actuators.non_optimizable_parameters.data.copy_(checkpoint["act_offset"])
        kin._base_position_deviation = checkpoint["base_pos"].clone()

    def from_history(entry):
        kin.translation_deviation_parameters.data[row] = torch.tensor(
            entry["translation"]
        )
        kin.rotation_deviation_parameters.data[row] = torch.tensor(entry["rotation"])
        kin.actuators.optimizable_parameters.data.copy_(nominal_angle)
        kin.actuators.optimizable_parameters.data[
            row, indices.actuator_initial_angle
        ] += torch.tensor(entry["actuator_angle"])
        kin.actuators.non_optimizable_parameters.data.copy_(nominal_offset)
        kin.actuators.non_optimizable_parameters.data[row, indices.actuator_offset] += (
            torch.tensor(entry["actuator_offset"])
        )
        kin._base_position_deviation = torch.zeros(hg.number_of_heliostats, 3)
        kin._base_position_deviation[row] = torch.tensor(entry["base_position"])

    @torch.no_grad()
    def evaluate(split):
        data = datasets[split]
        mask = one_hot_mask(row, len(data["sun"]), hg.number_of_heliostats, device)
        points, flux = _forward_pass(
            scenario,
            hg,
            torch.from_numpy(data["sun"]),
            mask,
            torch.from_numpy(data["target"]),
            kin._base_position_deviation,
            device,
            motor_positions=torch.from_numpy(data["motor"]),
        )
        return points.numpy(), flux.numpy()

    restore(truth)
    points, _ = evaluate("test")
    noise = angular_errors(points, datasets["test"]["unblocked_centroid"], origin)
    histories = {}
    frames = {}
    summaries = {}
    for arm in ("unblocked", "blocked"):
        arm_dir = OUT / f"{arm}{suffix}"
        records = json.loads((arm_dir / "kinematic_history.json").read_text())
        records = [
            r
            for r in records
            if r["epoch"] > experiment.STAGE1_EPOCHS
            and (r["epoch"] - experiment.STAGE1_EPOCHS) % 10 == 0
        ]
        checkpoint = torch.load(OUT / "stage1/stage1_checkpoint.pt", weights_only=False)
        records.insert(
            0,
            {
                "epoch": experiment.STAGE1_EPOCHS,
                "translation": checkpoint["translation"][row].tolist(),
                "rotation": checkpoint["rotation"][row].tolist(),
                "actuator_angle": (
                    checkpoint["act_angle"][row, indices.actuator_initial_angle]
                    - nominal_angle[row, indices.actuator_initial_angle]
                ).tolist(),
                "actuator_offset": (
                    checkpoint["act_offset"][row, indices.actuator_offset]
                    - nominal_offset[row, indices.actuator_offset]
                ).tolist(),
                "base_position": checkpoint["base_pos"][row].tolist(),
            },
        )
        history = []
        arm_frames = []
        for record in records:
            from_history(record)
            points, flux = evaluate("train")
            fitted = angular_errors(
                points, datasets["train"][arm + "_centroid"], origin
            )
            revealed = angular_errors(
                points, datasets["train"]["unblocked_centroid"], origin
            )
            test_points, _ = evaluate("test")
            heldout = angular_errors(
                test_points, datasets["test"]["unblocked_centroid"], origin
            )
            epoch = record["epoch"] - experiment.STAGE1_EPOCHS
            history.append(
                dict(
                    epoch=epoch,
                    train_observation_mrad=float(fitted.mean()),
                    train_unblocked_mrad=float(revealed.mean()),
                    test_unblocked_mrad=float(heldout.mean()),
                )
            )
            arm_frames.append(
                dict(
                    epoch=epoch,
                    prediction=flux[representative].copy(),
                    observation_error=float(fitted[representative]),
                    unblocked_error=float(revealed[representative]),
                )
            )
        restore(torch.load(arm_dir / "stage2_checkpoint.pt", weights_only=False))
        points, flux = evaluate("train")
        fitted = angular_errors(points, datasets["train"][arm + "_centroid"], origin)
        revealed = angular_errors(
            points, datasets["train"]["unblocked_centroid"], origin
        )
        test_points, _ = evaluate("test")
        heldout_unblocked = angular_errors(
            test_points, datasets["test"]["unblocked_centroid"], origin
        )
        heldout_blocked = angular_errors(
            test_points, datasets["test"]["blocked_centroid"], origin
        )
        summaries[arm] = dict(
            train_observation_mrad=float(fitted.mean()),
            train_unblocked_mrad=float(revealed.mean()),
            test_blocked_mean_mrad=float(heldout_blocked.mean()),
            test_blocked_median_mrad=float(np.median(heldout_blocked)),
            test_blocked_per_sample_mrad=heldout_blocked.tolist(),
            test_unblocked_mean_mrad=float(heldout_unblocked.mean()),
            test_unblocked_median_mrad=float(np.median(heldout_unblocked)),
            test_unblocked_per_sample_mrad=heldout_unblocked.tolist(),
        )
        with (arm_dir / "stage2_epoch_history.csv").open() as handle:
            epoch_records = list(csv.DictReader(handle))
        summaries[arm]["selected_epoch"] = int(
            min(epoch_records, key=lambda entry: float(entry["val_loss"]))["epoch"]
        )
        arm_frames.append(
            dict(
                epoch="selected",
                prediction=flux[representative].copy(),
                observation_error=float(fitted[representative]),
                unblocked_error=float(revealed[representative]),
            )
        )
        histories[arm] = history
        frames[arm] = arm_frames
    restore(torch.load(OUT / "stage1/stage1_checkpoint.pt", weights_only=False))
    s1_points, _ = evaluate("test")
    stage1 = angular_errors(s1_points, datasets["test"]["unblocked_centroid"], origin)
    report = dict(
        stage1_test_unblocked_mean_mrad=float(stage1.mean()),
        true_parameters_noise_floor_mrad=float(noise.mean()),
        summaries=summaries,
        histories=histories,
        representative_train_index=representative,
        representative_selection="median blocking-induced training centroid shift",
    )
    report["parameter_set"] = (
        "four rotation deviations and two actuator initial angles"
        if suffix
        else "all trainable kinematic parameters"
    )
    (output / "paired_evaluation.json").write_text(json.dumps(report, indent=2))

    colors = {"unblocked": "#2878a0", "blocked": "#d86b32"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for arm in histories:
        for ax, key in zip(
            axes,
            ("train_observation_mrad", "train_unblocked_mrad", "test_unblocked_mrad"),
        ):
            ax.plot(
                [h["epoch"] for h in histories[arm]],
                [h[key] for h in histories[arm]],
                color=colors[arm],
                label=f"Trained on {arm} GT",
            )
            summary_key = (
                "test_unblocked_mean_mrad" if key == "test_unblocked_mrad" else key
            )
            ax.scatter(
                summaries[arm]["selected_epoch"],
                summaries[arm][summary_key],
                marker="*",
                s=110,
                color=colors[arm],
                edgecolors="black",
                zorder=5,
            )
            ax.set(xlabel="Stage-2 epoch", ylabel="Mean centroid ray error [mrad]")
            ax.grid(alpha=0.2)
    for ax, title in zip(
        axes,
        (
            "Fit to training observations",
            "Training positions: reveal unblocked truth",
            "Unblocked test: 20 unseen positions",
        ),
    ):
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    parameter_label = "orientation parameters only" if suffix else "all parameters"
    fig.suptitle(
        "BA72 | 50 images | centroid loss | "
        f"{parameter_label} | prediction omits blocking"
    )
    fig.savefig(output / "convergence_and_reveal.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    x = np.arange(20)
    ax.bar(
        x - 0.2,
        summaries["unblocked"]["test_unblocked_per_sample_mrad"],
        width=0.4,
        color=colors["unblocked"],
        label="Unblocked training",
    )
    ax.bar(
        x + 0.2,
        summaries["blocked"]["test_unblocked_per_sample_mrad"],
        width=0.4,
        color=colors["blocked"],
        label="Blocked training",
    )
    ax.set(
        xlabel="Unblocked test sample",
        ylabel="Centroid ray error [mrad]",
        title="Frozen fitted kinematics on the same unblocked test set",
    )
    ax.legend()
    fig.savefig(output / "test_comparison.png", dpi=160)
    plt.close(fig)

    gif_frames = []
    crop_center = get_center_of_mass(
        bitmaps=torch.from_numpy(
            datasets["train"]["unblocked"][representative : representative + 1]
        )
    )[0].numpy()
    n_frames = min(len(frames["blocked"]), len(frames["unblocked"]))
    for index in range(n_frames + 6):
        reveal = index >= n_frames
        fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
        for ax, arm in zip(axes, ("unblocked", "blocked")):
            frame = frames[arm][min(index, n_frames - 1)]
            gt = datasets["train"]["unblocked" if reveal else arm][representative]
            pred = frame["prediction"]
            rgb = np.zeros((*gt.shape, 3))
            rgb[..., 0] = np.sqrt(np.clip(pred / pred.max(), 0, 1))
            rgb[..., 1] = np.sqrt(np.clip(gt / gt.max(), 0, 1))
            ax.imshow(rgb, origin="lower")
            centroids = get_center_of_mass(
                bitmaps=torch.from_numpy(np.stack((pred, gt)))
            ).numpy()
            ax.plot(
                *centroids[0],
                "+",
                color="cyan",
                ms=12,
                mew=2,
                label="Predicted centroid",
            )
            ax.plot(
                *centroids[1],
                "o",
                mfc="none",
                mec="white",
                ms=9,
                mew=1.5,
                label="GT centroid",
            )
            # Keep the prediction stationary on screen when GT is revealed.
            cx, cy = crop_center
            ax.set(xlim=(cx - 65, cx + 65), ylim=(cy - 65, cy + 65))
            error = frame["unblocked_error"] if reveal else frame["observation_error"]
            ax.set_title(
                f"Trained on {arm} GT\nExample centroid error: {error:.3f} mrad",
                fontsize=11,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        phase = (
            "REVEAL: GT blocking disabled; fitted parameters frozen"
            if reveal
            else f"Training against observations | epoch {frames['blocked'][index]['epoch']}"
        )
        fig.suptitle(
            f"{phase}\nRed = prediction; green = GT; yellow = overlap\n"
            "Centroids: cyan + = prediction; white circle = GT",
            fontsize=11,
        )
        fig.canvas.draw()
        gif_frames.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        )
        plt.close(fig)
    gif_frames[0].save(
        output / "training_then_unblocked_reveal.gif",
        save_all=True,
        append_images=gif_frames[1:],
        duration=250,
        loop=0,
    )
    gif_frames[-1].save(output / "unblocked_reveal.png")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
