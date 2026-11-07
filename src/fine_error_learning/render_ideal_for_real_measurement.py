"""Render an ideal-surface focal spot at a real PAINT measurement's conditions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch


def main() -> None:
    """Ray-trace one ideal-surface flux using recorded sun, motors, and target."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--heliostat", required=True)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--flux", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage1-checkpoint-dir",
        type=Path,
        default=None,
        help="Optional per-heliostat Stage-1 checkpoint root for a calibrated render.",
    )
    parser.add_argument("--surface-points", type=int, default=50)
    parser.add_argument("--rays", type=int, default=50)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    source_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(source_root))
    from artist.io.paint_calibration_parser import PaintCalibrationDataParser
    from fine_error_learning.pipeline import predict_flux
    from fine_error_learning.warm_start import load_warm_start_state

    device = torch.device("cpu")
    cfg = SimpleNamespace(
        SCENARIO_PATH_TEMPLATE=str(args.scenario),
        WARM_START="stage1" if args.stage1_checkpoint_dir else "nominal",
        STAGE1_CHECKPOINT_DIR=args.stage1_checkpoint_dir,
        SURFACE_POINTS_PER_FACET=args.surface_points,
    )
    state = load_warm_start_state(args.heliostat, cfg, device)
    parser_data = PaintCalibrationDataParser(centroid_extraction_method="UTIS")
    mapping = [(args.heliostat, [args.calibration], [args.flux])]
    _, _, incident_rays, motor_positions, _, target_indices = (
        parser_data.parse_data_for_reconstruction(
            heliostat_data_mapping=mapping,
            heliostat_group=state.heliostat_group,
            scenario=state.scenario,
            device=device,
        )
    )
    state.scenario.set_number_of_rays(args.rays)
    predicted, _, _ = predict_flux(
        state=state,
        theta_final=state.theta_kr,
        incident_rays=incident_rays[:1],
        motor_positions=motor_positions[:1],
        target_indices=target_indices[:1],
        device=device,
        random_seed=0,
    )
    image = predicted[0].detach().cpu().numpy().astype(np.float32)
    image /= max(float(image.max()), 1e-12)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(6.4, 5.6), constrained_layout=True)
    rendered = axis.imshow(image, cmap="inferno", vmin=0.0, vmax=1.0, origin="lower")
    axis.set_title(
        f"Ideal-surface ARTIST flux — {args.heliostat}\n"
        f"same recorded sun, motor positions, and target; "
        f"{'Stage-1 calibrated' if args.stage1_checkpoint_dir else 'nominal kinematics'} "
        f"({args.rays} rays/point)"
    )
    axis.set_xlabel("target pixel x")
    axis.set_ylabel("target pixel y")
    fig.colorbar(rendered, ax=axis, label="peak-normalized flux")
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
