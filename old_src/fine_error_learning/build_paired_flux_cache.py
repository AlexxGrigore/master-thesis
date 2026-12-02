"""Build a read-only Stage-1 predicted-flux cache for paired-image FEL.

For every real calibration measurement, the cached model image follows the
agreed preprocessing exactly: peak normalize, Gaussian blur (sigma=1.5 px by
default), then peak normalize again. Ground-truth images are not modified or
copied; they are peak-normalized only when loaded by ``build_model_tokens``.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as functional

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from artist.util import get_device, set_logger_config

from fine_error_learning import data as fel_data
from fine_error_learning import pipeline as fel_pipeline
from fine_error_learning import warm_start as fel_warm_start


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=pathlib.Path, required=True)
    parser.add_argument("--scenario-template", required=True)
    parser.add_argument("--benchmark-csv", type=pathlib.Path, required=True)
    parser.add_argument("--calibration-dir", type=pathlib.Path, required=True)
    parser.add_argument("--flux-dir", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--heliostats", nargs="+", default=None)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--surface-points", type=int, default=50)
    parser.add_argument("--rays", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--blur-sigma", type=float, default=1.5)
    return parser.parse_args()


def _gaussian_blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply a differentiability-independent Gaussian blur to ``[N,H,W]``."""
    if sigma <= 0:
        return images
    radius = max(1, int(4.0 * sigma + 0.5))
    coords = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    kernel = torch.exp(-0.5 * (coords / sigma).square())
    kernel = kernel / kernel.sum()
    x = images.unsqueeze(1)
    x = functional.conv2d(
        x, kernel.view(1, 1, 1, -1), padding=(0, radius)
    )
    x = functional.conv2d(
        x, kernel.view(1, 1, -1, 1), padding=(radius, 0)
    )
    return x.squeeze(1)


@torch.no_grad()
def main() -> None:
    args = _parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing cache: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    set_logger_config()
    device = get_device()

    cfg = SimpleNamespace(
        WARM_START="stage1",
        STAGE1_CHECKPOINT_DIR=args.checkpoint_dir,
        SCENARIO_PATH_TEMPLATE=args.scenario_template,
        SURFACE_POINTS_PER_FACET=args.surface_points,
        REAL_DATA=True,
        REAL_BENCHMARK_CSV=args.benchmark_csv,
        REAL_CALIBRATION_DIR=args.calibration_dir,
        REAL_FLUX_DIR=args.flux_dir,
        PAIRED_IMAGES=False,
    )
    heliostat_ids = args.heliostats or fel_data.discover_heliostat_ids(
        args.checkpoint_dir
    )
    counts: dict[str, dict[str, int]] = {}
    for split in args.splits:
        split_dir = args.output_dir / split
        split_dir.mkdir()
        counts[split] = {}
        for hid in heliostat_ids:
            state = fel_warm_start.load_warm_start_state(hid, cfg, device)
            measurements = fel_data.load_measurements_for_cfg(
                cfg, split, hid, state.heliostat_group, state.scenario, device
            )
            if measurements is None:
                continue
            state.scenario.set_number_of_rays(args.rays)
            ordered_batches: list[torch.Tensor] = []
            for start in range(0, measurements.n, args.batch_size):
                end = min(start + args.batch_size, measurements.n)
                flux, _, sampler_indices = fel_pipeline.predict_flux(
                    state=state,
                    theta_final=state.theta_kr.to(device),
                    incident_rays=measurements.incident_rays[start:end],
                    motor_positions=measurements.motor_positions[start:end],
                    target_indices=measurements.target_indices[start:end],
                    device=device,
                    random_seed=123 + start,
                )
                ordered = torch.empty_like(flux)
                ordered[sampler_indices] = flux
                ordered_batches.append(ordered)
            predicted = torch.cat(ordered_batches)
            predicted = predicted / predicted.amax(
                dim=(-2, -1), keepdim=True
            ).clamp_min(1e-12)
            predicted = _gaussian_blur(predicted, args.blur_sigma)
            predicted = predicted / predicted.amax(
                dim=(-2, -1), keepdim=True
            ).clamp_min(1e-12)
            torch.save(
                {"predicted_flux": predicted.cpu().to(torch.float16)},
                split_dir / f"{hid}.pt",
            )
            counts[split][hid] = measurements.n

    metadata = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "scenario_template": args.scenario_template,
        "surface_points_per_facet": args.surface_points,
        "rays_per_surface_point": args.rays,
        "blur_sigma_pixels": args.blur_sigma,
        "ground_truth_preprocessing": "peak_normalize_at_model_load",
        "predicted_preprocessing": "peak_normalize -> gaussian_blur -> peak_normalize",
        "counts": counts,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
