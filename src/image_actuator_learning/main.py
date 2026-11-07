"""Cache, train and evaluate the shared image-conditioned actuator pilot.

Run from src: python -m image_actuator_learning.main --help
"""

import argparse
import hashlib
import json
import logging
import random
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from artist_extensions.projection_loss import MultiScaleProjectionLoss
from fine_error_learning.data import load_measurements_for_cfg
from fine_error_learning.pipeline import focal_spot_centroid_loss, predict_flux
from fine_error_learning.warm_start import load_warm_start_state
from image_actuator_learning import config
from image_actuator_learning.model import ImageActuatorCorrection, inject_angles

LOG = logging.getLogger(__name__)


def context_values(state, measurements):
    """Build raw [N,35] context in a fixed documented order."""
    n = measurements.n
    return torch.cat(
        (
            state.theta_kr.expand(n, -1),
            state.heliostat_position.expand(n, -1),
            measurements.raw_scalars(),
        ),
        dim=1,
    )


def fingerprint(cfg, hid, split, cohort_hash):
    """Identify immutable source geometry/calibration and render configuration."""
    files = [
        Path(cfg.SCENARIO_PATH_TEMPLATE.format(heliostat_id=hid)),
        Path(cfg.STAGE1_CHECKPOINT_DIR) / hid / "stage1_checkpoint.pt",
        Path(cfg.REAL_BENCHMARK_CSV),
    ]
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    return dict(
        source_sha256=hashes,
        cohort_sha256=cohort_hash,
        split=split,
        surface_points=cfg.SURFACE_POINTS_PER_FACET,
        rays=cfg.rays,
        blur_sigma=cfg.PREDICTED_FLUX_BLUR_SIGMA,
        seed=config.SEED,
    )


def load_state(hid, cfg, device):
    """Load one frozen heliostat on the requested device."""
    state = load_warm_start_state(hid, cfg, device)
    state.scenario.set_number_of_rays(cfg.rays)
    return state


def prepare_cache(hid, split, cfg, device, cache_root, cohort_hash, cap=None):
    """Create an aligned measured/baseline cache; reject stale existing caches."""
    path = cache_root / split / f"{hid}.pt"
    provenance = fingerprint(cfg, hid, split, cohort_hash)
    provenance["cap"] = cap
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["provenance"] != provenance:
            raise ValueError(f"Stale cache: {path}; choose a new cache directory")
        return payload
    state = load_state(hid, cfg, device)
    measurements = load_measurements_for_cfg(
        cfg, split, hid, state.heliostat_group, state.scenario, device
    )
    if measurements is None:
        raise ValueError(f"No measurements: {hid}/{split}")
    if split == "train" and measurements.n != config.TRAIN_SAMPLES:
        raise ValueError(f"{hid}: expected 50 valid train images, got {measurements.n}")
    if split in ("val", "test") and measurements.n != 20:
        raise ValueError(
            f"{hid}/{split}: expected 20 valid images, got {measurements.n}"
        )
    measurements = measurements.capped(cap)
    baseline = torch.empty_like(measurements.flux)
    with torch.no_grad():
        for start in range(0, measurements.n, 4):
            end = min(start + 4, measurements.n)
            flux, _, order = predict_flux(
                state,
                state.theta_kr,
                measurements.incident_rays[start:end],
                measurements.motor_positions[start:end],
                measurements.target_indices[start:end],
                device,
                config.SEED,
            )
            if len(torch.unique(order)) != end - start:
                raise RuntimeError("Renderer sampler order is not a permutation")
            baseline[start + order] = flux
    if not torch.isfinite(baseline).all() or (baseline.sum((-2, -1)) <= 0).any():
        raise RuntimeError(
            f"{hid}/{split}: invalid or off-target baseline; inspect before training"
        )
    measured = measurements.flux.clamp_min(0)
    measured = measured / measured.amax((-2, -1), keepdim=True).clamp_min(1e-12)
    payload = dict(
        provenance=provenance,
        images=torch.stack((measured, baseline), dim=1).cpu(),
        context=context_values(state, measurements).cpu(),
        incident_rays=measurements.incident_rays.cpu(),
        motor_positions=measurements.motor_positions.cpu(),
        target_indices=measurements.target_indices.cpu(),
        focal_spots=measurements.focal_spots.cpu(),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    LOG.info("Cached %s/%s: %d observations", hid, split, measurements.n)
    return payload


def render_sample(model, state, payload, index, device):
    """Predict a per-image angle update and render it with autograd intact."""
    images = payload["images"][index : index + 1].to(device)
    context = payload["context"][index : index + 1].to(device)
    angles = model(images, context)[0]
    flux, resolution, order = predict_flux(
        state,
        inject_angles(state.theta_kr, angles),
        payload["incident_rays"][index : index + 1].to(device),
        payload["motor_positions"][index : index + 1].to(device),
        payload["target_indices"][index : index + 1].to(device),
        device,
        config.SEED,
    )
    if not torch.isfinite(flux).all() or flux.detach().sum() <= 0:
        raise RuntimeError(
            "Corrected flux is invalid/off target; reduce correction bound"
        )
    targets = payload["target_indices"][index : index + 1].to(device)[order]
    focal = payload["focal_spots"][index : index + 1].to(device)[order]
    squared, _ = focal_spot_centroid_loss(
        flux, focal, targets, resolution, state.scenario, device
    )
    distance = torch.linalg.vector_norm(
        context[0, 32:35] - (state.heliostat_position + state.theta_kr[21:24])
    )
    mrad_squared = squared * (1000.0 / distance.clamp_min(1)).square()
    return flux, images[:, 0][order], angles, mrad_squared


def evaluate(model, ids, cfg, device, cache, cohort_hash, split, cap):
    """Score image-conditioned updates; report baseline and corrected pointing."""
    rows = []
    model.eval()
    with torch.no_grad():
        for hid in ids:
            payload = prepare_cache(hid, split, cfg, device, cache, cohort_hash)
            state = load_state(hid, cfg, device)
            indices = list(range(len(payload["images"])))
            if cap is not None:
                indices = indices[:cap]
            for i in indices:
                _, _, angles, error = render_sample(model, state, payload, i, device)
                # Same coordinate conversion and target distance for both predictions.
                from artist.util import indices as artist_indices

                baseline_sq, _ = focal_spot_centroid_loss(
                    payload["images"][i : i + 1, 1].to(device),
                    payload["focal_spots"][i : i + 1].to(device),
                    payload["target_indices"][i : i + 1].to(device),
                    torch.tensor([artist_indices.bitmap_resolution] * 2, device=device),
                    state.scenario,
                    device,
                )
                distance = torch.linalg.vector_norm(
                    payload["context"][i, 32:35].to(device)
                    - (state.heliostat_position + state.theta_kr[21:24])
                )
                rows.append(
                    dict(
                        heliostat=hid,
                        sample=i,
                        baseline_mrad=float(baseline_sq.sqrt()[0] * 1000 / distance),
                        corrected_mrad=float(error.sqrt()[0]),
                        delta_mrad=(angles * 1000).tolist(),
                    )
                )
    return rows


def main():
    """Run an explicit preparation, smoke, training or evaluation action."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cache", "train", "evaluate", "smoke"))
    parser.add_argument("--root", type=Path, default=config.ROOT)
    parser.add_argument("--cohort", type=Path, default=config.COHORT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument(
        "--loss", choices=("projection", "centroid"), default="projection"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--reserved-heliostats", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(config.SEED)
    random.seed(config.SEED)
    torch.set_num_threads(4)
    cfg = SimpleNamespace(**config.paths(args.root), rays=config.RAYS)
    cohort = json.loads(args.cohort.read_text())
    cohort_hash = hashlib.sha256(args.cohort.read_bytes()).hexdigest()
    ids = cohort["train_ids"]
    if len(ids) != 64 or len(set(ids)) != 64:
        raise ValueError("Expected exactly 64 unique training heliostats")
    device = torch.device(args.device)
    cache = args.cache or args.root / "outputs/image_actuator_learning/cache"
    args.output.mkdir(parents=True, exist_ok=True)
    model = ImageActuatorCorrection(config.ANGLE_BOUND_MRAD).to(device)
    projection = MultiScaleProjectionLoss(
        scale_weights=(0.5, 0.3, 0.2), projection_weight=config.PROJECTION_WEIGHT
    ).to(device)
    if args.action == "smoke":
        cfg.SURFACE_POINTS_PER_FACET = 5
        cfg.rays = 2
        cache = args.output / "smoke_cache"
        hid = ids[0]
        payload = prepare_cache(hid, "train", cfg, device, cache, cohort_hash, cap=2)
        model.context_mean.copy_(payload["context"].mean(0))
        model.context_std.copy_(payload["context"].std(0).clamp_min(1e-3))
        state = load_state(hid, cfg, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
        losses = []
        for loss_name in ("projection", "centroid"):
            optimizer.zero_grad()
            flux, target, angles, error = render_sample(
                model, state, payload, 0, device
            )
            loss = (
                projection(flux, target).mean()
                if loss_name == "projection"
                else error.mean()
            )
            loss.backward()
            grad = model.head[-1].weight.grad
            if grad is None or not torch.isfinite(grad).all() or grad.norm() == 0:
                raise RuntimeError("No finite nonzero renderer-to-network gradient")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(
                dict(
                    loss=loss_name,
                    value=float(loss.detach()),
                    gradient_norm=float(grad.norm()),
                )
            )
        report = dict(
            heliostat=hid,
            parameters=sum(p.numel() for p in model.parameters()),
            checks=losses,
            surface_points=5,
            rays=2,
            note="Wiring/gradient smoke only; not a scientific performance result",
        )
        (args.output / "smoke.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return
    if args.action == "evaluate":
        if args.checkpoint is None:
            parser.error("evaluate requires --checkpoint")
        saved = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if saved["cohort_hash"] != cohort_hash:
            raise ValueError("Checkpoint/cohort mismatch")
        model.load_state_dict(saved["model"])
        evaluation_ids = (
            cohort["reserved_test_ids"] if args.reserved_heliostats else ids
        )
        rows = evaluate(
            model, evaluation_ids, cfg, device, cache, cohort_hash, args.split, None
        )
        (args.output / f"{args.split}_metrics.json").write_text(
            json.dumps(rows, indent=2)
        )
        baseline_mean = sum(r["baseline_mrad"] for r in rows) / len(rows)
        corrected_mean = sum(r["corrected_mrad"] for r in rows) / len(rows)
        (args.output / "EVALUATION.md").write_text(
            "# Image-conditioned correction evaluation\n\n"
            f"Split: {args.split}. Heliostats: {len(evaluation_ids)}. Observations: {len(rows)}.\n\n"
            f"Mean baseline centroid error: {baseline_mean:.4f} mrad.\n\n"
            f"Mean corrected centroid error: {corrected_mean:.4f} mrad.\n\n"
            "Each evaluated measurement was supplied to the network as an input. "
            "These are image-conditioned fitting results, not image-free prediction results.\n"
        )
        return
    contexts = []
    for hid in ids:
        payload = prepare_cache(hid, "train", cfg, device, cache, cohort_hash)
        contexts.append(payload["context"])
        prepare_cache(hid, "val", cfg, device, cache, cohort_hash)
    if args.action == "cache":
        return
    if (args.output / "best.pt").exists():
        raise FileExistsError("Choose a new output directory; best.pt already exists")
    all_context = torch.cat(contexts).to(device)
    model.context_mean.copy_(all_context.mean(0))
    model.context_std.copy_(all_context.std(0).clamp_min(1e-3))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    manifest = dict(
        cohort_hash=cohort_hash,
        loss=args.loss,
        seed=config.SEED,
        epochs=args.epochs,
        rays=cfg.rays,
        surface_points=cfg.SURFACE_POINTS_PER_FACET,
        observations_per_heliostat=config.OBSERVATIONS_PER_HELIOSTAT,
        validation_samples=config.VALIDATION_SAMPLES,
        projection_weight=config.PROJECTION_WEIGHT,
        angle_bound_mrad=config.ANGLE_BOUND_MRAD,
        residual_weight=config.RESIDUAL_WEIGHT,
        parameters=sum(p.numel() for p in model.parameters()),
        evaluation="Image-conditioned correction of the supplied measurement; not image-free forecasting",
    )
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2))
    best, history = float("inf"), []
    # Cyclic shuffled queues cover all 50 observations before repeating any.
    queues = {hid: [] for hid in ids}
    for epoch in range(args.epochs):
        started = time.monotonic()
        model.train()
        order = random.sample(ids, len(ids))
        total = 0.0
        for hid in order:
            payload = prepare_cache(hid, "train", cfg, device, cache, cohort_hash)
            state = load_state(hid, cfg, device)
            chosen = []
            for _ in range(config.OBSERVATIONS_PER_HELIOSTAT):
                if not queues[hid]:
                    queues[hid] = random.sample(range(50), 50)
                chosen.append(queues[hid].pop())
            optimizer.zero_grad()
            for i in chosen:
                flux, target, angles, error = render_sample(
                    model, state, payload, i, device
                )
                data_loss = (
                    projection(flux, target).mean()
                    if args.loss == "projection"
                    else error.mean()
                )
                penalty = (
                    config.RESIDUAL_WEIGHT * (angles / model.bound).square().mean()
                )
                objective = (data_loss + penalty) / len(chosen)
                if not torch.isfinite(objective):
                    raise RuntimeError(f"Nonfinite objective: {hid}/{i}")
                objective.backward()
                total += float(objective.detach()) / len(ids)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
        rows = evaluate(
            model,
            ids,
            cfg,
            device,
            cache,
            cohort_hash,
            "val",
            config.VALIDATION_SAMPLES,
        )
        score = sum(r["corrected_mrad"] for r in rows) / len(rows)
        history.append(
            dict(
                epoch=epoch + 1,
                objective=total,
                validation_mrad=score,
                seconds=time.monotonic() - started,
            )
        )
        checkpoint = dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            cohort_hash=cohort_hash,
            run=manifest,
            epoch=epoch + 1,
        )
        torch.save(checkpoint, args.output / "last.pt")
        if score < best:
            best = score
            torch.save(checkpoint, args.output / "best.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2))
        (args.output / "TRAINING.md").write_text(
            "# Image-conditioned actuator correction training\n\n"
            f"Loss: {args.loss}. Best validation centroid error: {best:.4f} mrad.\n\n"
            "| Epoch | Objective | Validation centroid mrad | Seconds |\n"
            "|---:|---:|---:|---:|\n"
            + "".join(
                f"| {r['epoch']} | {r['objective']:.6g} | {r['validation_mrad']:.4f} | {r['seconds']:.1f} |\n"
                for r in history
            )
        )
        LOG.info(
            "Epoch %d: loss %.6g, validation %.3f mrad, %.1fs",
            epoch + 1,
            total,
            score,
            history[-1]["seconds"],
        )


if __name__ == "__main__":
    main()
