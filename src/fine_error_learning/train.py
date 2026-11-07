"""
Training loop for fine_error_learning.

One shared FelTransformerModel across all heliostats. One training sample =
one heliostat = its measurement set. Per heliostat the model predicts Δθ from
K measurement tokens; θ_final = θ_KR + Δθ is written functionally into the
kinematics and the stage-2 focal-spot centroid loss is ray-traced through
ARTIST (fresh HeliostatRayTracer per mini-batch, recorded motor positions).

Saves to output_dir/:
    fel_model_best.pt    — model state_dict at the best val centroid error [mrad]
    scaler_stats.json    — train-split scalar standardization statistics
    on_target.json       — per-heliostat on-target fraction under θ_KR
    history.csv          — epoch, train_loss, val_loss, val_mrad, lr
    loss_curves.png      — train/val loss and val mrad curves
    summary.md           — short run summary
"""

from __future__ import annotations

import csv
import json
import logging
import os
import pathlib
import socket
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from artist.util import indices
from artist_extensions.contour_loss import (
    ContourExtractor,
    ContourGroundTruth,
    WortbergContourLoss,
    build_contour_ground_truth,
)
from artist_extensions.loss_functions_ext import robust_reduce_squared
from artist_extensions.projection_loss import MultiScaleProjectionLoss
from fine_error_learning import data as fel_data
from fine_error_learning import pipeline as fel_pipeline
from fine_error_learning import warm_start as fel_warm_start
from fine_error_learning.model import build_model

log = logging.getLogger(__name__)


def _heliostat_batches(heliostat_ids: list[str], batch_size: int):
    for start in range(0, len(heliostat_ids), batch_size):
        yield heliostat_ids[start : start + batch_size]


def _model_inputs(state, measurements, cfg, scaler, device, generator):
    """Token batch [1, K, ...] + normalized globals for one heliostat."""
    flux, scalars, mask = fel_data.build_model_tokens(
        measurements, cfg.K_TOKENS, scaler[0], scaler[1], generator=generator
    )
    return (
        flux.unsqueeze(0),
        scalars.unsqueeze(0),
        mask.unsqueeze(0),
        state.theta_kr.to(device).unsqueeze(0),
        state.heliostat_position.to(device).unsqueeze(0),
    )


def _pointing_loss(
    centroid_m_squared: torch.Tensor,
    direction_mrad_squared: torch.Tensor,
    delta: torch.Tensor,
    state,
    cfg,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return total, centroid, and direction objectives in angular units."""
    centroid_mrad_squared = (
        centroid_m_squared / (state.hel_dist_m * state.hel_dist_m) * 1e6
    )
    centroid_loss = robust_reduce_squared(
        centroid_mrad_squared,
        mode=cfg.LOSS_REDUCTION,
        delta=cfg.HUBER_DELTA_MRAD,
    )
    direction_loss = robust_reduce_squared(
        direction_mrad_squared,
        mode=cfg.LOSS_REDUCTION,
        delta=cfg.HUBER_DELTA_MRAD,
    )
    active = delta[list(cfg.ACTIVE_OUTPUT_INDICES)].mul(1000.0)
    residual_loss = active.square().mean()
    total = (
        centroid_loss
        + cfg.DIRECTION_LOSS_WEIGHT * direction_loss
        + cfg.RESIDUAL_L2_WEIGHT * residual_loss
    )
    return total, centroid_loss, direction_loss


def _build_contour_cache(
    train_data: dict,
    states: dict,
    extractor: ContourExtractor,
    device: torch.device,
) -> dict[str, ContourGroundTruth]:
    """Precompute the fixed target side of the contour loss once per run."""
    bitmap_resolution = torch.tensor(
        [indices.bitmap_resolution, indices.bitmap_resolution], device=device
    )
    cache = {}
    for hid, measurements in train_data.items():
        target = build_contour_ground_truth(
            measured_flux=measurements.flux,
            extractor=extractor,
            bitmap_resolution=bitmap_resolution,
            solar_tower=states[hid].scenario.solar_tower,
            target_area_indices=measurements.target_indices,
            device=device,
        )
        # The target is constant and requires less precision than the live
        # predicted branch. Half storage keeps the 360-heliostat cache around
        # 4.7 GB instead of about 9.4 GB on the A40.
        cache[hid] = ContourGroundTruth(
            contours=target.contours.half(),
            distance_maps=target.distance_maps.half(),
            com_enu=target.com_enu.float(),
        )
    return cache


def run(cfg, device: torch.device, output_dir: pathlib.Path) -> dict:
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.RANDOM_SEED)

    # ------------------------------------------------------------------ #
    # Warm start + data                                                    #
    # ------------------------------------------------------------------ #
    heliostat_ids = cfg.HELIOSTAT_IDS or fel_data.discover_heliostat_ids(
        cfg.STAGE1_CHECKPOINT_DIR
    )
    log.info(f"Heliostats: {len(heliostat_ids)}  |  warm start: {cfg.WARM_START}")

    states: dict[str, fel_warm_start.WarmStartState] = {}
    train_data: dict[str, fel_data.HeliostatMeasurements] = {}
    val_data: dict[str, fel_data.HeliostatMeasurements] = {}
    for hid in heliostat_ids:
        state = fel_warm_start.load_warm_start_state(hid, cfg, device)
        train = fel_data.load_measurements_for_cfg(
            cfg, "train", hid, state.heliostat_group, state.scenario, device
        )
        if train is None:
            log.warning(f"  {hid}: no train data — skipped")
            continue
        val = fel_data.load_measurements_for_cfg(
            cfg, "val", hid, state.heliostat_group, state.scenario, device
        )
        max_m = getattr(cfg, "MAX_MEASUREMENTS", None)
        train = train.capped(max_m)
        if val is not None:
            val = val.capped(max_m)
        states[hid] = state
        train_data[hid] = train
        if val is not None:
            val_data[hid] = val
        state.scenario.set_number_of_rays(cfg.TRAIN_RAYS)
        log.info(f"  {hid}: {train.n} train / {val.n if val else 0} val measurements")

    heliostat_ids = [h for h in heliostat_ids if h in states]
    if not heliostat_ids:
        raise RuntimeError("No heliostats with both a warm start and train data.")

    # Scalar standardization from the train split.
    scaler = fel_data.compute_scaler(list(train_data.values()))
    fel_data.save_scaler(scaler[0], scaler[1], output_dir / "scaler_stats.json")

    # On-target fraction under θ_KR (plan deliverable — the focal-spot loss
    # has no gradient for off-target heliostats).
    log.info("On-target fraction under θ_KR (warm start):")
    for hid in heliostat_ids:
        fel_warm_start.measure_on_target_fraction(
            states[hid],
            train_data[hid],
            device,
            max_measurements=cfg.ON_TARGET_MAX_MEASUREMENTS,
            n_rays=cfg.ON_TARGET_RAYS,
        )
    with open(output_dir / "on_target.json", "w") as f:
        json.dump(
            {
                hid: {
                    "on_target_fraction": states[hid].on_target_fraction,
                    "mean_error_m": states[hid].on_target_mean_error_m,
                }
                for hid in heliostat_ids
            },
            f,
            indent=2,
        )

    # ------------------------------------------------------------------ #
    # Model / optimizer                                                    #
    # ------------------------------------------------------------------ #
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"FEL {cfg.ARCHITECTURE} parameters: {n_params:,}")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.BASE_LR, weight_decay=cfg.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=cfg.PLATEAU_FACTOR, patience=cfg.PLATEAU_PATIENCE
    )

    # ------------------------------------------------------------------ #
    # Training                                                             #
    # ------------------------------------------------------------------ #
    history: list[dict] = []
    delta_norm_history: list[float] = []
    epoch_times: list[float] = []
    best_val_mrad = float("inf")
    t0 = time.time()
    query_mode = getattr(cfg, "QUERY_DECODER", False)
    pixel_ratio = getattr(cfg, "PIXEL_LOSS_RATIO", 0.0)
    pixel_lambda: float | None = None  # auto-calibrated on the first mini-batch
    image_loss_mode = getattr(cfg, "IMAGE_LOSS", "pointing")
    image_lambda: float | None = None
    projection_loss = None
    contour_loss = None
    contour_cache = None
    if image_loss_mode == "projection":
        projection_loss = MultiScaleProjectionLoss(
            scales=cfg.PROJECTION_SCALES,
            scale_weights=cfg.PROJECTION_SCALE_WEIGHTS,
            projection_weight=cfg.PROJECTION_CDF_WEIGHT,
            projection_delta=cfg.PROJECTION_CDF_DELTA,
            pixel_delta=cfg.PROJECTION_PIXEL_DELTA,
        ).to(device)
    elif image_loss_mode == "contour":
        contour_extractor = ContourExtractor(
            tau=cfg.CONTOUR_TAU,
            eta=cfg.CONTOUR_ETA,
            smoothing_rounds=cfg.CONTOUR_SMOOTHING_ROUNDS,
            gaussian_sigma=cfg.CONTOUR_GAUSS_SIGMA,
            gaussian_kernel_size=cfg.CONTOUR_GAUSS_KSIZE,
            band_sigma=cfg.CONTOUR_BAND_SIGMA,
        ).to(device)
        contour_loss = WortbergContourLoss(
            contour_extractor,
            weight_coarse=cfg.CONTOUR_BETA,
            weight_gravity=cfg.CONTOUR_GAMMA,
            coarse_scale=cfg.CONTOUR_COARSE_SCALE,
            gravity_scale=cfg.CONTOUR_GRAVITY_SCALE,
            dice_mode=cfg.CONTOUR_DICE_MODE,
        )
        log.info(
            "Precomputing fixed training contours for %d heliostats", len(train_data)
        )
        contour_cache = _build_contour_cache(
            train_data, states, contour_extractor, device
        )
    elif image_loss_mode != "pointing":
        raise ValueError(f"Unknown IMAGE_LOSS={image_loss_mode!r}")
    log.info("Primary FEL data term: %s", image_loss_mode)

    def _replace_centroid_with_image(
        total: torch.Tensor,
        centroid: torch.Tensor,
        prediction: torch.Tensor,
        gt_flux: torch.Tensor,
        hid: str,
        measurement_indices: torch.Tensor,
        sampler_indices: torch.Tensor,
        target_indices: torch.Tensor,
        bitmap_resolution: torch.Tensor,
    ) -> torch.Tensor:
        """Replace centroid objective with a scale-matched image objective."""
        nonlocal image_lambda
        if image_loss_mode == "pointing":
            return total
        ordered_gt = gt_flux[sampler_indices]
        if image_loss_mode == "projection":
            per_sample = projection_loss(prediction, ordered_gt)
        else:
            target = contour_cache[hid]
            ordered_indices = measurement_indices[sampler_indices]
            per_sample, _ = contour_loss(
                prediction=prediction,
                gt_contours=target.contours[ordered_indices].to(prediction.dtype),
                gt_distance_maps=target.distance_maps[ordered_indices].to(
                    prediction.dtype
                ),
                gt_com_enu=target.com_enu[ordered_indices],
                target_area_indices=target_indices,
                bitmap_resolution=bitmap_resolution,
                solar_tower=states[hid].scenario.solar_tower,
                device=device,
            )
        image = per_sample.mean()
        if image_lambda is None:
            image_lambda = (centroid.detach() / image.detach().clamp(min=1e-12)).item()
            log.info(
                "%s-loss scale calibrated: lambda=%.6g (centroid=%.6g, image=%.6g)",
                image_loss_mode,
                image_lambda,
                centroid.item(),
                image.item(),
            )
        return total - centroid + image_lambda * image

    def _std_queries(measurements, indices: torch.Tensor) -> torch.Tensor:
        """Standardized sun, motors, and target centers → [1, Q, 8]."""
        raw = measurements.raw_scalars()[indices]
        queries = (raw - scaler[0].to(device)) / scaler[1].to(device)
        return queries.unsqueeze(0)

    for epoch in tqdm(range(1, cfg.EPOCHS + 1), desc="FEL training"):
        t_epoch = time.time()
        model.train()
        generator = torch.Generator(device=device)
        generator.manual_seed(cfg.RANDOM_SEED + epoch)
        order = torch.randperm(
            len(heliostat_ids),
            generator=torch.Generator().manual_seed(cfg.RANDOM_SEED + epoch),
        ).tolist()
        shuffled = [heliostat_ids[i] for i in order]

        epoch_loss = 0.0
        for batch in _heliostat_batches(shuffled, cfg.HELI_BATCH_SIZE):
            optimizer.zero_grad()
            for hid in batch:
                state = states[hid]
                measurements = train_data[hid]
                inputs = _model_inputs(
                    state, measurements, cfg, scaler, device, generator
                )
                theta_kr = state.theta_kr.to(device)

                if query_mode:
                    # Experiment B: per-query Δθ — each sampled measurement is
                    # ray-traced under its own sun-position-conditioned Δθ. Decode
                    # all queries together so the CNN + encoder run only once.
                    q_idx = torch.randperm(
                        measurements.n, generator=generator, device=device
                    )[: cfg.QUERIES_PER_STEP]
                    weight = 1.0 / (len(batch) * len(q_idx))
                    hel_loss = 0.0
                    query_deltas = model.forward_queries(
                        *inputs, _std_queries(measurements, q_idx)
                    ).squeeze(0)
                    query_indices = q_idx.tolist()
                    for query_number, qi in enumerate(query_indices):
                        delta = query_deltas[query_number]
                        flux, bitmap_resolution, sampler_indices = (
                            fel_pipeline.predict_flux(
                                state=state,
                                theta_final=theta_kr + delta,
                                incident_rays=measurements.incident_rays[qi : qi + 1],
                                motor_positions=measurements.motor_positions[
                                    qi : qi + 1
                                ],
                                target_indices=measurements.target_indices[qi : qi + 1],
                                device=device,
                                random_seed=cfg.RANDOM_SEED + 1000 * epoch + qi,
                            )
                        )
                        lps, _ = fel_pipeline.focal_spot_centroid_loss(
                            predicted_flux=flux,
                            focal_spots=measurements.focal_spots[qi : qi + 1][
                                sampler_indices
                            ],
                            target_indices=measurements.target_indices[qi : qi + 1][
                                sampler_indices
                            ],
                            bitmap_resolution=bitmap_resolution,
                            scenario=state.scenario,
                            device=device,
                        )
                        direction_squared = fel_pipeline.direction_error_mrad_squared(
                            state=state,
                            theta_final=theta_kr + delta,
                            incident_rays=measurements.incident_rays[qi : qi + 1],
                            motor_positions=measurements.motor_positions[qi : qi + 1],
                            focal_spots=measurements.focal_spots[qi : qi + 1],
                            device=device,
                        )
                        q_loss, centroid_loss, _ = _pointing_loss(
                            lps, direction_squared, delta, state, cfg
                        )
                        q_loss = _replace_centroid_with_image(
                            total=q_loss,
                            centroid=centroid_loss,
                            prediction=flux,
                            gt_flux=measurements.flux[qi : qi + 1],
                            hid=hid,
                            measurement_indices=torch.tensor([qi], device=device),
                            sampler_indices=sampler_indices,
                            target_indices=measurements.target_indices[qi : qi + 1][
                                sampler_indices
                            ],
                            bitmap_resolution=bitmap_resolution,
                        )
                        if pixel_ratio > 0:
                            lpx = fel_pipeline.pixelwise_flux_loss(
                                predicted_flux=flux,
                                gt_flux=measurements.flux[qi : qi + 1][sampler_indices],
                                out_size=cfg.PIXEL_LOSS_DOWNSIZE,
                            ).mean()
                            if pixel_lambda is None:
                                pixel_lambda = (
                                    pixel_ratio
                                    * centroid_loss.detach()
                                    / lpx.detach().clamp(min=1e-12)
                                ).item()
                            q_loss = q_loss + pixel_lambda * lpx
                        (q_loss * weight).backward(
                            retain_graph=query_number < len(query_indices) - 1
                        )
                        hel_loss += q_loss.detach().item() / len(q_idx)
                    epoch_loss += hel_loss / len(batch)
                    continue

                n_mb = (measurements.n + cfg.MINI_BATCH_SIZE - 1) // cfg.MINI_BATCH_SIZE
                weight = 1.0 / (len(batch) * n_mb)
                hel_loss = 0.0
                for mb in range(n_mb):
                    s = mb * cfg.MINI_BATCH_SIZE
                    e = min(s + cfg.MINI_BATCH_SIZE, measurements.n)
                    # Recompute Δθ per mini-batch: each backward() frees the
                    # graph, and the model forward is cheap vs. ray tracing.
                    delta = model(*inputs).squeeze(0)
                    flux, bitmap_resolution, sampler_indices = (
                        fel_pipeline.predict_flux(
                            state=state,
                            theta_final=theta_kr + delta,
                            incident_rays=measurements.incident_rays[s:e],
                            motor_positions=measurements.motor_positions[s:e],
                            target_indices=measurements.target_indices[s:e],
                            device=device,
                            random_seed=cfg.RANDOM_SEED + 1000 * epoch + mb,
                        )
                    )
                    lps, _ = fel_pipeline.focal_spot_centroid_loss(
                        predicted_flux=flux,
                        focal_spots=measurements.focal_spots[s:e][sampler_indices],
                        target_indices=measurements.target_indices[s:e][
                            sampler_indices
                        ],
                        bitmap_resolution=bitmap_resolution,
                        scenario=state.scenario,
                        device=device,
                    )
                    direction_squared = fel_pipeline.direction_error_mrad_squared(
                        state=state,
                        theta_final=theta_kr + delta,
                        incident_rays=measurements.incident_rays[s:e],
                        motor_positions=measurements.motor_positions[s:e],
                        focal_spots=measurements.focal_spots[s:e],
                        device=device,
                    )
                    mb_loss, centroid_loss, _ = _pointing_loss(
                        lps, direction_squared, delta, state, cfg
                    )
                    mb_loss = _replace_centroid_with_image(
                        total=mb_loss,
                        centroid=centroid_loss,
                        prediction=flux,
                        gt_flux=measurements.flux[s:e],
                        hid=hid,
                        measurement_indices=torch.arange(s, e, device=device),
                        sampler_indices=sampler_indices,
                        target_indices=measurements.target_indices[s:e][
                            sampler_indices
                        ],
                        bitmap_resolution=bitmap_resolution,
                    )
                    if pixel_ratio > 0:
                        # Experiment A: auxiliary flux-distribution loss, weight
                        # auto-calibrated once so λ·L_pixel ≈ ratio·L_centroid.
                        lpx = fel_pipeline.pixelwise_flux_loss(
                            predicted_flux=flux,
                            gt_flux=measurements.flux[s:e][sampler_indices],
                            out_size=cfg.PIXEL_LOSS_DOWNSIZE,
                        ).mean()
                        if pixel_lambda is None:
                            pixel_lambda = (
                                pixel_ratio
                                * centroid_loss.detach()
                                / lpx.detach().clamp(min=1e-12)
                            ).item()
                            log.info(
                                f"Pixel-loss weight auto-calibrated: λ = {pixel_lambda:.4g} "
                                f"(L_centroid {centroid_loss.item():.4g} mrad², "
                                f"L_pixel {lpx.item():.4g})"
                            )
                        mb_loss = mb_loss + pixel_lambda * lpx
                    (mb_loss * weight).backward()
                    hel_loss += mb_loss.detach().item() / n_mb
                epoch_loss += hel_loss / len(batch)

            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            optimizer.step()

        # -------------------------------------------------------------- #
        # Validation (no grad, eval mode → deterministic Δθ)               #
        # -------------------------------------------------------------- #
        model.eval()
        val_loss = 0.0
        val_mrad = 0.0
        val_direction_mrad = 0.0
        val_delta_norm = 0.0
        n_val = 0
        with torch.no_grad():
            for hid, measurements in val_data.items():
                state = states[hid]
                inputs = _model_inputs(state, measurements, cfg, scaler, device, None)
                state.scenario.set_number_of_rays(cfg.VAL_RAYS)
                if query_mode:
                    # Fixed val subset, one Δθ(query) + one trace per measurement.
                    n_qv = min(cfg.VAL_QUERY_MEASUREMENTS, measurements.n)
                    val_indices = torch.arange(n_qv, device=device)
                    query_deltas = model.forward_queries(
                        *inputs, _std_queries(measurements, val_indices)
                    ).squeeze(0)
                    for qi in range(n_qv):
                        delta = query_deltas[qi]
                        flux, bitmap_resolution, sampler_indices = (
                            fel_pipeline.predict_flux(
                                state=state,
                                theta_final=state.theta_kr.to(device) + delta,
                                incident_rays=measurements.incident_rays[qi : qi + 1],
                                motor_positions=measurements.motor_positions[
                                    qi : qi + 1
                                ],
                                target_indices=measurements.target_indices[qi : qi + 1],
                                device=device,
                                random_seed=42,
                            )
                        )
                        lps, _ = fel_pipeline.focal_spot_centroid_loss(
                            predicted_flux=flux,
                            focal_spots=measurements.focal_spots[qi : qi + 1][
                                sampler_indices
                            ],
                            target_indices=measurements.target_indices[qi : qi + 1][
                                sampler_indices
                            ],
                            bitmap_resolution=bitmap_resolution,
                            scenario=state.scenario,
                            device=device,
                        )
                        direction_squared = fel_pipeline.direction_error_mrad_squared(
                            state=state,
                            theta_final=state.theta_kr.to(device) + delta,
                            incident_rays=measurements.incident_rays[qi : qi + 1],
                            motor_positions=measurements.motor_positions[qi : qi + 1],
                            focal_spots=measurements.focal_spots[qi : qi + 1],
                            device=device,
                        )
                        q_loss, _, _ = _pointing_loss(
                            lps, direction_squared, delta, state, cfg
                        )
                        val_loss += q_loss.item() / n_qv
                        val_mrad += (
                            torch.sqrt(lps).mean().item()
                            / state.hel_dist_m
                            * 1000.0
                            / n_qv
                        )
                        val_direction_mrad += (
                            torch.sqrt(direction_squared).mean().item() / n_qv
                        )
                        val_delta_norm += delta.norm().item() / n_qv
                    n_val += 1
                    state.scenario.set_number_of_rays(cfg.TRAIN_RAYS)
                    continue
                delta = model(*inputs).squeeze(0)
                n_mb = (measurements.n + cfg.MINI_BATCH_SIZE - 1) // cfg.MINI_BATCH_SIZE
                for mb in range(n_mb):
                    s = mb * cfg.MINI_BATCH_SIZE
                    e = min(s + cfg.MINI_BATCH_SIZE, measurements.n)
                    flux, bitmap_resolution, sampler_indices = (
                        fel_pipeline.predict_flux(
                            state=state,
                            theta_final=state.theta_kr.to(device) + delta,
                            incident_rays=measurements.incident_rays[s:e],
                            motor_positions=measurements.motor_positions[s:e],
                            target_indices=measurements.target_indices[s:e],
                            device=device,
                            random_seed=42,
                        )
                    )
                    lps, pred_coords = fel_pipeline.focal_spot_centroid_loss(
                        predicted_flux=flux,
                        focal_spots=measurements.focal_spots[s:e][sampler_indices],
                        target_indices=measurements.target_indices[s:e][
                            sampler_indices
                        ],
                        bitmap_resolution=bitmap_resolution,
                        scenario=state.scenario,
                        device=device,
                    )
                    direction_squared = fel_pipeline.direction_error_mrad_squared(
                        state=state,
                        theta_final=state.theta_kr.to(device) + delta,
                        incident_rays=measurements.incident_rays[s:e],
                        motor_positions=measurements.motor_positions[s:e],
                        focal_spots=measurements.focal_spots[s:e],
                        device=device,
                    )
                    combined_loss, _, _ = _pointing_loss(
                        lps, direction_squared, delta, state, cfg
                    )
                    val_loss += combined_loss.item() / n_mb
                    val_mrad += (
                        torch.sqrt(lps).mean().item() / state.hel_dist_m * 1000.0 / n_mb
                    )
                    val_direction_mrad += (
                        torch.sqrt(direction_squared).mean().item() / n_mb
                    )
                val_delta_norm += delta.norm().item()
                n_val += 1
                state.scenario.set_number_of_rays(cfg.TRAIN_RAYS)
        if n_val:
            val_loss /= n_val
            val_mrad /= n_val
            val_direction_mrad /= n_val
            val_delta_norm /= n_val
        delta_norm_history.append(val_delta_norm)

        scheduler.step(val_mrad)
        current_lr = optimizer.param_groups[0]["lr"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss,
                "val_loss": val_loss,
                "val_mrad": val_mrad,
                "val_direction_mrad": val_direction_mrad,
                "lr": current_lr,
            }
        )
        log.info(
            f"Epoch {epoch:>4}: train {epoch_loss:.4f} angular  |  val {val_loss:.4f} angular  |  "
            f"val centroid/direction {val_mrad:.3f}/{val_direction_mrad:.3f} mrad  |  "
            f"|Δθ| {val_delta_norm:.4f}  |  lr {current_lr:.2e}"
        )

        if val_mrad < best_val_mrad:
            best_val_mrad = val_mrad
            torch.save(model.state_dict(), output_dir / "fel_model_best.pt")
        epoch_times.append(time.time() - t_epoch)

    # ------------------------------------------------------------------ #
    # Outputs                                                              #
    # ------------------------------------------------------------------ #
    with open(output_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "val_mrad",
                "val_direction_mrad",
                "lr",
            ],
        )
        writer.writeheader()
        writer.writerows(history)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [h["epoch"] for h in history]
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    if n_val:
        axes[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("combined angular loss")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[1].plot(epochs, [h["val_mrad"] for h in history], color="tab:green")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("val centroid error [mrad]")
    fig.tight_layout()
    fig.savefig(output_dir / "loss_curves.png", dpi=150)
    plt.close(fig)

    results = {
        "heliostat_ids": heliostat_ids,
        "n_heliostats": len(heliostat_ids),
        "best_val_mrad": best_val_mrad,
        "initial_train_loss": history[0]["train_loss"],
        "final_train_loss": history[-1]["train_loss"],
        "initial_val_mrad": history[0]["val_mrad"],
        "final_val_mrad": history[-1]["val_mrad"],
        "delta_norm_history": delta_norm_history,
        "total_time_min": (time.time() - t0) / 60.0,
        # Runtime/environment record — used to size future sbatch jobs.
        "timing": {
            "epochs": len(epoch_times),
            "epoch_mean_s": sum(epoch_times) / max(1, len(epoch_times)),
            "epoch_min_s": min(epoch_times) if epoch_times else None,
            "epoch_max_s": max(epoch_times) if epoch_times else None,
            "total_train_min": sum(epoch_times) / 60.0,
        },
        "environment": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None,
            "peak_gpu_mem_gb": (
                round(torch.cuda.max_memory_allocated() / 1e9, 2)
                if torch.cuda.is_available()
                else None
            ),
            "torch_version": torch.__version__,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_node": os.environ.get("SLURM_NODELIST"),
            "hostname": socket.gethostname(),
        },
        "on_target": {hid: states[hid].on_target_fraction for hid in heliostat_ids},
    }
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# Fine Error Learning — run summary",
        "",
        f"- Heliostats: {len(heliostat_ids)} ({', '.join(heliostat_ids)})",
        f"- Warm start: `{cfg.WARM_START}` from `{cfg.STAGE1_CHECKPOINT_DIR}`",
        f"- Data: `{cfg.SYNTHETIC_DATA_DIR}`",
        f"- Model: d_model={cfg.D_MODEL}, layers={cfg.N_LAYERS}, K={cfg.K_TOKENS}, "
        f"use_flux={cfg.USE_FLUX}, bounded_head={cfg.BOUNDED_HEAD}",
        f"- Epochs: {cfg.EPOCHS}  |  train rays: {cfg.TRAIN_RAYS}  |  "
        f"total time: {results['total_time_min']:.1f} min",
        f"- Surface points/facet: {cfg.SURFACE_POINTS_PER_FACET}×"
        f"{cfg.SURFACE_POINTS_PER_FACET}  |  predicted-flux blur: "
        f"σ={cfg.PREDICTED_FLUX_BLUR_SIGMA} px",
        "",
        "## On-target fraction under θ_KR",
        "",
        "| heliostat | on-target | mean error [m] |",
        "|---|---|---|",
    ]
    for hid in heliostat_ids:
        lines.append(
            f"| {hid} | {states[hid].on_target_fraction:.0%} | "
            f"{states[hid].on_target_mean_error_m:.3f} |"
        )
    lines += [
        "",
        "## Training",
        "",
        f"- Initial combined angular train loss: "
        f"{results['initial_train_loss']:.4f}  →  "
        f"final: {results['final_train_loss']:.4f}",
        f"- Initial val error: {results['initial_val_mrad']:.3f} mrad  →  "
        f"best: {best_val_mrad:.3f} mrad",
        "- |Δθ| (val, eval mode) per epoch: "
        + ", ".join(f"{d:.4f}" for d in delta_norm_history),
        "",
        "## Runtime / environment",
        "",
        f"- Total wall time: {results['total_time_min']:.1f} min  |  "
        f"train loop: {results['timing']['total_train_min']:.1f} min  |  "
        f"epoch mean/min/max: {results['timing']['epoch_mean_s']:.1f} / "
        f"{results['timing']['epoch_min_s']:.1f} / "
        f"{results['timing']['epoch_max_s']:.1f} s",
        f"- Device: {results['environment']['device']}"
        + (
            f" ({results['environment']['gpu_name']}, peak GPU mem "
            f"{results['environment']['peak_gpu_mem_gb']} GB)"
            if results["environment"]["gpu_name"]
            else ""
        ),
        f"- Node: {results['environment']['hostname']}  |  "
        f"SLURM job: {results['environment']['slurm_job_id']}  |  "
        f"torch {results['environment']['torch_version']}",
        "",
        "See `loss_curves.png`, `history.csv`, `on_target.json`, `fel_model_best.pt`.",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")

    log.info(f"Best val centroid error: {best_val_mrad:.3f} mrad")
    return results
