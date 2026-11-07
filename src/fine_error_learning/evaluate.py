"""
Evaluation for fine_error_learning runs.

Reports both per-heliostat centroid and direction-only pointing error [mrad] on
a held-out split, BEFORE (θ_KR warm start, Δθ = 0) vs AFTER (θ_KR + Δθ from
the best model).

Synthetic-only extra: parameter recovery against the ground-truth
perturbations.json of the dataset. The remaining error after the warm start is
(θ_GT − θ_KR); the model's Δθ should move θ toward θ_GT. Reported per
parameter group as MAE. Pivot radii have no ground truth and are skipped.
(Same direct comparison convention as the recovery_*.png plots of the live
pipeline — perturbations are the deviation-parameter values applied at dataset
generation time.)

Writes to <run_dir>/:
    evaluation_<split>.json   — per-heliostat + aggregate metrics
    mrad_before_after_<split>.png — scatter + histogram, before vs after
    evaluation_<split>.md     — per-heliostat table (markdown deliverable)
"""

from __future__ import annotations

import json
import logging
import pathlib
import statistics
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from fine_error_learning import data as fel_data
from fine_error_learning import pipeline as fel_pipeline
from fine_error_learning import warm_start as fel_warm_start
from fine_error_learning.model import build_model

log = logging.getLogger(__name__)

EVAL_SEED = 123  # fixed seed → deterministic before/after comparison

# Parameter groups of the 24-D vector for recovery reporting:
# (name, slice, unit scale for the report)
_PARAM_GROUPS = (
    ("rotation [mrad]", slice(0, 4), 1e3),
    ("translation [mm]", slice(4, 13), 1e3),
    ("actuator_angle [mrad]", slice(13, 15), 1e3),
    ("actuator_stroke [mm]", slice(15, 17), 1e3),
    ("actuator_offset [mm]", slice(17, 19), 1e3),
    # pivot_radius [19:21] — no ground truth, skipped
    ("base_position [mm]", slice(21, 24), 1e3),
)


def _load_model(run_dir: pathlib.Path, device: torch.device) -> torch.nn.Module:
    """Rebuild the model from the run's config snapshot and best checkpoint."""
    with open(run_dir / "config.json") as f:
        snap = json.load(f)
    model_cfg = SimpleNamespace(
        ARCHITECTURE=snap.get("ARCHITECTURE", "transformer"),
        ACTIVE_OUTPUT_INDICES=tuple(
            snap.get("ACTIVE_OUTPUT_INDICES", (0, 1, 3, 13, 14))
        ),
        D_MODEL=int(snap["D_MODEL"]),
        N_HEADS=int(snap.get("N_HEADS", 4)),
        N_LAYERS=int(snap.get("N_LAYERS", 2)),
        D_FF=int(snap["D_FF"]),
        DROPOUT=float(snap["DROPOUT"]),
        D_IMG=int(snap.get("D_IMG", 64)),
        USE_FLUX=bool(snap.get("USE_FLUX", True)),
        BOUNDED_HEAD=bool(snap.get("BOUNDED_HEAD", False)),
        OUTPUT_GAIN=float(snap.get("OUTPUT_GAIN", 0.01)),
        QUERY_DECODER=bool(snap.get("QUERY_DECODER", False)),
        PAIRED_IMAGES=bool(snap.get("PAIRED_IMAGES", False)),
        USE_FLUX_SUMMARIES=bool(snap.get("USE_FLUX_SUMMARIES", False)),
        QUERY_RESIDUAL_BOUND_MRAD=float(snap.get("QUERY_RESIDUAL_BOUND_MRAD", 3.0)),
    )
    model = build_model(model_cfg).to(device)
    state_dict = torch.load(
        run_dir / "fel_model_best.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def _direction_mrad_under_theta(
    state: fel_warm_start.WarmStartState,
    theta: torch.Tensor,
    measurements: fel_data.HeliostatMeasurements,
    mini_batch_size: int,
    device: torch.device,
) -> tuple[float, float]:
    """Return direction-only pointing error [mrad], without ray tracing.

    This matches the live one-heliostat evaluation: reflect each incident ray
    about the rigid-body concentrator normal produced by the current
    kinematics, then compare it with the line from the shifted heliostat
    origin to the measured focal-spot centroid.  Mirror-surface effects are
    deliberately excluded.
    """
    errors: list[torch.Tensor] = []
    group = state.heliostat_group
    kinematic = group.kinematics
    for s in range(0, measurements.n, mini_batch_size):
        e = min(s + mini_batch_size, measurements.n)
        n = e - s
        fel_pipeline.apply_parameter_vector(state, theta)
        active_mask = torch.zeros(
            group.number_of_heliostats, dtype=torch.long, device=device
        )
        active_mask[state.hel_idx] = n
        group.activate_heliostats(active_heliostats_mask=active_mask, device=device)
        base_deviation = kinematic._base_position_deviation.repeat_interleave(
            active_mask, dim=0
        )
        kinematic.active_heliostat_positions = (
            kinematic.active_heliostat_positions
            + torch.cat([base_deviation, torch.zeros(n, 1, device=device)], dim=1)
        )
        normal_local = torch.tensor([0.0, -1.0, 0.0, 0.0], device=device)
        orientations = kinematic._compute_orientations_from_motor_positions(
            measurements.motor_positions[s:e].to(device), device
        )
        normals = torch.nn.functional.normalize(
            (orientations @ normal_local)[:, :3], dim=-1
        )
        incident = torch.nn.functional.normalize(
            measurements.incident_rays[s:e, :3].to(device), dim=-1
        )
        reflected = torch.nn.functional.normalize(
            incident - 2 * (incident * normals).sum(-1, keepdim=True) * normals,
            dim=-1,
        )
        measured = torch.nn.functional.normalize(
            measurements.focal_spots[s:e, :3].to(device)
            - kinematic.active_heliostat_positions[:, :3],
            dim=-1,
        )
        reflected64, measured64 = reflected.double(), measured.double()
        errors.append(
            torch.atan2(
                torch.linalg.cross(reflected64, measured64, dim=-1).norm(dim=-1),
                (reflected64 * measured64).sum(dim=-1),
            )
            .mul(1000.0)
            .cpu()
        )
    all_errors = torch.cat(errors)
    return all_errors.nanmean().item(), all_errors.nanmedian().item()


@torch.no_grad()
def _mrad_under_theta(
    state: fel_warm_start.WarmStartState,
    theta: torch.Tensor,
    measurements: fel_data.HeliostatMeasurements,
    mini_batch_size: int,
    device: torch.device,
) -> tuple[float, float, float, float]:
    """Return centroid and direction mean/median errors [mrad] under ``theta``."""
    state.scenario.set_number_of_rays(getattr(state, "eval_rays", 10))
    errors: list[torch.Tensor] = []
    n = measurements.n
    for s in range(0, n, mini_batch_size):
        e = min(s + mini_batch_size, n)
        flux, bitmap_resolution, sampler_indices = fel_pipeline.predict_flux(
            state=state,
            theta_final=theta,
            incident_rays=measurements.incident_rays[s:e],
            motor_positions=measurements.motor_positions[s:e],
            target_indices=measurements.target_indices[s:e],
            device=device,
            random_seed=EVAL_SEED,
        )
        lps, _ = fel_pipeline.focal_spot_centroid_loss(
            predicted_flux=flux,
            focal_spots=measurements.focal_spots[s:e][sampler_indices],
            target_indices=measurements.target_indices[s:e][sampler_indices],
            bitmap_resolution=bitmap_resolution,
            scenario=state.scenario,
            device=device,
        )
        errors.append(torch.sqrt(lps).detach().cpu())
    err_m = torch.cat(errors)
    err_mrad = err_m / state.hel_dist_m * 1000.0
    direction_mean, direction_median = _direction_mrad_under_theta(
        state, theta, measurements, mini_batch_size, device
    )
    return (
        err_mrad.nanmean().item(),
        err_mrad.nanmedian().item(),
        direction_mean,
        direction_median,
    )


@torch.no_grad()
def _mrad_query_mode(
    model: torch.nn.Module,
    model_inputs: tuple,
    state: fel_warm_start.WarmStartState,
    measurements: fel_data.HeliostatMeasurements,
    scaler_mean: torch.Tensor,
    scaler_std: torch.Tensor,
    device: torch.device,
) -> tuple[float, float, float, float, torch.Tensor]:
    """Per-measurement centroid error under Δθ(sun position) — Experiment B.

    Each measurement is queried with all eight standardized measurement
    scalars and ray-traced under its own θ_KR + Δθ_i. Returns centroid and
    direction mean/median [mrad], plus mean Δθ for recovery reporting.
    """
    state.scenario.set_number_of_rays(getattr(state, "eval_rays", 10))
    errors: list[torch.Tensor] = []
    direction_errors: list[torch.Tensor] = []
    deltas: list[torch.Tensor] = []
    raw_queries = measurements.raw_scalars()
    queries = (
        (raw_queries - scaler_mean.to(device)) / scaler_std.to(device)
    ).unsqueeze(0)
    query_deltas = model.forward_queries(*model_inputs, queries).squeeze(0)
    for qi in range(measurements.n):
        delta = query_deltas[qi]
        deltas.append(delta)
        flux, bitmap_resolution, sampler_indices = fel_pipeline.predict_flux(
            state=state,
            theta_final=state.theta_kr.to(device) + delta,
            incident_rays=measurements.incident_rays[qi : qi + 1],
            motor_positions=measurements.motor_positions[qi : qi + 1],
            target_indices=measurements.target_indices[qi : qi + 1],
            device=device,
            random_seed=EVAL_SEED,
        )
        lps, _ = fel_pipeline.focal_spot_centroid_loss(
            predicted_flux=flux,
            focal_spots=measurements.focal_spots[qi : qi + 1][sampler_indices],
            target_indices=measurements.target_indices[qi : qi + 1][sampler_indices],
            bitmap_resolution=bitmap_resolution,
            scenario=state.scenario,
            device=device,
        )
        errors.append(torch.sqrt(lps).detach().cpu())
        direction_squared = fel_pipeline.direction_error_mrad_squared(
            state=state,
            theta_final=state.theta_kr.to(device) + delta,
            incident_rays=measurements.incident_rays[qi : qi + 1],
            motor_positions=measurements.motor_positions[qi : qi + 1],
            focal_spots=measurements.focal_spots[qi : qi + 1],
            device=device,
        )
        direction_errors.append(torch.sqrt(direction_squared).detach().cpu())
    err_m = torch.cat(errors)
    err_mrad = err_m / state.hel_dist_m * 1000.0
    direction_mrad = torch.cat(direction_errors)
    mean_delta = torch.stack(deltas).mean(dim=0)
    return (
        err_mrad.nanmean().item(),
        err_mrad.nanmedian().item(),
        direction_mrad.nanmean().item(),
        direction_mrad.nanmedian().item(),
        mean_delta,
    )


def _theta_gt_24(perturbations: dict, heliostat_id: str) -> torch.Tensor | None:
    """Ground-truth perturbation of one heliostat in the 24-D ordering.

    pivot_radius [19:21] has no ground truth — filled with NaN and masked out
    by the caller. Returns None if the heliostat is absent.
    """
    gt = perturbations.get(heliostat_id)
    if gt is None:
        return None
    return torch.tensor(
        gt["rotation_rad"]  # 4
        + gt["translation_m"]  # 9
        + gt["actuator_angle_rad"]  # 2
        + gt["actuator_stroke_m"]  # 2
        + gt["actuator_offset_m"]  # 2
        + [float("nan")] * 2  # pivot_radius — no GT
        + gt["base_position_m"],  # 3
        dtype=torch.float32,
    )


def evaluate_run(
    cfg,
    device: torch.device,
    run_dir: pathlib.Path,
    split: str = "test",
    heliostat_ids: list[str] | None = None,
    output_label: str | None = None,
    context_split: str | None = None,
) -> dict:
    """Evaluate a saved model with independently selected context and score splits.

    When ``context_split`` is provided, only measurements from that split are
    encoded. Measurements from ``split`` supply decoder queries and evaluation
    targets. This prevents test flux images from entering the encoder during a
    strict train-context/test-query evaluation.
    """
    run_dir = pathlib.Path(run_dir)
    model = _load_model(run_dir, device)
    scaler_mean, scaler_std = fel_data.load_scaler(run_dir / "scaler_stats.json")

    with open(run_dir / "config.json") as f:
        snap = json.load(f)
    # Reproduce the rendering/preprocessing settings of this specific run.
    # Older runs predate predicted-flux blurring and therefore default to zero.
    cfg.SURFACE_POINTS_PER_FACET = int(
        snap.get("SURFACE_POINTS_PER_FACET", cfg.SURFACE_POINTS_PER_FACET)
    )
    cfg.PREDICTED_FLUX_BLUR_SIGMA = float(snap.get("PREDICTED_FLUX_BLUR_SIGMA", 0.0))
    cfg.EVAL_RAYS = int(snap.get("EVAL_RAYS", getattr(cfg, "EVAL_RAYS", 10)))
    if heliostat_ids is None:
        heliostat_ids = snap.get("HELIOSTAT_IDS") or fel_data.discover_heliostat_ids(
            cfg.STAGE1_CHECKPOINT_DIR
        )
    # Token/batch sizes come from the run snapshot (may differ from the current
    # config, e.g. smoke runs use K=8).
    k_tokens = int(snap.get("K_TOKENS", cfg.K_TOKENS))
    mini_batch_size = int(snap.get("MINI_BATCH_SIZE", cfg.MINI_BATCH_SIZE))

    perturbations_path = pathlib.Path(cfg.SYNTHETIC_DATA_DIR) / "perturbations.json"
    perturbations = (
        json.load(open(perturbations_path)) if perturbations_path.exists() else {}
    )

    rows: list[dict] = []
    for hid in heliostat_ids:
        state = fel_warm_start.load_warm_start_state(hid, cfg, device)
        state.eval_rays = int(getattr(cfg, "EVAL_RAYS", 10))
        evaluation_measurements = fel_data.load_measurements_for_cfg(
            cfg, split, hid, state.heliostat_group, state.scenario, device
        )
        if evaluation_measurements is None:
            log.warning(f"  {hid}: no {split} data — skipped")
            continue

        effective_context_split = context_split or split
        if effective_context_split == split:
            context_measurements = evaluation_measurements
        else:
            context_measurements = fel_data.load_measurements_for_cfg(
                cfg,
                effective_context_split,
                hid,
                state.heliostat_group,
                state.scenario,
                device,
            )
        if context_measurements is None:
            log.warning(
                "  %s: no %s context data — skipped", hid, effective_context_split
            )
            continue

        flux_t, scalars_t, mask_t = fel_data.build_model_tokens(
            context_measurements,
            k_tokens,
            scaler_mean,
            scaler_std,
            generator=None,
        )
        model_inputs = (
            flux_t.unsqueeze(0),
            scalars_t.unsqueeze(0),
            mask_t.unsqueeze(0),
            state.theta_kr.to(device).unsqueeze(0),
            state.heliostat_position.to(device).unsqueeze(0),
        )

        before_mean, before_median, before_direction_mean, before_direction_median = (
            _mrad_under_theta(
                state,
                state.theta_kr.to(device),
                evaluation_measurements,
                mini_batch_size,
                device,
            )
        )

        if bool(snap.get("QUERY_DECODER", False)):
            # Experiment B: per-measurement Δθ conditioned on its sun position.
            (
                after_mean,
                after_median,
                after_direction_mean,
                after_direction_median,
                delta,
            ) = _mrad_query_mode(
                model,
                model_inputs,
                state,
                evaluation_measurements,
                scaler_mean,
                scaler_std,
                device,
            )
        else:
            delta = model(*model_inputs).squeeze(0)
            after_mean, after_median, after_direction_mean, after_direction_median = (
                _mrad_under_theta(
                    state,
                    state.theta_kr.to(device) + delta,
                    evaluation_measurements,
                    mini_batch_size,
                    device,
                )
            )

        row = {
            "heliostat_id": hid,
            "mrad_before_mean": before_mean,
            "mrad_before_median": before_median,
            "mrad_after_mean": after_mean,
            "mrad_after_median": after_median,
            "direction_mrad_before_mean": before_direction_mean,
            "direction_mrad_before_median": before_direction_median,
            "direction_mrad_after_mean": after_direction_mean,
            "direction_mrad_after_median": after_direction_median,
            "delta_norm": delta.norm().item(),
            "n_context_measurements": context_measurements.n,
            "n_evaluation_measurements": evaluation_measurements.n,
        }

        # Parameter recovery vs ground truth (synthetic only).
        theta_gt = _theta_gt_24(perturbations, hid)
        if theta_gt is not None:
            theta_gt = theta_gt.to(device)
            err_before = state.theta_kr.to(device) - theta_gt
            err_after = err_before + delta
            valid = torch.isfinite(theta_gt)
            row["recovery"] = {
                name: {
                    "mae_before": err_before[sl][valid[sl]].abs().mean().item() * scale,
                    "mae_after": err_after[sl][valid[sl]].abs().mean().item() * scale,
                }
                for name, sl, scale in _PARAM_GROUPS
            }
        rows.append(row)
        log.info(f"  {hid}: {before_mean:.3f} → {after_mean:.3f} mrad (mean, {split})")

    if not rows:
        raise RuntimeError(f"No heliostats evaluated for split {split!r}.")

    aggregate = {
        "mrad_before_mean": sum(r["mrad_before_mean"] for r in rows) / len(rows),
        "mrad_after_mean": sum(r["mrad_after_mean"] for r in rows) / len(rows),
        "mrad_before_median": statistics.median(r["mrad_before_median"] for r in rows),
        "mrad_after_median": statistics.median(r["mrad_after_median"] for r in rows),
        "direction_mrad_before_mean": sum(r["direction_mrad_before_mean"] for r in rows)
        / len(rows),
        "direction_mrad_after_mean": sum(r["direction_mrad_after_mean"] for r in rows)
        / len(rows),
        "direction_mrad_before_median": statistics.median(
            r["direction_mrad_before_median"] for r in rows
        ),
        "direction_mrad_after_median": statistics.median(
            r["direction_mrad_after_median"] for r in rows
        ),
        "centroid_heliostats_improved": sum(
            r["mrad_after_mean"] < r["mrad_before_mean"] for r in rows
        ),
        "direction_heliostats_improved": sum(
            r["direction_mrad_after_mean"] < r["direction_mrad_before_mean"]
            for r in rows
        ),
        "n_heliostats": len(rows),
        "split": split,
        "context_split": context_split or split,
    }
    results = {"aggregate": aggregate, "per_heliostat": rows}

    suffix = f"_{output_label}" if output_label else ""
    json_path = run_dir / f"evaluation_{split}{suffix}.json"
    plot_path = run_dir / f"mrad_before_after_{split}{suffix}.png"
    markdown_path = run_dir / f"evaluation_{split}{suffix}.md"
    existing = [path for path in (json_path, plot_path, markdown_path) if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite evaluation artifacts: "
            + ", ".join(str(path) for path in existing)
        )
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    _plot_before_after(rows, aggregate, plot_path, split)
    _write_markdown(rows, aggregate, markdown_path, split, bool(perturbations))
    log.info(
        f"Eval ({split}): {aggregate['mrad_before_mean']:.3f} → "
        f"{aggregate['mrad_after_mean']:.3f} mrad (mean over {len(rows)} heliostats)"
    )
    return results


def _plot_before_after(
    rows: list[dict], aggregate: dict, path: pathlib.Path, split: str
) -> None:
    """Plot per-heliostat error, distributions, and changes for both metrics."""
    metric_rows = (
        (
            "Centroid",
            "mrad_before_mean",
            "mrad_after_mean",
            "mrad_before_mean",
            "mrad_after_mean",
            "mrad_before_median",
            "mrad_after_median",
        ),
        (
            "Direction",
            "direction_mrad_before_mean",
            "direction_mrad_after_mean",
            "direction_mrad_before_mean",
            "direction_mrad_after_mean",
            "direction_mrad_before_median",
            "direction_mrad_after_median",
        ),
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for row_index, (
        title,
        before_key,
        after_key,
        aggregate_before_mean,
        aggregate_after_mean,
        aggregate_before_median,
        aggregate_after_median,
    ) in enumerate(metric_rows):
        before = [row[before_key] for row in rows]
        after = [row[after_key] for row in rows]
        changes = [
            after_value - before_value
            for before_value, after_value in zip(before, after)
        ]
        limit = max(before + after) * 1.05

        axes[row_index, 0].scatter(before, after, s=22, alpha=0.75)
        axes[row_index, 0].plot([0, limit], [0, limit], "k--", lw=1)
        axes[row_index, 0].set_xlim(0, limit)
        axes[row_index, 0].set_ylim(0, limit)
        axes[row_index, 0].set_xlabel("Stage 1 [mrad]")
        axes[row_index, 0].set_ylabel("Stage 1 + FEL [mrad]")
        axes[row_index, 0].set_title(f"{title}: per-heliostat mean")

        axes[row_index, 1].hist(before, bins=15, alpha=0.55, label="Stage 1")
        axes[row_index, 1].hist(after, bins=15, alpha=0.55, label="Stage 1 + FEL")
        axes[row_index, 1].axvline(
            aggregate[aggregate_before_mean],
            color="C0",
            lw=2,
            label=f"Stage 1 mean {aggregate[aggregate_before_mean]:.2f}",
        )
        axes[row_index, 1].axvline(
            aggregate[aggregate_after_mean],
            color="C1",
            lw=2,
            label=f"FEL mean {aggregate[aggregate_after_mean]:.2f}",
        )
        axes[row_index, 1].axvline(
            aggregate[aggregate_before_median],
            color="C0",
            lw=1.5,
            ls=":",
            label=f"Stage 1 median {aggregate[aggregate_before_median]:.2f}",
        )
        axes[row_index, 1].axvline(
            aggregate[aggregate_after_median],
            color="C1",
            lw=1.5,
            ls=":",
            label=f"FEL median {aggregate[aggregate_after_median]:.2f}",
        )
        axes[row_index, 1].set_xlabel(f"{title.lower()} error [mrad]")
        axes[row_index, 1].set_ylabel("# heliostats")
        axes[row_index, 1].set_title(f"{title}: error distribution")
        axes[row_index, 1].legend(fontsize=8)

        axes[row_index, 2].hist(changes, bins=15, alpha=0.75, color="C2")
        axes[row_index, 2].axvline(0.0, color="black", lw=1, ls="--")
        axes[row_index, 2].set_xlabel("FEL − Stage 1 [mrad]")
        axes[row_index, 2].set_ylabel("# heliostats")
        axes[row_index, 2].set_title(f"{title}: improvement (< 0 is better)")

    fig.suptitle(f"FEL evaluation: context={aggregate['context_split']}, score={split}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _write_markdown(
    rows: list[dict], aggregate: dict, path: pathlib.Path, split: str, has_gt: bool
) -> None:
    lines = [
        f"# FEL evaluation — {split} split",
        "",
        f"- Encoder context split: {aggregate['context_split']}",
        f"- Scored split: {split}",
        f"- Heliostats: {aggregate['n_heliostats']}",
        f"- Mean centroid error: {aggregate['mrad_before_mean']:.3f} → "
        f"{aggregate['mrad_after_mean']:.3f} mrad",
        f"- Median: {aggregate['mrad_before_median']:.3f} → "
        f"{aggregate['mrad_after_median']:.3f} mrad",
        f"- Mean direction error: {aggregate['direction_mrad_before_mean']:.3f} → "
        f"{aggregate['direction_mrad_after_mean']:.3f} mrad",
        f"- Median direction error: {aggregate['direction_mrad_before_median']:.3f} → "
        f"{aggregate['direction_mrad_after_median']:.3f} mrad",
        f"- Heliostats improved by centroid mean: "
        f"{aggregate['centroid_heliostats_improved']}/{aggregate['n_heliostats']}",
        f"- Heliostats improved by direction mean: "
        f"{aggregate['direction_heliostats_improved']}/{aggregate['n_heliostats']}",
        "",
        "| heliostat | context n | test n | centroid before | centroid after | direction before | direction after | |Δθ| |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(rows, key=lambda r: r["mrad_after_mean"] - r["mrad_before_mean"]):
        lines.append(
            f"| {r['heliostat_id']} | {r['n_context_measurements']} | "
            f"{r['n_evaluation_measurements']} | {r['mrad_before_mean']:.3f} | "
            f"{r['mrad_after_mean']:.3f} | {r['direction_mrad_before_mean']:.3f} | "
            f"{r['direction_mrad_after_mean']:.3f} | {r['delta_norm']:.4f} |"
        )
    if has_gt:
        lines += [
            "",
            "## Parameter recovery (MAE vs ground-truth perturbations)",
            "",
            "| group | θ_KR MAE | θ_KR+Δθ MAE |",
            "|---|---|---|",
        ]
        group_names = [name for name, _, _ in _PARAM_GROUPS]
        for name in group_names:
            keyed = [r["recovery"][name] for r in rows if "recovery" in r]
            if not keyed:
                continue
            mae_b = sum(k["mae_before"] for k in keyed) / len(keyed)
            mae_a = sum(k["mae_after"] for k in keyed) / len(keyed)
            lines.append(f"| {name} | {mae_b:.3f} | {mae_a:.3f} |")
    path.write_text("\n".join(lines) + "\n")
