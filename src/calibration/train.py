"""
Two-stage kinematic reconstruction training for a single heliostat.

Direct port of one_heliostat_training_demo.ipynb (Cells 6-31).

Stage 1 — AlignmentLoss (motor-position MSE, no ray tracing, fast)
Stage 2 — FocalSpotLoss (ray-traced centroid MSE, mini-batched)

Saves to output_dir/:
    results.json               — pre/after-S1/after-S2 mrad metrics
    perturbations.json         — copy of GT perturbations
    convergence_history.csv    — epoch, stage, train_loss, val_loss, mrad_train_mean, ...
    kinematic_parameters.json  — final trained parameter values
    kinematic_history.json     — per-epoch parameter trajectory
    metrics_table.txt          — ASCII accuracy table
    plots/
        mrad_convergence.png
        loss_curves.png
        param_trajectories.png (only when GT perturbations are available)
        trail_morning.png
        trail_noon.png
        trail_afternoon.png
        test_flux/
            sample_NNNN.png
"""

import csv
import json
import logging
import math
import pathlib
import sys
import time
from functools import lru_cache

import h5py
import matplotlib.gridspec as mgridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

import config as _paths  # noqa: E402  (src/ is on sys.path via the entry point)

if _paths.PAINT_LIBRARY_DIR is not None:
    sys.path.insert(0, str(_paths.PAINT_LIBRARY_DIR))

from artist.flux import get_center_of_mass
from artist.geometry import bitmap_coordinates_to_target_coordinates
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from artist.scenario.scenario import Scenario
from artist.util import constants as _const, get_device, indices, set_logger_config
from artist.util import setup_distributed_environment

from artist_extensions.contour_loss import (
    ContourExtractor,
    HybridFocalContourLoss,
    WortbergContourLoss,
    build_contour_ground_truth,
)
from artist_extensions.ot_loss import SinkhornOTLoss
from artist_extensions.projection_loss import MultiScaleProjectionLoss
from artist_extensions.loss_functions_ext import (
    AlignmentLoss,
    ComVectorAlignmentLoss,
    ForwardAimLoss,
    MotorStepLoss,
    NormalAlignmentLoss,
    robust_reduce,
    robust_reduce_centered,
    robust_reduce_squared,
)
from utils.flux_preprocessing import preprocess_predicted_flux
from utils.synth_data import (
    _forward_pass,
    SyntheticDatasetParser,
    apply_perturbations,
    reset_perturbations,
)

log = logging.getLogger(__name__)


def _append_epoch_log(path, row: dict) -> None:
    """Append one row to a CSV that is flushed immediately.

    Written every epoch so that timing and loss curves survive a job that is killed by
    the walltime limit before the end-of-run files are written.
    """
    path = pathlib.Path(path)
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)
        fh.flush()


# ---------------------------------------------------------------------------
# Helpers: scenario / data loading
# ---------------------------------------------------------------------------

def _load_scenario(heliostat_id: str, cfg, device: torch.device, scenario_path=None):
    if scenario_path is None:
        scenario_path = pathlib.Path(cfg.SCENARIO_PATH_TEMPLATE.format(heliostat_id=heliostat_id))
    else:
        scenario_path = pathlib.Path(scenario_path)
    if not scenario_path.exists():
        raise FileNotFoundError(f"Scenario not found: {scenario_path}")

    with h5py.File(scenario_path, "r") as fh:
        scenario = Scenario.load_scenario_from_hdf5(
            scenario_file=fh,
            device=device,
            number_of_surface_points_per_facet=torch.tensor(
                [cfg.SURFACE_POINTS_PER_FACET, cfg.SURFACE_POINTS_PER_FACET]
            ),
        )

    hg = scenario.heliostat_field.heliostat_groups[0]
    # Multi-heliostat (neighbourhood) scenarios: resolve the studied row by name,
    # never assume row 0. Only the studied row is ever activated/trained.
    hel_idx      = hg.names.index(heliostat_id)
    hel_pos      = hg.positions[hel_idx, :3].float()
    target_areas = scenario.solar_tower.target_areas
    target_ctrs  = target_areas[indices.planar_target_areas].centers[:, :3].float()
    tower_ref    = target_ctrs.mean(dim=0)
    hel_dist_m   = torch.norm(hel_pos - tower_ref.to(device)).item()

    log.info(f"Scenario: {scenario_path}")
    log.info(f"Heliostat {heliostat_id}  |  dist-to-tower = {hel_dist_m:.1f} m")
    if hg.number_of_heliostats > 1:
        log.info(f"  group members {hg.names} — studied row {hel_idx}; "
                 "all others are passive (blocking) neighbours, never trained")
    return scenario, hg, hel_dist_m, hel_idx


def _one_hot_active(index: int, count: int, size: int, device: torch.device) -> torch.Tensor:
    """Active mask of length `size` holding `count` instances at `index`, zero elsewhere.

    Single-heliostat scenarios reduce to the historical ``torch.tensor([count])``.
    """
    mask = torch.zeros(size, dtype=torch.long, device=device)
    mask[index] = count
    return mask


def _load_split(
    heliostat_id: str,
    dataset_dir: pathlib.Path,
    split: str,
    heliostat_group,
    scenario,
    device: torch.device,
):
    """Return (flux, centroids, rays, motor_pos, active_mask, target_mask) or None."""
    split_dir = dataset_dir / split / heliostat_id
    if not split_dir.exists():
        return None

    n_samples = sum(1 for d in split_dir.iterdir() if d.is_dir() and d.name.isdigit())
    if n_samples == 0:
        return None

    parser  = SyntheticDatasetParser(dataset_dir / split)
    mapping = [(heliostat_id, list(range(n_samples)), list(range(n_samples)))]
    return parser.parse_data_for_reconstruction(
        heliostat_data_mapping=mapping,
        heliostat_group=heliostat_group,
        scenario=scenario,
        device=device,
    )



def _load_split_real(
    heliostat_id: str,
    cfg,
    paint_split: str,
    hg,
    scenario,
    device: torch.device,
):
    """Load one PAINT benchmark split for a single heliostat using real flux images.

    paint_split is the PAINT convention name: "train", "validation", or "test".
    Returns the same 6-tuple as _load_split, or None if the heliostat is absent.
    """
    from artist.io.paint_calibration_parser import PaintCalibrationDataParser

    mapping_by_id = _paint_mapping_by_id(
        str(pathlib.Path(cfg.BENCHMARK_CSV)),
        str(pathlib.Path(cfg.CALIBRATION_DIR)),
        str(pathlib.Path(cfg.REAL_FLUX_DIR)),
        paint_split,
    )
    item = mapping_by_id.get(heliostat_id)
    if item is None:
        log.warning(f"  {heliostat_id} not found in PAINT {paint_split} split")
        return None
    hel_mapping = [(heliostat_id, item[0], item[1])]

    # Optional single-target restriction: keep only calibration samples whose
    # target_name matches cfg.TARGET_FILTER (drops the others, keeping cal/flux
    # lists aligned). Used to control for aim target across heliostats.
    target_filter = getattr(cfg, "TARGET_FILTER", None)
    if target_filter:
        h, cals, fluxes = hel_mapping[0]
        keep = [
            i for i, cf in enumerate(cals)
            if json.load(open(cf)).get("target_name") == target_filter
        ]
        if not keep:
            log.warning(
                f"  {heliostat_id}: 0 samples for target '{target_filter}' "
                f"in {paint_split} split"
            )
            return None
        hel_mapping = [(h, [cals[i] for i in keep], [fluxes[i] for i in keep])]
        log.info(
            f"  target '{target_filter}': kept {len(keep)}/{len(cals)} "
            f"{paint_split} samples for {heliostat_id}"
        )

    log.info(f"  PAINT {paint_split}: {len(hel_mapping[0][1])} samples for {heliostat_id}")
    parser = PaintCalibrationDataParser(
        centroid_extraction_method=getattr(cfg, "CENTROID_METHOD", "UTIS"),
    )
    return parser.parse_data_for_reconstruction(
        heliostat_data_mapping=hel_mapping,
        heliostat_group=hg,
        scenario=scenario,
        device=device,
    )


@lru_cache(maxsize=6)
def _paint_mapping_by_id(
    benchmark_csv: str,
    calibration_dir: str,
    flux_dir: str,
    split: str,
) -> dict[str, tuple[list[pathlib.Path], list[pathlib.Path]]]:
    """Build and index each PAINT split once for a multi-heliostat process."""
    from utils.evaluation import build_heliostat_data_mapping

    full_mapping = build_heliostat_data_mapping(
        pathlib.Path(benchmark_csv),
        pathlib.Path(calibration_dir),
        pathlib.Path(flux_dir),
        split,
    )
    return {
        heliostat_id: (calibration_paths, flux_paths)
        for heliostat_id, calibration_paths, flux_paths in full_mapping
    }


def _pool_and_split(
    heliostat_id: str,
    train_data, val_data, test_data,
    train_size: int,
    cfg,
    device: torch.device,
    swap_val_test: bool = True,
    hel_idx: int = 0,
    n_hel: int = 1,
):
    """
    Aggregate train+val+test into one pool, filter for active pixels, then
    re-split with the PAINT DatasetSplitter (azimuth or balanced strategy).

    Returns
    -------
    train_tuple, val_tuple, test_tuple, pool_rays
        Each tuple is (flux, centroids, rays, motor_pos, active_mask, target_mask).
        pool_rays [N_pool, *] contains rays for every kept sample — used for the
        split-coverage polar plot in run().
    """
    try:
        import pandas as pd
        from paint.data.dataset_splits import DatasetSplitter
        import paint.util.paint_mappings as paint_mappings
    except ImportError as exc:
        raise ImportError(
            "PAINT library not found. Ensure Master Thesis/PAINT/ is on sys.path."
        ) from exc

    val_size   = getattr(cfg, "SPLITTER_VAL_SIZE", 50)
    split_type = getattr(cfg, "SPLITTER_TYPE", "balanced")

    # Aggregate all available splits (val may be None)
    parts = [d for d in (train_data, val_data, test_data) if d is not None]
    pool_flux        = torch.cat([p[0] for p in parts], dim=0)
    pool_centroids   = torch.cat([p[1] for p in parts], dim=0)
    pool_rays        = torch.cat([p[2] for p in parts], dim=0)
    pool_motor_pos   = torch.cat([p[3] for p in parts], dim=0)
    pool_target_mask = torch.cat([p[5] for p in parts], dim=0)   # skip active_mask (index 4)

    # Filter pool for active pixels (single pass, same threshold as per-split filter)
    min_pct = getattr(cfg, "MIN_ACTIVE_PIXEL_PERCENT", 2.0)
    n_raw   = pool_flux.shape[0]
    active_pct = torch.tensor(
        [float((pool_flux[i] > 0.01).sum()) / float(pool_flux[i].numel()) * 100.0
         for i in range(n_raw)],
        dtype=torch.float32,
    )
    keep             = active_pct >= min_pct
    pool_flux        = pool_flux[keep]
    pool_centroids   = pool_centroids[keep]
    pool_rays        = pool_rays[keep]
    pool_motor_pos   = pool_motor_pos[keep]
    pool_target_mask = pool_target_mask[keep]
    n_pool = int(keep.sum().item())
    log.info(f"  pool after filter: {n_pool}/{n_raw}  (rejected {n_raw - n_pool})")

    if n_pool < train_size + 2 * val_size:
        effective_train = n_pool - 2 * val_size
        if effective_train < 10:
            raise RuntimeError(
                f"Pool too small: capped train_size would be {effective_train} "
                f"(pool={n_pool}, 2×val_size={2*val_size}), minimum is 10."
            )
        log.warning(
            f"  Pool too small for train_size={train_size}: "
            f"only {n_pool} samples, need {train_size + 2 * val_size}. "
            f"Capping train_size to {effective_train}."
        )
        train_size = effective_train

    # Azimuth / elevation from incident_ray_direction
    # The ray points FROM the sun TO the heliostat (downward), so negate for sun direction.
    _sun       = -pool_rays.cpu().numpy()
    azimuths   = np.degrees(np.arctan2(_sun[:, 0], _sun[:, 1])) % 360.0
    elevations = np.degrees(np.arcsin(np.clip(_sun[:, 2], -1.0, 1.0)))

    heliostat_df = pd.DataFrame({
        paint_mappings.HELIOSTAT_ID: heliostat_id,
        paint_mappings.AZIMUTH:     azimuths,
        paint_mappings.ELEVATION:   elevations,
        paint_mappings.DATETIME:    pd.Timestamp("2020-06-15 12:00:00"),  # dummy tiebreaker
        paint_mappings.SPLIT_KEY:   "",
    }, index=range(n_pool))

    if split_type == "azimuth":
        split_df = DatasetSplitter._get_azimuth_splits(heliostat_df, train_size, val_size)
    elif split_type == "balanced":
        split_df = DatasetSplitter._get_balanced_splits(heliostat_df, train_size, val_size)
    else:
        raise ValueError(
            f"Unsupported SPLITTER_TYPE {split_type!r}. Use 'azimuth' or 'balanced'."
        )

    train_idx = split_df[split_df[paint_mappings.SPLIT_KEY] == paint_mappings.TRAIN_INDEX].index.tolist()
    val_idx   = split_df[split_df[paint_mappings.SPLIT_KEY] == paint_mappings.VALIDATION_INDEX].index.tolist()
    test_idx  = split_df[split_df[paint_mappings.SPLIT_KEY] == paint_mappings.TEST_INDEX].index.tolist()
    log.info(
        f"  DatasetSplitter ({split_type}): "
        f"train={len(train_idx)}  val={len(val_idx)}  test={len(test_idx)}"
    )
    if swap_val_test:
        val_idx, test_idx = test_idx, val_idx
        log.info("  val↔test swapped (SWAP_VAL_TEST=True)")

    def _slice(idx):
        t = torch.tensor(idx, device=device)
        return (
            pool_flux[t],
            pool_centroids[t],
            pool_rays[t],
            pool_motor_pos[t],
            _one_hot_active(hel_idx, len(idx), n_hel, device),
            pool_target_mask[t],
        )

    return _slice(train_idx), _slice(val_idx), _slice(test_idx), pool_rays


def _load_fixed_split_real(heliostat_id: str, cfg, hg, scenario, device: torch.device,
                              hel_idx: int = 0, n_hel: int = 1):
    """Load the benchmark CSV's OWN train/validation/test assignment verbatim.

    _pool_and_split() pools all samples and re-derives a NEW split via the PAINT
    DatasetSplitter, sized by cfg.SPLITTER_TRAIN_SIZE/VAL_SIZE. That is the right
    thing when the goal is a specific, controlled train size — but it means a
    benchmark CSV that ALREADY carries a fixed, meaningful split (e.g. the
    field-wide 50/20/20 CSV) gets silently discarded and replaced with a different
    one. This function is for when "the dataset has a 50-20-20 split" is supposed to
    mean "use it", not "recompute one" — e.g. because train_size/val_size defaults
    (100/50) don't even fit inside a 90-sample-per-heliostat pool.

    The active-pixel quality filter is still applied per split (a data-quality gate,
    not a resampling scheme, so keeping it is correct in both modes). The val/test
    swap is also still applied for consistency with every other result in this
    project, since this benchmark CSV was built by the same PAINT DatasetSplitter
    convention (VALIDATION_INDEX = intended final-eval set).

    `hel_idx`/`n_hel` build a proper one-hot active mask across the WHOLE group
    (not just a size-1 count, which only happens to work for single-heliostat
    scenarios) -- needed because this dataset's own scenario_path can be a
    multi-member neighbourhood scenario even when this particular run doesn't
    use blocking (e.g. Stage 1, which never ray-traces).

    Returns the same 4-tuple shape as _pool_and_split: (train, val, test, None).
    The 4th slot (pool_rays) is unused downstream even in the _pool_and_split path
    (dead — verified by grep for `full_train_rays`) so it is returned as None
    rather than fabricated.
    """
    min_pct = getattr(cfg, "MIN_ACTIVE_PIXEL_PERCENT", 2.0)

    def _filter_active(data):
        if data is None:
            return None
        flux, centroids, rays, motor_pos, active_mask, target_mask = data
        n_raw = flux.shape[0]
        active_pct = torch.tensor(
            [float((flux[i] > 0.01).sum()) / float(flux[i].numel()) * 100.0
             for i in range(n_raw)],
            dtype=torch.float32,
        )
        keep = active_pct >= min_pct
        n_keep = int(keep.sum().item())
        if n_keep < n_raw:
            log.info(f"    active-pixel filter: kept {n_keep}/{n_raw}")
        return (
            flux[keep], centroids[keep], rays[keep], motor_pos[keep],
            _one_hot_active(hel_idx, n_keep, n_hel, device),
            target_mask[keep],
        )

    train_data = _filter_active(_load_split_real(heliostat_id, cfg, "train",      hg, scenario, device))
    val_data   = _filter_active(_load_split_real(heliostat_id, cfg, "validation", hg, scenario, device))
    test_data  = _filter_active(_load_split_real(heliostat_id, cfg, "test",       hg, scenario, device))

    if getattr(cfg, "SWAP_VAL_TEST", True):
        val_data, test_data = test_data, val_data
        log.info("  val↔test swapped (SWAP_VAL_TEST=True)")

    for name, d in (("train", train_data), ("val", val_data), ("test", test_data)):
        log.info(f"  fixed split {name}: {0 if d is None else d[0].shape[0]} samples")

    return train_data, val_data, test_data, None


def _load_fixed_split_synthetic(heliostat_id: str, dataset_dir: pathlib.Path, cfg, hg, scenario,
                                  device: torch.device, hel_idx: int = 0, n_hel: int = 1):
    """Like `_load_fixed_split_real`, but sourced from a pre-generated synthetic
    `dataset_dir` (train/val/test/{id}/{idx}/...) instead of the real PAINT benchmark.

    For datasets that already carry a specific, meaningful split baked in at
    generation time (e.g. real sun positions pooled from a fixed 50/20/20 benchmark
    CSV, as in `generate_occlusion_dataset.py`), honors it verbatim -- no pooling,
    no DatasetSplitter re-split, so results stay comparable across runs that are
    only supposed to differ in something else (e.g. injected blocking level).

    `hel_idx`/`n_hel` build a proper one-hot active mask across the WHOLE group
    (not just a size-1 count, which only happens to work for single-heliostat
    scenarios) -- needed because this dataset's own scenario_path can be a
    multi-member neighbourhood scenario even when this particular run doesn't
    use blocking (e.g. Stage 1, which never ray-traces).
    """
    min_pct = getattr(cfg, "MIN_ACTIVE_PIXEL_PERCENT", 2.0)

    def _filter_active(data):
        if data is None:
            return None
        flux, centroids, rays, motor_pos, active_mask, target_mask = data
        n_raw = flux.shape[0]
        active_pct = torch.tensor(
            [float((flux[i] > 0.01).sum()) / float(flux[i].numel()) * 100.0
             for i in range(n_raw)],
            dtype=torch.float32,
        )
        keep = active_pct >= min_pct
        n_keep = int(keep.sum().item())
        if n_keep < n_raw:
            log.info(f"    active-pixel filter: kept {n_keep}/{n_raw}")
        return (
            flux[keep], centroids[keep], rays[keep], motor_pos[keep],
            _one_hot_active(hel_idx, n_keep, n_hel, device),
            target_mask[keep],
        )

    train_data = _filter_active(_load_split(heliostat_id, dataset_dir, "train", hg, scenario, device))
    val_data   = _filter_active(_load_split(heliostat_id, dataset_dir, "val",   hg, scenario, device))
    test_data  = _filter_active(_load_split(heliostat_id, dataset_dir, "test",  hg, scenario, device))

    if getattr(cfg, "SWAP_VAL_TEST", True):
        val_data, test_data = test_data, val_data
        log.info("  val<->test swapped (SWAP_VAL_TEST=True)")

    for name, d in (("train", train_data), ("val", val_data), ("test", test_data)):
        log.info(f"  fixed split {name}: {0 if d is None else d[0].shape[0]} samples")

    return train_data, val_data, test_data, None


def _load_perturbations(dataset_dir: pathlib.Path, heliostat_id: str, device: torch.device):
    """Load perturbations.json and return as tensor dict (or None if absent)."""
    pfile = dataset_dir / "perturbations.json"
    if not pfile.exists():
        return None
    with open(pfile) as fh:
        raw = json.load(fh)
    if heliostat_id not in raw:
        return None
    hp = raw[heliostat_id]
    return {
        "rotation":        torch.tensor([hp["rotation_rad"]],       dtype=torch.float32, device=device),
        "actuator_angle":  torch.tensor([hp["actuator_angle_rad"]], dtype=torch.float32, device=device),
        "actuator_stroke": torch.tensor([hp["actuator_stroke_m"]],  dtype=torch.float32, device=device),
        "actuator_offset": torch.tensor([hp["actuator_offset_m"]],  dtype=torch.float32, device=device),
        "translation":     torch.tensor([hp["translation_m"]],      dtype=torch.float32, device=device),
        "base_position":   torch.tensor([hp["base_position_m"]],    dtype=torch.float32, device=device),
    }


# ---------------------------------------------------------------------------
# Helpers: visualization utilities
# ---------------------------------------------------------------------------

def _bitmap_centroid(flux_img: torch.Tensor):
    """Return (col, row) pixel centroid, or (None, None) if flux is empty."""
    f    = flux_img.cpu().float().numpy()
    fsum = f.sum()
    if fsum < 1e-12:
        return None, None
    h, w = f.shape
    cols = np.arange(w, dtype=np.float32).reshape(1, -1)
    rows = np.arange(h, dtype=np.float32).reshape(-1, 1)
    return float((f * cols).sum() / fsum), float((f * rows).sum() / fsum)


def _to_norm(flux: torch.Tensor) -> np.ndarray:
    f    = flux.cpu().float()
    fmax = f.max()
    return (f / fmax).numpy() if fmax > 1e-12 else f.numpy()


def _intersect_directions_with_target(
    ray_origins: torch.Tensor,
    ray_directions: torch.Tensor,
    scenario,
    target_indices: torch.Tensor,
    bitmap_h: int,
    bitmap_w: int,
    device,
):
    """Intersect rays (origin, direction) with each sample's planar target.

    Returns a list of (col, row) pixel coordinates per sample, or None where the
    ray is parallel to / points away from the plane (i.e. lands off the target).
    """
    planar = scenario.solar_tower.target_areas[indices.planar_target_areas]
    ti   = target_indices.to(device)
    ctr  = planar.centers[ti][:, :3]                                  # [N,3]
    dims = planar.dimensions[ti]
    w_m  = dims[:, indices.target_dimensions_width]
    h_m  = dims[:, indices.target_dimensions_height]
    plane_normal = torch.nn.functional.normalize(planar.normals[ti][:, :3], dim=-1)

    denom = (ray_directions * plane_normal).sum(-1)                   # [N]
    t     = ((ctr - ray_origins) * plane_normal).sum(-1) / denom
    hit   = ray_origins + t[:, None] * ray_directions                # [N,3]

    # Planar targets lie in the world x-z plane (e-axis=[1,0,0], u-axis=[0,0,1]),
    # matching bitmap_coordinates_to_target_coordinates. Invert that linear map.
    e_norm = 0.5 - (hit[:, 0] - ctr[:, 0]) / w_m
    u_norm = 0.5 - (hit[:, 2] - ctr[:, 2]) / h_m
    px_col = e_norm * bitmap_w - 0.5
    px_row = u_norm * bitmap_h - 0.5

    valid = denom.abs() > 1e-8
    pixels = []
    for i in range(px_col.shape[0]):
        if bool(valid[i]) and bool(torch.isfinite(px_col[i])) and bool(torch.isfinite(px_row[i])):
            pixels.append((float(px_col[i]), float(px_row[i])))
        else:
            pixels.append(None)
    return pixels


def _concentrator_normal_from_motors(kinematic, motor_positions: torch.Tensor, device):
    """Rigid-body concentrator surface normal for each sample's motor positions,
    evaluated under the kinematics' CURRENT parameters (no B-spline surface).

    Returns a unit direction tensor [N, 3].
    """
    normal_local = torch.tensor([0.0, -1.0, 0.0, 0.0], device=device)
    orientations = kinematic._compute_orientations_from_motor_positions(
        motor_positions.to(device), device
    )
    return torch.nn.functional.normalize((orientations @ normal_local)[:, :3], dim=-1)


def _true_concentrator_normal(
    ray_origins: torch.Tensor,
    incident_rays: torch.Tensor,
    target_centroids: torch.Tensor,
    device,
):
    """The physical mirror normal that reflects the sun onto the GT centroid c_gt.

    Pure geometry (no kinematics, no perturbation values): the normal is the
    bisector of the direction toward the sun and the direction toward c_gt. By
    construction of the synthetic data, this equals the true mirror normal at the
    recorded motors m_c. Returns a unit direction tensor [N, 3].
    """
    to_sun    = torch.nn.functional.normalize(-incident_rays[:, :3].to(device), dim=-1)
    to_target = torch.nn.functional.normalize(
        target_centroids[:, :3].to(device) - ray_origins, dim=-1
    )
    return torch.nn.functional.normalize(to_sun + to_target, dim=-1)


# ---------------------------------------------------------------------------
# Helpers: evaluation
# ---------------------------------------------------------------------------

def _direction_error_mrad(kinematic, hg, motor_positions, incident_rays,
                          target_centroids, active_mask, base_pos_dev, device):
    """Direction-only pointing error [mrad], per sample.

    The angle between the beam the CURRENT kinematics would reflect (sun reflected
    about the rigid-body concentrator normal at the recorded motors) and the
    direction from the mirror to the observed centroid c_gt. This is a PURE
    pointing metric: it uses the kinematic normal only, with no mirror-surface
    ray tracing, so it excludes surface (canting/shape) spread. Matches the
    convention used by the DLR/Wortberg pointing-accuracy evaluation.
    """
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=active_mask, device=device)
        rep = base_pos_dev.repeat_interleave(active_mask, dim=0)
        pad = torch.zeros(rep.shape[0], 1, device=device)
        kinematic.active_heliostat_positions = (
            kinematic.active_heliostat_positions + torch.cat([rep, pad], dim=1)
        )
        origins = kinematic.active_heliostat_positions[:, :3]
        normal = _concentrator_normal_from_motors(kinematic, motor_positions, device)
        d_in = torch.nn.functional.normalize(incident_rays[:, :3].to(device), dim=-1)
        reflected = torch.nn.functional.normalize(
            d_in - 2 * (d_in * normal).sum(-1, keepdim=True) * normal, dim=-1
        )
        measured = torch.nn.functional.normalize(
            target_centroids[:, :3].to(device) - origins, dim=-1
        )
        # atan2(||cross||, dot) in float64: well-conditioned at small angles, unlike
        # arccos(dot), whose derivative vanishes near cos=1 so float32 rounds any
        # angle below ~0.3 mrad down to exactly 0.
        r64 = reflected.double()
        m64 = measured.double()
        cross_norm = torch.linalg.cross(r64, m64, dim=-1).norm(dim=-1)
        dot = (r64 * m64).sum(-1)
        return (torch.atan2(cross_norm, dot) * 1000.0).cpu().numpy()


def _snapshot_kinematic(kinematic) -> dict:
    """Clone every parameter apply_perturbations() touches, for later restore."""
    snap = {
        "rotation": kinematic.rotation_deviation_parameters.data.clone(),
        "actuator_angle": kinematic.actuators.optimizable_parameters.data[
            :, indices.actuator_initial_angle, :
        ].clone(),
        "actuator_stroke": kinematic.actuators.optimizable_parameters.data[
            :, indices.actuator_initial_stroke_length, :
        ].clone(),
        "actuator_offset": kinematic.actuators.non_optimizable_parameters.data[
            :, indices.actuator_offset, :
        ].clone(),
        "translation": kinematic.translation_deviation_parameters.data.clone(),
        "base_position": (
            kinematic._base_position_deviation.detach().clone()
            if hasattr(kinematic, "_base_position_deviation") else None
        ),
        # The WHOLE actuator tensors too: Stage 2 also trains parameters that
        # apply_perturbations() never touches (e.g. the pivot radius). Restoring only the
        # perturbed slices left those at their FITTED values inside the "ground truth" of
        # _true_axis_error_mrad (AA30: logged 4.6 mrad after Stage 2 vs the correct 0.83).
        "actuator_opt_full": kinematic.actuators.optimizable_parameters.data.clone(),
        "actuator_nonopt_full": kinematic.actuators.non_optimizable_parameters.data.clone(),
    }
    return snap


def _restore_kinematic(kinematic, snap: dict) -> None:
    """Inverse of _snapshot_kinematic (reset_perturbations' fields plus the full actuators)."""
    reset_perturbations(kinematic, snap)
    kinematic.actuators.optimizable_parameters.data.copy_(snap["actuator_opt_full"])
    kinematic.actuators.non_optimizable_parameters.data.copy_(snap["actuator_nonopt_full"])


def _true_axis_error_mrad(kinematic, hg, motor_positions, incident_rays,
                          active_mask, base_pos_dev, nominal_snapshot,
                          pert_tensors, device):
    """Wortberg's tracking error theta(r_G, r_P) [mrad], per sample.

    The angle between the beam the FITTED kinematics reflect and the beam the
    GROUND-TRUTH kinematics reflect, both at the recorded motors. Unlike
    _direction_error_mrad, this never references the measured centroid c_gt, so
    it is zero at the true parameters. On a real (deflectometry) surface c_gt is
    displaced off the reflection axis by the surface itself, which biases any
    c_gt-referenced metric at truth; this one is immune to that.

    Synthetic data only: it needs the GT perturbations and the nominal parameter
    values the dataset was generated from. Returns None when either is missing.
    """
    if pert_tensors is None or nominal_snapshot is None:
        return None

    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=active_mask, device=device)
        rep = base_pos_dev.repeat_interleave(active_mask, dim=0)
        pad = torch.zeros(rep.shape[0], 1, device=device)
        origins_dev = torch.cat([rep, pad], dim=1)
        kinematic.active_heliostat_positions = (
            kinematic.active_heliostat_positions + origins_dev
        )
        d_in = torch.nn.functional.normalize(incident_rays[:, :3].to(device), dim=-1)

        def _reflected():
            n = _concentrator_normal_from_motors(kinematic, motor_positions, device)
            return torch.nn.functional.normalize(
                d_in - 2 * (d_in * n).sum(-1, keepdim=True) * n, dim=-1
            )

        r_pred = _reflected()

        # Ground truth = the nominal parameters the dataset was generated from,
        # plus the GT perturbations. Swap them in, measure, swap back.
        fitted = _snapshot_kinematic(kinematic)
        _restore_kinematic(kinematic, nominal_snapshot)
        pert_snap = apply_perturbations(kinematic, pert_tensors, device)
        hg.activate_heliostats(active_heliostats_mask=active_mask, device=device)
        kinematic.active_heliostat_positions = (
            kinematic.active_heliostat_positions + origins_dev
        )
        r_gt = _reflected()
        reset_perturbations(kinematic, pert_snap)
        _restore_kinematic(kinematic, fitted)

        # atan2 in float64 for the same small-angle conditioning reason as above.
        a, b = r_pred.double(), r_gt.double()
        cross_norm = torch.linalg.cross(a, b, dim=-1).norm(dim=-1)
        dot = (a * b).sum(-1)
        return (torch.atan2(cross_norm, dot) * 1000.0).cpu().numpy()


def _geometric_init(kinematic, hg, train_motor_pos, train_rays, train_centroids,
                    train_active_mask, base_pos_dev, cfg, device):
    """Seed the Stage-1 orientation parameters from a closed-form mount-misorientation
    estimate (Kabsch / Wahba), then fit the 4 tilts + 2 phi_0 to reproduce it.

    Rationale (see AA23_METHOD_STUDY.md): for heliostats with a large mount
    reorientation, a single gradient descent from nominal lands in a wrong local
    basin. The optimal single rotation ``dR`` mapping the nominal forward normals
    onto the desired (sun<->c_gt bisector) normals is available in closed form; using
    it as the start puts Stage 1 in the correct basin deterministically. Stroke /
    offset / linkage are left at nominal here (orientation-only seed); the main
    Stage-1 loop then refines everything per config.
    """
    ia = indices.actuator_initial_angle
    is_ = indices.actuator_initial_stroke_length

    def _med_angle(x, y):
        c = (torch.nn.functional.normalize(x, dim=-1)
             * torch.nn.functional.normalize(y, dim=-1)).sum(-1).clamp(-1.0, 1.0)
        return torch.arccos(c).median()

    # Normal clouds at the current (nominal) parameters.
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=train_active_mask, device=device)
        rep = base_pos_dev.repeat_interleave(train_active_mask, dim=0)
        pad = torch.zeros(rep.shape[0], 1, device=device)
        kinematic.active_heliostat_positions = (
            kinematic.active_heliostat_positions + torch.cat([rep, pad], dim=1)
        )
        origins = kinematic.active_heliostat_positions[:, :3]
        a = _concentrator_normal_from_motors(kinematic, train_motor_pos, device)
        b = _true_concentrator_normal(origins, train_rays, train_centroids, device)

        # Kabsch: rotation R minimizing sum||b_i - R a_i||^2.
        Hm = a.T @ b
        U, S, Vt = torch.linalg.svd(Hm)
        d = torch.sign(torch.det(Vt.T @ U.T))
        R = Vt.T @ torch.diag(torch.tensor([1.0, 1.0, float(d)], device=device)) @ U.T
        if _med_angle(a @ R, b) < _med_angle(a @ R.T, b):
            R = R.T
        t_target = torch.nn.functional.normalize(a @ R.T, dim=-1)
        dR_angle = torch.arccos(((torch.trace(R) - 1) / 2).clamp(-1.0, 1.0)).item()

    # Fit the orientation params (rotation tilts + phi_0) to reproduce t_target.
    b_rot = getattr(cfg, "_BOUND_ROTATION_TRAIN_RAD", 0.5)
    b_ang = getattr(cfg, "_BOUND_ACTUATOR_ANGLE_TRAIN_RAD", 0.5)
    angle0 = kinematic.actuators.optimizable_parameters[:, ia, :].detach().clone()
    stroke0 = kinematic.actuators.optimizable_parameters[:, is_, :].detach().clone()
    opt = torch.optim.Adam(
        [
            {"params": kinematic.rotation_deviation_parameters, "lr": getattr(cfg, "GEOMETRIC_INIT_LR", 3e-3)},
            {"params": kinematic.actuators.optimizable_parameters, "lr": getattr(cfg, "GEOMETRIC_INIT_LR", 3e-3)},
        ],
        lr=getattr(cfg, "GEOMETRIC_INIT_LR", 3e-3),
    )
    for _ in range(int(getattr(cfg, "GEOMETRIC_INIT_EPOCHS", 200))):
        opt.zero_grad()
        hg.activate_heliostats(active_heliostats_mask=train_active_mask, device=device)
        nfwd = _concentrator_normal_from_motors(kinematic, train_motor_pos, device)
        loss = ((nfwd - t_target) ** 2).sum(-1).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            # Orientation-only seed: keep stroke at nominal, clamp to bounds.
            kinematic.actuators.optimizable_parameters.data[:, is_, :] = stroke0
            kinematic.rotation_deviation_parameters.data.clamp_(-b_rot, b_rot)
            kinematic.actuators.optimizable_parameters.data[:, ia, :].clamp_(
                angle0 - b_ang, angle0 + b_ang
            )
    with torch.no_grad():
        resid = _med_angle(
            _concentrator_normal_from_motors(kinematic, train_motor_pos, device), t_target
        ).item()
    log.info(
        f"Geometric init: dR angle = {dR_angle * 1000:.0f} mrad  |  "
        f"seed normal residual = {resid * 1000:.1f} mrad"
    )


def _blocker_target_override(cfg, scenario) -> int | None:
    """Experiment F (full-field blocking): fixed aim target for the passive blockers.

    When ``cfg.BLOCKER_TARGET_NAME`` is set (e.g. "solar_tower_juelich_lower"),
    every passive blocker is aimed at that target instead of each sample's own
    target. Unset (default) keeps the Experiment-S convention exactly.
    """
    name = getattr(cfg, "BLOCKER_TARGET_NAME", None)
    if name is None:
        return None
    return int(scenario.solar_tower.target_name_to_index[name])


def _mrad_stats(ev: dict) -> dict:
    # Two named metrics (see _eval_test):
    #   centroid_mrad_*  — ray-traced focal-spot centroid landing (incl. surface)
    #   direction_mrad_* — direction-only kinematic pointing (excl. surface)
    # Legacy mrad_mean/mrad_median are kept as aliases of the centroid metric so
    # existing consumers (aggregate_results.py, plots) are unaffected.
    stats = {
        "mrad_mean":            float(ev["errs_mrad"].mean()),
        "mrad_median":          float(np.median(ev["errs_mrad"])),
        "m_mean":               float(ev["errs_m"].mean()),
        "m_median":             float(np.median(ev["errs_m"])),
        "centroid_mrad_mean":   float(ev["errs_centroid_mrad"].mean()),
        "centroid_mrad_median": float(np.median(ev["errs_centroid_mrad"])),
    }
    if "errs_direction_mrad" in ev:
        stats["direction_mrad_mean"]   = float(ev["errs_direction_mrad"].mean())
        stats["direction_mrad_median"] = float(np.median(ev["errs_direction_mrad"]))
    # Simulated data only: angle between the fitted and the true reflected beam
    # (the simulated headline metric); None on real data.
    if ev.get("errs_true_axis_mrad") is not None:
        stats["true_direction_mrad_mean"]   = float(ev["errs_true_axis_mrad"].mean())
        stats["true_direction_mrad_median"] = float(np.median(ev["errs_true_axis_mrad"]))
        stats["true_direction_mrad_all"]    = [float(v) for v in ev["errs_true_axis_mrad"]]
    return stats


def _eval_test(scenario, hg, test_rays, test_active_mask, test_target_mask,
               test_centroids, test_motor_pos, hel_dist_m: float, cfg, device, label: str,
               hel_idx: int = 0, blocking: bool = False,
               fixed_tilt_rows: list | None = None, fixed_tilt: float | None = None,
               nominal_snapshot: dict | None = None, pert_tensors: dict | None = None):
    """Forward-pass test set, return eval dict with flux, per-sample errs, label.

    Centre-free evaluation: orient the heliostat from the recorded GT motors
    ``test_motor_pos`` (m_c) and measure the beam vs the observed centroid c_gt.
    The original aim point is never used. Two error metrics are reported:

    * ``errs_centroid_mrad`` (a.k.a. ``errs_mrad``) — the ray-traced FOCAL-SPOT
      CENTROID landing error: trace the full mirror surface, take the flux
      centroid, measure its distance to c_gt / range. INCLUDES mirror-surface
      (canting/shape) spread.
    * ``errs_direction_mrad`` — the DIRECTION-ONLY pointing error: angle between
      the reflected beam direction (kinematic normal only) and the direction to
      c_gt. EXCLUDES surface effects.
    * ``errs_true_axis_mrad`` — Wortberg's tracking error theta(r_G, r_P): angle
      between the FITTED and the GROUND-TRUTH reflected beam. Synthetic data only
      (needs pert_tensors + nominal_snapshot), None otherwise.

    NOTE both of the first two metrics are referenced to the MEASURED centroid
    c_gt, so neither is zero at the true parameters: a real surface displaces the
    flux COM off the reflection axis. Only ``errs_true_axis_mrad`` is unbiased at
    truth, so prefer it whenever it is available.
    """
    old_n_rays = scenario.light_sources.light_source_list[0].number_of_rays
    scenario.set_number_of_rays(cfg.DISPLAY_RAYS)

    kinematic = hg.kinematics
    bpd = kinematic._base_position_deviation.detach() if hasattr(kinematic, "_base_position_deviation") \
          else torch.zeros(hg.number_of_heliostats, 3, device=device)

    with torch.no_grad():
        if blocking:
            from blocking_study.blocking_utils import forward_pass_blocking
            pred_cents, pred_flux, _blocked_fracs = forward_pass_blocking(
                scenario, hg, hel_idx, test_rays, test_target_mask, device,
                motor_positions=test_motor_pos, base_pos_delta=bpd,
                target_index_override=_blocker_target_override(cfg, scenario),
                fixed_tilt_rows=fixed_tilt_rows, fixed_tilt=fixed_tilt,
            )
        else:
            pred_cents, pred_flux = _forward_pass(
                scenario, hg, test_rays, test_active_mask, test_target_mask, bpd, device,
                motor_positions=test_motor_pos,
            )

    scenario.set_number_of_rays(old_n_rays)

    # Match FEL evaluation: peak-normalize -> Gaussian blur -> peak-normalize,
    # then extract the centroid from that processed predicted image.
    pred_flux = preprocess_predicted_flux(
        pred_flux,
        float(getattr(cfg, "PREDICTED_FLUX_BLUR_SIGMA", 0.0)),
        int(getattr(cfg, "PREDICTED_FLUX_DENOISE_ROUNDS", 0)),
    )
    pred_bitmap_coords = get_center_of_mass(bitmaps=pred_flux, device=device)
    pred_cents = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=pred_bitmap_coords,
        bitmap_resolution=torch.tensor(
            [pred_flux.shape[-1], pred_flux.shape[-2]],
            device=device,
            dtype=torch.int64,
        ),
        solar_tower=scenario.solar_tower,
        target_area_indices=test_target_mask,
        device=device,
    )

    # Metric 1 — ray-traced focal-spot centroid landing error (includes surface).
    errs_centroid_mrad = (
        torch.norm(pred_cents[:, :3] - test_centroids[:, :3], dim=1) / hel_dist_m * 1000
    ).cpu().numpy()
    errs_m = errs_centroid_mrad * hel_dist_m / 1000.0

    # Metric 2 — direction-only kinematic pointing error (excludes surface).
    errs_direction_mrad = _direction_error_mrad(
        kinematic, hg, test_motor_pos, test_rays, test_centroids,
        test_active_mask, bpd, device,
    )

    # Metric 3 — true-axis tracking error vs the GT kinematics (synthetic only).
    errs_true_axis_mrad = _true_axis_error_mrad(
        kinematic, hg, test_motor_pos, test_rays, test_active_mask, bpd,
        nominal_snapshot, pert_tensors, device,
    )

    _true_axis_msg = (
        ""
        if errs_true_axis_mrad is None else
        f"  |  true-axis mean={errs_true_axis_mrad.mean():.4f} "
        f"median={float(np.median(errs_true_axis_mrad)):.4f} mrad"
    )
    log.info(
        f"Eval [{label}]: "
        f"centroid mean={errs_centroid_mrad.mean():.4f} median={float(np.median(errs_centroid_mrad)):.4f} mrad  |  "
        f"direction mean={errs_direction_mrad.mean():.4f} median={float(np.median(errs_direction_mrad)):.4f} mrad"
        + _true_axis_msg
    )
    return {
        "label":               label,
        "flux":                pred_flux.cpu(),
        "errs_mrad":           errs_centroid_mrad,   # legacy alias (= centroid)
        "errs_centroid_mrad":  errs_centroid_mrad,
        "errs_direction_mrad": errs_direction_mrad,
        "errs_true_axis_mrad": errs_true_axis_mrad,
        "errs_m":              errs_m,
    }


# ---------------------------------------------------------------------------
# Helpers: optimizer setup (replicates notebook Cell 17)
# ---------------------------------------------------------------------------

def _setup_kinematic_for_training(kinematic, device: torch.device, cfg=None):
    """
    Enable gradients, register gradient hooks, initialise _base_position_deviation.
    Returns snapshots of initial values used for deviation-bound clamping.
    """
    for attr in ("_initial_actuator_angle", "_initial_actuator_offset",
                 "_initial_translation", "_base_position_deviation"):
        if hasattr(kinematic, attr):
            delattr(kinematic, attr)

    kinematic.translation_deviation_parameters.requires_grad_(True)
    kinematic.rotation_deviation_parameters.requires_grad_(True)
    kinematic.actuators.optimizable_parameters.requires_grad_(True)
    kinematic.actuators.non_optimizable_parameters.requires_grad_(True)

    # b_i (initial_stroke_length) is frozen by default (Wortberg 2025). When
    # OPTIMIZE_ACTUATOR_STROKE is set, it receives gradients like a_i and is
    # clamped to ±_BOUND_ACTUATOR_STROKE_TRAIN_M in _apply_bounds.
    _opt_stroke = bool(getattr(cfg, "OPTIMIZE_ACTUATOR_STROKE", False)) if cfg is not None else False

    def _freeze_stroke(grad):
        if _opt_stroke:
            return grad
        mask = torch.ones_like(grad)
        mask[:, indices.actuator_initial_stroke_length, :] = 0.0
        return grad * mask

    # The actuators' non_optimizable_parameters tensor holds a mix of continuous
    # linkage geometry (offset c_i, pivot radius r_i, increment) and pure IDs /
    # limits (type, clockwise flag, min/max motor positions — used by the inverse
    # for branch selection). Only the enabled continuous entries get gradients;
    # the IDs/limits NEVER do.
    _opt_offset = bool(getattr(cfg, "OPTIMIZE_ACTUATOR_OFFSET", False)) if cfg is not None else False
    _opt_pivot = bool(getattr(cfg, "OPTIMIZE_PIVOT_RADIUS", False)) if cfg is not None else False

    def _non_opt_grad(grad):
        mask = torch.zeros_like(grad)
        if _opt_offset:
            mask[:, indices.actuator_offset, :] = 1.0
        if _opt_pivot:
            mask[:, indices.actuator_pivot_radius, :] = 1.0
        return grad * mask

    kinematic.actuators.optimizable_parameters.register_hook(_freeze_stroke)
    kinematic.actuators.non_optimizable_parameters.register_hook(_non_opt_grad)
    log.info(f"Actuator offset c_i optimized: {_opt_offset}")
    log.info(f"Actuator stroke b_i optimized: {_opt_stroke}")
    log.info(f"Pivot radius r_i optimized: {_opt_pivot}")

    kinematic._base_position_deviation = torch.zeros(
        kinematic.rotation_deviation_parameters.shape[0], 3,
        device=device, requires_grad=True,
    )

    init_translation = kinematic.translation_deviation_parameters.detach().clone()
    init_angle  = kinematic.actuators.optimizable_parameters[
        :, indices.actuator_initial_angle, :
    ].detach().clone()
    init_offset = kinematic.actuators.non_optimizable_parameters[
        :, indices.actuator_offset, :
    ].detach().clone()
    init_stroke = kinematic.actuators.optimizable_parameters[
        :, indices.actuator_initial_stroke_length, :
    ].detach().clone()
    init_pivot = kinematic.actuators.non_optimizable_parameters[
        :, indices.actuator_pivot_radius, :
    ].detach().clone()

    return init_angle, init_offset, init_translation, init_stroke, init_pivot


def _actuator_lr(cfg):
    """LR for the actuator optimizable_parameters group (holds a_i and b_i).
    When b_i is unfrozen it must travel a re-referencing-scale distance (tens of
    mm); since an Adam step is ≈ lr, the base LR (~0.1 mm/step) can't reach it in
    100 epochs, so scale this group up. Only affects OPTIMIZE_ACTUATOR_STROKE runs;
    a_i is tightly bound-clamped each step so the higher LR is harmless for it."""
    mult = getattr(cfg, "ACTUATOR_STROKE_LR_MULT", 1.0) if getattr(cfg, "OPTIMIZE_ACTUATOR_STROKE", False) else 1.0
    return cfg.BASE_LR * mult


def _build_s1_optimizer(kinematic, cfg):
    # After a geometric seed the orientation only needs a short refine, but the
    # rotation group must still travel tens of mrad — BASE_LR (1e-4) is too slow
    # for that. Use the dedicated S1_ORIENTATION_LR when geometric init is on.
    _geom = getattr(cfg, "GEOMETRIC_INIT", False)
    _rot_lr = getattr(cfg, "S1_ORIENTATION_LR", cfg.BASE_LR) if _geom else cfg.BASE_LR
    # Mathias's free set with geometric init: orientation + phi_0 + stroke only;
    # freeze translation / base / offset / pivot (LR 0) so they can't shift the
    # ray-traced landing without improving pointing.
    _orient_only = _geom and getattr(cfg, "GEOMETRIC_INIT_ORIENTATION_ONLY", False)
    _transl_lr = 0.0 if _orient_only else cfg.BASE_LR * 5.0
    _base_lr   = 0.0 if _orient_only else cfg.BASE_LR * 5.0
    _nonopt_lr = 0.0 if _orient_only else cfg.BASE_LR
    opt = torch.optim.Adam(
        [
            {"params": kinematic.translation_deviation_parameters,     "lr": _transl_lr},
            {"params": kinematic.rotation_deviation_parameters,        "lr": _rot_lr},
            {"params": kinematic.actuators.optimizable_parameters,     "lr": _actuator_lr(cfg)},
            {"params": kinematic.actuators.non_optimizable_parameters, "lr": _nonopt_lr},
            {"params": kinematic._base_position_deviation,             "lr": _base_lr},
        ],
        lr=cfg.BASE_LR,
    )
    # STAGE1_PLATEAU_FACTOR >= 1.0 disables the decay. PyTorch requires factor < 1,
    # so "disabled" is expressed as infinite patience (same scheduler class, so the
    # metric-based .step() call in the loop stays valid).
    _s1_factor = getattr(cfg, "STAGE1_PLATEAU_FACTOR", 0.5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min",
        factor=_s1_factor if _s1_factor < 1.0 else 0.5,
        patience=getattr(cfg, "STAGE1_PLATEAU_PATIENCE", 5) if _s1_factor < 1.0 else 10**9,
        threshold=getattr(cfg, "STAGE1_PLATEAU_THRESHOLD", 1e-4), cooldown=3, min_lr=1e-8,
    )
    return opt, sched


def _build_s2_optimizer(kinematic, cfg):
    kinematic._base_position_deviation = (
        kinematic._base_position_deviation.detach().requires_grad_(True)
    )
    # STAGE2_PARAM_SET selects which parameters Stage 2 may move:
    #   "all"              — every group (DEFAULT, historical). Stage 2 is then the
    #                        ONLY place translation / base position / offset / pivot
    #                        are ever trained, since the geometric-init Stage 1
    #                        pins them at lr=0.
    #   "orientation_only" — the same frozen set Stage 1 uses (orientation + a/b),
    #                        so Stage 2 refines pointing on the ray-traced objective
    #                        without the extra landing DOFs that can drift the
    #                        direction metric.
    #   "no_position"      — everything except the 9 translations and the base
    #                        position, which stay at their nominal values (a fixed
    #                        model error when the truth has them perturbed).
    _param_set = getattr(cfg, "STAGE2_PARAM_SET", "all")
    if _param_set not in ("all", "orientation_only", "no_position"):
        raise ValueError(f"Unknown STAGE2_PARAM_SET {_param_set!r}")
    _orient_only = _param_set == "orientation_only"
    _no_position = _orient_only or _param_set == "no_position"
    _transl_lr = 0.0 if _no_position else cfg.BASE_LR * 5.0
    _base_lr   = 0.0 if _no_position else cfg.BASE_LR * 5.0
    _nonopt_lr = 0.0 if _orient_only else cfg.BASE_LR
    opt = torch.optim.Adam(
        [
            {"params": kinematic.translation_deviation_parameters,     "lr": _transl_lr},
            {"params": kinematic.rotation_deviation_parameters,        "lr": cfg.BASE_LR},
            {"params": kinematic.actuators.optimizable_parameters,     "lr": _actuator_lr(cfg)},
            {"params": kinematic.actuators.non_optimizable_parameters, "lr": _nonopt_lr},
            {"params": kinematic._base_position_deviation,             "lr": _base_lr},
        ],
        lr=cfg.BASE_LR,
    )
    if getattr(cfg, "STAGE2_SCHEDULE", "plateau") == "cosine":
        # Fixed cosine decay over STAGE2_EPOCHS from each group's own LR down to
        # STAGE2_COSINE_MIN_FACTOR x that LR; independent of the (noisy) val loss.
        _n = max(int(getattr(cfg, "STAGE2_COSINE_EPOCHS", None) or cfg.STAGE2_EPOCHS), 1)
        _fmin = float(getattr(cfg, "STAGE2_COSINE_MIN_FACTOR", 0.1))
        return opt, torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: _fmin + (1.0 - _fmin) * 0.5 * (1.0 + math.cos(math.pi * min(e, _n) / _n)))
    _s2_factor = getattr(cfg, "STAGE2_PLATEAU_FACTOR", 0.5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min",
        factor=_s2_factor if _s2_factor < 1.0 else 0.5,
        patience=getattr(cfg, "STAGE2_PLATEAU_PATIENCE", 10) if _s2_factor < 1.0 else 10**9,
        threshold=getattr(cfg, "STAGE2_PLATEAU_THRESHOLD", 1e-4), cooldown=5, min_lr=1e-8,
    )
    return opt, sched


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def run(
    heliostat_id: str,
    dataset_dir: pathlib.Path | str,
    output_dir: pathlib.Path | str,
    cfg,
    device: torch.device,
    train_size: int | None = None,
    sampling_seed: int = 42,
    skip_stage2: bool = False,
    skip_stage1: bool = False,
    stage1_checkpoint: pathlib.Path | str | None = None,
    scenario_path: pathlib.Path | str | None = None,
    blocking: bool = False,
    blocking_fixed_tilt: tuple[list[str], float] | None = None,
    blocking_random_mix: tuple[list[str], int] | None = None,
    sunshape_std_mrad: float | None = None,
    exclude_train_sample_index: int | None = None,
) -> dict:
    """
    Run the two-stage training pipeline and save all outputs.

    Parameters
    ----------
    heliostat_id  : heliostat to reconstruct
    dataset_dir   : root of the generated dataset (contains train/val/test/{id}/)
    output_dir    : where to write results, plots, histories
    cfg           : config module (or SimpleNamespace) with all hyperparameters
    device        : torch device
    stage1_checkpoint : path to a ``stage1_checkpoint.pt`` from a previous run.
        Loads the post-Stage-1 kinematic parameters and skips geometric init +
        Stage 1 entirely, so different Stage-2 setups can be compared without
        re-running Stage 1. The data split/config must match the original run.
    scenario_path : explicit scenario file (overrides cfg.SCENARIO_PATH_TEMPLATE).
        Used to train one heliostat of a multi-heliostat neighbourhood scenario;
        the studied row is resolved via hg.names and all other rows stay passive.
    blocking      : blocking-aware Stage 2 / evaluation (Experiment S). Neighbour
        surfaces (aimed at each sample's own target) are injected into the ray
        tracer per sample and every trace goes through the exact blocking filter.
        Forces MINI_BATCH_SIZE = 1 (ARTIST blocking assumes one active instance
        per heliostat row). ARTIST itself is never modified. Set
        ``cfg.BLOCKER_TARGET_NAME`` (Experiment F) to aim the passive blockers
        at one fixed target instead of each sample's own target.
    blocking_fixed_tilt : (blocker_names, tilt) -- when ``blocking=True``, hold
        these group members at the FIXED vertical(0)->horizontal(1) tilt used
        by generate_occlusion_dataset.py, instead of "aimed normally at the
        target" (the field's natural blocking). Required for a blocking-aware
        run to reproduce the exact occlusion geometry a controlled dataset was
        generated with; without it, "blocking on" would model a different
        (weaker/differently-shaped) occlusion than what's actually baked into
        the training targets. Ignored when ``blocking=False``.
    blocking_random_mix : (blocker_names, seed) -- when ``blocking=True``, for
        each of these group members independently and reproducibly (hashed
        per real sample) choose EITHER horizontal (no blocking from that row)
        OR whatever the target-aim logic already computed (natural target, or
        ``cfg.BLOCKER_TARGET_NAME`` if set) -- a hedge between two named
        hypotheses about a real neighbour's actual pose, for real-data runs
        with no recorded ground truth for it. Mutually exclusive per-row with
        ``blocking_fixed_tilt``. Ignored when ``blocking=False``.

    Returns
    -------
    dict with keys "pre", "after_s1", "after_s2" (each holding mrad metrics)
    """
    dataset_dir = pathlib.Path(dataset_dir)
    output_dir  = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()

    # ------------------------------------------------------------------ #
    # 0. Formulation — centre-free, using only the real observables        #
    #    (motors m_c, centroid c_gt). Stage 1 aims at c_gt; Stage 2 and     #
    #    eval orient from m_c. The receiver centre is never used as an aim   #
    #    point. See CALIBRATION_FORMULATION.md.                             #
    # ------------------------------------------------------------------ #
    log.info("Centre-free formulation: Stage 1 aims at c_gt, Stage 2/eval orient from m_c.")

    # ------------------------------------------------------------------ #
    # 1. Load scenario                                                     #
    # ------------------------------------------------------------------ #
    scenario, hg, hel_dist_m, hel_idx = _load_scenario(
        heliostat_id, cfg, device, scenario_path=scenario_path
    )
    if sunshape_std_mrad is not None:
        from artist.scene.sun import Sun
        old_sun = scenario.light_sources.light_source_list[0]
        old_cov = old_sun.distribution_parameters.get("covariance")
        new_cov = (sunshape_std_mrad / 1000.0) ** 2
        scenario.light_sources.light_source_list[0] = Sun(
            number_of_rays=old_sun.number_of_rays,
            distribution_parameters={"distribution_type": "normal", "mean": 0.0, "covariance": new_cov},
            device=device,
        )
        log.info(
            f"Sunshape override: covariance {old_cov} -> {new_cov} "
            f"(std {(old_cov ** 0.5 * 1000) if old_cov else float('nan'):.3f} -> {sunshape_std_mrad:.3f} mrad)"
        )
    # Optional per-sample sun width (cfg.PER_SAMPLE_SUN_MRAD: {sample_key(sun direction): std mrad}).
    # Samples not in the table (e.g. the clean val/test photos) use sunshape_std_mrad.
    _per_sample_sun = getattr(cfg, "PER_SAMPLE_SUN_MRAD", None)
    if _per_sample_sun:
        from artist_extensions.per_sample_sun import PerSampleSun
        from blocking_study.blocking_utils import sample_key as _sun_key
        _old = scenario.light_sources.light_source_list[0]
        _default_sun = float(sunshape_std_mrad if sunshape_std_mrad is not None
                             else _old.distribution_parameters["covariance"] ** 0.5 * 1000)
        scenario.light_sources.light_source_list[0] = PerSampleSun(
            number_of_rays=_old.number_of_rays, default_std_mrad=_default_sun, device=device)
        # every other forward pass (validation, test, plots) looks its widths up itself
        scenario.light_sources.light_source_list[0].table = _per_sample_sun
        log.info(f"Per-sample sun: {len(_per_sample_sun)} samples with their own width, default {_default_sun:.3f} mrad")

    def _set_sun_rows(rays: torch.Tensor) -> None:
        """Before building a ray tracer: one sun width per mini-batch row (no-op without the table)."""
        if _per_sample_sun:
            keys = [_sun_key(rays[i]) for i in range(rays.shape[0])]
            scenario.light_sources.light_source_list[0].set_row_widths(
                [_per_sample_sun.get(k, _default_sun) for k in keys])
            _sun_matched.update(k for k in keys if k in _per_sample_sun)
            _sun_seen.update(keys)

    _sun_matched: set[str] = set()
    _sun_seen: set[str] = set()

    kinematic = hg.kinematics
    n_hel = hg.number_of_heliostats
    _fixed_tilt_rows, _fixed_tilt = None, None  # overwritten below iff blocking=True
    _random_mix_rows, _random_mix_seed = None, 0  # overwritten below iff blocking=True

    # Blocking-aware mode (Experiment S): per-sample neighbour surfaces are
    # injected into the ray tracer; ARTIST's blocking assumes one active
    # instance per heliostat row, so the mini-batch collapses to one sample.
    if blocking:
        if n_hel == 1:
            raise ValueError(
                "blocking=True requires a multi-heliostat neighbourhood scenario "
                "(pass scenario_path=.../scenarios/neighbourhoods/<ID>/scenario.h5)."
            )
        if getattr(cfg, "MINI_BATCH_SIZE", 1) != 1:
            log.info(
                f"Blocking enabled: forcing MINI_BATCH_SIZE 1 "
                f"(was {cfg.MINI_BATCH_SIZE}) — one active instance per row."
            )
            cfg.MINI_BATCH_SIZE = 1
        from blocking_study.blocking_utils import (
            aimed_neighbour_surfaces,
            exact_blocking,
            forward_pass_blocking,
        )
        log.info(f"Blocking-aware training: neighbours aimed at each sample's own "
                 f"target, exact blocking filter, {n_hel - 1} passive neighbour(s)")
        _bt_override = _blocker_target_override(cfg, scenario)
        if blocking_fixed_tilt is not None:
            _fixed_tilt_names, _fixed_tilt = blocking_fixed_tilt
            _fixed_tilt_rows = [hg.names.index(n) for n in _fixed_tilt_names]
            log.info(
                f"Fixed-tilt occlusion: rows {_fixed_tilt_rows} ({_fixed_tilt_names}) "
                f"held at tilt={_fixed_tilt:.2f} (0=vertical/max block, 1=horizontal/none), "
                f"reproducing the dataset's own generation geometry"
            )
        if _bt_override is not None:
            log.info(
                f"Experiment F: blockers aimed at fixed target "
                f"'{cfg.BLOCKER_TARGET_NAME}' (index {_bt_override}) instead of "
                f"each sample's own target"
            )
        if blocking_random_mix is not None:
            _mix_names, _random_mix_seed = blocking_random_mix
            _random_mix_rows = [hg.names.index(n) for n in _mix_names]
            log.info(
                f"Random-mix occlusion: rows {_random_mix_rows} ({_mix_names}) randomly "
                f"horizontal or aimed-per-existing-target, seed={_random_mix_seed}"
            )

    # ------------------------------------------------------------------ #
    # 2. Load data                                                         #
    # ------------------------------------------------------------------ #
    _data_mode = getattr(cfg, "DATA_MODE", "synthetic")
    _fixed_split_requested = getattr(cfg, "USE_FIXED_SPLIT", False)
    use_fixed_split = _data_mode == "real" and _fixed_split_requested
    use_fixed_split_synthetic = _data_mode != "real" and _fixed_split_requested

    if use_fixed_split:
        # Honor the benchmark CSV's own train/validation/test assignment verbatim —
        # no pooling, no DatasetSplitter re-split. See _load_fixed_split_real().
        log.info("Data mode: real (PAINT benchmark, FIXED split — no re-pooling)")
        train_data, val_data, test_data, _fixed_pool_rays = _load_fixed_split_real(
            heliostat_id, cfg, hg, scenario, device, hel_idx=hel_idx, n_hel=n_hel
        )
        pert_tensors = None
    elif use_fixed_split_synthetic:
        # Same idea, but the dataset itself (not the real PAINT benchmark) already
        # carries the fixed split -- e.g. generate_occlusion_dataset.py pools real
        # sun positions from a fixed 50/20/20 CSV. See _load_fixed_split_synthetic().
        log.info(f"Data mode: {_data_mode} (synthetic dataset, FIXED split — no re-pooling)")
        train_data, val_data, test_data, _fixed_pool_rays = _load_fixed_split_synthetic(
            heliostat_id, dataset_dir, cfg, hg, scenario, device, hel_idx=hel_idx, n_hel=n_hel
        )
        pert_tensors = _load_perturbations(dataset_dir, heliostat_id, device)
    elif _data_mode == "real":
        log.info("Data mode: real (PAINT benchmark)")
        train_data = _load_split_real(heliostat_id, cfg, "train",      hg, scenario, device)
        val_data   = _load_split_real(heliostat_id, cfg, "validation", hg, scenario, device)
        test_data  = _load_split_real(heliostat_id, cfg, "test",       hg, scenario, device)
        pert_tensors = None
    else:
        log.info(f"Data mode: {_data_mode} (synthetic dataset)")
        train_data = _load_split(heliostat_id, dataset_dir, "train", hg, scenario, device)
        val_data   = _load_split(heliostat_id, dataset_dir, "val",   hg, scenario, device)
        test_data  = _load_split(heliostat_id, dataset_dir, "test",  hg, scenario, device)
        pert_tensors = _load_perturbations(dataset_dir, heliostat_id, device)

    _t_data_loaded = time.time()
    # Nominal parameter values, captured BEFORE any fitting touches them. Together
    # with pert_tensors they reconstruct the ground-truth kinematics the synthetic
    # dataset was generated from, which is what the true-axis metric compares
    # against (see _true_axis_error_mrad).
    nominal_snapshot = _snapshot_kinematic(kinematic) if pert_tensors is not None else None

    # Ground-truth images get the SAME preprocessing as the predicted ones, so a smoothing
    # filter cannot bias the comparison: it changes how much ray noise each loss sees, not where
    # its optimum sits. Controlled by cfg.PREDICTED_FLUX_{BLUR_SIGMA,DENOISE_ROUNDS}; both default
    # to a no-op, so historical runs are unchanged.
    _gt_sigma = float(getattr(cfg, "PREDICTED_FLUX_BLUR_SIGMA", 0.0))
    _gt_rounds = int(getattr(cfg, "PREDICTED_FLUX_DENOISE_ROUNDS", 0))
    if _gt_sigma > 0 or _gt_rounds > 0:
        log.info(f"Ground-truth flux preprocessing: {_gt_rounds} denoise rounds, blur sigma {_gt_sigma}")

        _cen_from_proc = bool(getattr(cfg, "CENTROID_TARGET_FROM_PREPROCESSED", False))
        if _cen_from_proc:
            log.info("Centroid target c_gt recomputed from the PREPROCESSED measured image")

        def _com_enu(flux, target_mask):
            return bitmap_coordinates_to_target_coordinates(
                bitmap_coordinates=get_center_of_mass(bitmaps=flux, device=device),
                bitmap_resolution=torch.tensor(list(flux.shape[-2:]), device=device),
                solar_tower=scenario.solar_tower, target_area_indices=target_mask,
                device=device)

        def _preproc_gt(data):
            if data is None:
                return None
            flux, *rest = data
            proc = preprocess_predicted_flux(flux, _gt_sigma, _gt_rounds)
            if _cen_from_proc:
                # c_gt must come from the same measurement operator as the prediction it is
                # compared with (the predicted centroid is taken on the preprocessed render).
                # Guard: the raw image's centre of mass must reproduce the stored centroid,
                # otherwise the recomputation would silently use another convention. They differ
                # by ~0.5 cm (max ~1.1 cm on AA30) because the stored centroid was taken on the
                # float render and the image is an 8-bit PNG; a convention error (flipped axis,
                # wrong target) is tens of cm, hence the 3 cm threshold.
                centroids, target_mask = rest[0], rest[4]
                raw = _com_enu(flux, target_mask)
                dev_cm = float((raw[:, :3] - centroids[:, :3]).norm(dim=-1).max()) * 100
                if dev_cm > 3.0:
                    raise RuntimeError(
                        f"raw-image centre of mass is {dev_cm:.2f} cm from the stored centroid; "
                        "refusing to redefine c_gt (CENTROID_TARGET_FROM_PREPROCESSED)")
                new = centroids.clone()
                new[:, :3] = _com_enu(proc, target_mask)[:, :3]
                shift_cm = (new[:, :3] - centroids[:, :3]).norm(dim=-1) * 100
                log.info(f"  c_gt from preprocessed images: raw check {dev_cm:.3f} cm, shift "
                         f"median {float(shift_cm.median()):.2f} / max {float(shift_cm.max()):.2f} cm")
                rest[0] = new
            return (proc, *rest)

        train_data = _preproc_gt(train_data)
        val_data = _preproc_gt(val_data)
        test_data = _preproc_gt(test_data)

    if train_data is None:
        raise RuntimeError(
            f"No training data found for {heliostat_id} "
            f"({'PAINT benchmark' if _data_mode == 'real' else dataset_dir})"
        )
    if test_data is None and val_data is None:
        log.info(
            f"  No val/test splits found for {heliostat_id} — "
            "pooling from train only; DatasetSplitter will create val and test."
        )

    # ------------------------------------------------------------------ #
    # 3. Pool all splits, re-split with DatasetSplitter (skipped entirely  #
    #    when the benchmark's own fixed split is being honored)            #
    # ------------------------------------------------------------------ #
    if train_size is None:
        train_size = getattr(cfg, "SPLITTER_TRAIN_SIZE", 100)

    if use_fixed_split or use_fixed_split_synthetic:
        full_train_rays = _fixed_pool_rays
    else:
        swap = getattr(cfg, "SWAP_VAL_TEST", True)
        (train_data, val_data, test_data, full_train_rays) = _pool_and_split(
            heliostat_id, train_data, val_data, test_data,
            train_size, cfg, device, swap_val_test=swap,
            hel_idx=hel_idx, n_hel=n_hel,
        )
    (train_flux, train_centroids, train_rays,
     train_motor_pos, train_active_mask, train_target_mask) = train_data
    (val_flux, val_centroids, val_rays,
     val_motor_pos, val_active_mask, val_target_mask) = val_data
    (test_flux, test_centroids, test_rays,
     test_motor_pos, test_active_mask, test_target_mask) = test_data

    # Optional single-sample exclusion from the TRAINING set only (val/test are
    # untouched). Used by loo_sample_consistency_check.py's Stage B: refit the
    # standard joint pipeline with one suspect training sample removed, to see
    # whether it was dragging the fit down for everyone else. Purely an index
    # slice — active_mask is rebuilt via _one_hot_active with the reduced count
    # since it is a per-heliostat-group COUNT, not a per-sample flag.
    if exclude_train_sample_index is not None:
        _n_before = train_flux.shape[0]
        _keep = torch.ones(_n_before, dtype=torch.bool, device=train_flux.device)
        _keep[exclude_train_sample_index] = False
        train_flux = train_flux[_keep]
        train_centroids = train_centroids[_keep]
        train_rays = train_rays[_keep]
        train_motor_pos = train_motor_pos[_keep]
        train_target_mask = train_target_mask[_keep]
        train_active_mask = _one_hot_active(hel_idx, int(_keep.sum().item()), n_hel, device)
        log.info(
            f"exclude_train_sample_index={exclude_train_sample_index}: "
            f"train {_n_before} -> {train_flux.shape[0]} samples"
        )

    # Optional per-axis motor-encoder-offset correction (real-data calibration).
    # cfg.MOTOR_OFFSET_STEPS = [axis1, axis2] in motor steps; subtracted from every
    # recorded motor position to remove a systematic encoder-zero bias. No-op if unset.
    #
    # cfg.AUTO_MOTOR_OFFSET = True estimates that offset from the TRAINING split:
    # per axis, median of (m_gt − inverse(c_gt)) under the nominal (uncorrected)
    # kinematics. A constant discrepancy here is an encoder-zero / reference error
    # (e.g. re-referenced encoder not reflected in the heliostat properties) that
    # lies far outside the deviation-parameter bounds and is otherwise untrainable.
    # Requires the deviation-aware inverse (ARTIST #214).
    # AUTO_MOTOR_OFFSET_MODE selects the shape of the correction:
    #   "constant" — one offset per axis in STEPS (encoder-zero / b_i-type fault)
    #   "angle"    — one offset per axis in JOINT ANGLE (home-angle / a_i-type
    #                fault); the equivalent step correction varies with motor
    #                position via ds/dα from the actuator linkage geometry, so it
    #                is applied per sample: m −= Δα · (ds/dα)(m) · increment.
    def _steps_per_rad(kin, m):
        """[N,2] motor positions → [N,2] motor steps per radian of joint angle."""
        nop = kin.actuators.non_optimizable_parameters
        op = kin.actuators.optimizable_parameters
        inc = nop[0, indices.actuator_increment]
        c = nop[0, indices.actuator_offset]
        r = nop[0, indices.actuator_pivot_radius]
        b = op[0, indices.actuator_initial_stroke_length]
        s = b + m / inc
        u = ((c**2 + r**2 - s**2) / (2 * c * r)).clamp(-1 + 1e-9, 1 - 1e-9)
        return (c * r * torch.sqrt(1 - u**2) / s) * inc

    _offset_mode = getattr(cfg, "AUTO_MOTOR_OFFSET_MODE", "constant")
    _motor_offset = getattr(cfg, "MOTOR_OFFSET_STEPS", None)
    _angle_offset = None
    if _motor_offset is None and getattr(cfg, "AUTO_MOTOR_OFFSET", False):
        with torch.no_grad():
            hg.activate_heliostats(active_heliostats_mask=train_active_mask, device=device)
            _aim = train_centroids.clone()
            _aim[:, 3] = 1.0
            kinematic.incident_ray_directions_to_orientations(
                incident_ray_directions=train_rays, aim_points=_aim, device=device,
            )
            _m_needed = kinematic.active_motor_positions.detach()
            _d = train_motor_pos - _m_needed
            if _offset_mode == "angle":
                _x = _steps_per_rad(kinematic, train_motor_pos)
                _angle_offset = ((_d * _x).sum(dim=0) / (_x * _x).sum(dim=0))
                log.info(
                    f"AUTO_MOTOR_OFFSET (angle mode): Δα estimated from "
                    f"{train_motor_pos.shape[0]} train sample(s): "
                    f"{[round(v * 1000, 2) for v in _angle_offset.cpu().tolist()]} mrad"
                )
            else:
                _motor_offset = _d.median(dim=0).values.cpu().tolist()
                log.info(
                    f"AUTO_MOTOR_OFFSET: estimated from {train_motor_pos.shape[0]} train "
                    f"sample(s): {[round(v, 1) for v in _motor_offset]} steps"
                )
    if _angle_offset is not None:
        with torch.no_grad():
            train_motor_pos = train_motor_pos - _angle_offset * _steps_per_rad(kinematic, train_motor_pos)
            if val_motor_pos is not None:
                val_motor_pos = val_motor_pos - _angle_offset * _steps_per_rad(kinematic, val_motor_pos)
            if test_motor_pos is not None:
                test_motor_pos = test_motor_pos - _angle_offset * _steps_per_rad(kinematic, test_motor_pos)
        log.info(f"Applied angle-mode motor correction: Δα = "
                 f"{[round(v * 1000, 2) for v in _angle_offset.cpu().tolist()]} mrad")
    elif _motor_offset is not None:
        _mo = torch.tensor(_motor_offset, device=device, dtype=train_motor_pos.dtype)
        train_motor_pos = train_motor_pos - _mo
        if val_motor_pos is not None:
            val_motor_pos = val_motor_pos - _mo
        if test_motor_pos is not None:
            test_motor_pos = test_motor_pos - _mo
        log.info(f"Applied motor-offset correction (steps): {list(_motor_offset)}")

    N_TRAIN = train_flux.shape[0]
    N_VAL   = val_flux.shape[0] if val_flux is not None else 0
    N_TEST  = test_flux.shape[0]
    log.info(f"Final counts: train={N_TRAIN}  val={N_VAL}  test={N_TEST}")

    # ------------------------------------------------------------------ #
    # 4. Pre-training evaluation                                           #
    # ------------------------------------------------------------------ #
    pre_eval = _eval_test(
        scenario, hg,
        test_rays, test_active_mask, test_target_mask, test_centroids, test_motor_pos,
        hel_dist_m, cfg, device, "Pre-training", hel_idx=hel_idx, blocking=blocking,
        fixed_tilt_rows=_fixed_tilt_rows, fixed_tilt=_fixed_tilt,
        nominal_snapshot=nominal_snapshot, pert_tensors=pert_tensors,
    )
    if getattr(cfg, "EVAL_ONLY", False):  # uncalibrated model only: no fitting at all
        return {"heliostat_id": heliostat_id, "n_test": N_TEST, "pre_training": _mrad_stats(pre_eval)}

    # ------------------------------------------------------------------ #
    # 5. Optimizer setup (replicates notebook Cell 17)                    #
    # ------------------------------------------------------------------ #
    init_angle, init_offset, init_translation, init_stroke, init_pivot = \
        _setup_kinematic_for_training(kinematic, device, cfg)
    _opt_stroke = bool(getattr(cfg, "OPTIMIZE_ACTUATOR_STROKE", False))
    _opt_pivot = bool(getattr(cfg, "OPTIMIZE_PIVOT_RADIUS", False))

    # Training bounds (full-parameter regime); fall back to the legacy generation
    # constants when the TRAIN_* values are absent from an older config.
    _b_rot    = getattr(cfg, "_BOUND_ROTATION_TRAIN_RAD", cfg._BOUND_ROTATION_RAD)
    _b_angle  = getattr(cfg, "_BOUND_ACTUATOR_ANGLE_TRAIN_RAD", cfg._BOUND_ACTUATOR_ANGLE_RAD)
    _b_coff   = getattr(cfg, "_BOUND_ACTUATOR_OFFSET_TRAIN_M", cfg._BOUND_ACTUATOR_OFFSET_M)
    _b_pivot  = getattr(cfg, "_BOUND_PIVOT_RADIUS_TRAIN_M", 0.02)
    _b_transl = getattr(cfg, "_BOUND_TRANSLATION_TRAIN_M", cfg._BOUND_TRANSLATION_M)
    _b_basep  = getattr(cfg, "_BOUND_BASE_POSITION_TRAIN_M", cfg._BOUND_BASE_POSITION_M)

    def _apply_bounds():
        kinematic.translation_deviation_parameters.data.clamp_(
            init_translation - _b_transl,
            init_translation + _b_transl,
        )
        kinematic.rotation_deviation_parameters.data.clamp_(-_b_rot, _b_rot)
        kinematic.actuators.optimizable_parameters.data[
            :, indices.actuator_initial_angle, :
        ].clamp_(
            init_angle - _b_angle,
            init_angle + _b_angle,
        )
        kinematic.actuators.non_optimizable_parameters.data[
            :, indices.actuator_offset, :
        ].clamp_(
            init_offset - _b_coff,
            init_offset + _b_coff,
        )
        if _opt_stroke:
            kinematic.actuators.optimizable_parameters.data[
                :, indices.actuator_initial_stroke_length, :
            ].clamp_(
                init_stroke - cfg._BOUND_ACTUATOR_STROKE_TRAIN_M,
                init_stroke + cfg._BOUND_ACTUATOR_STROKE_TRAIN_M,
            )
        if _opt_pivot:
            kinematic.actuators.non_optimizable_parameters.data[
                :, indices.actuator_pivot_radius, :
            ].clamp_(
                init_pivot - _b_pivot,
                init_pivot + _b_pivot,
            )
        if hasattr(kinematic, "_base_position_deviation"):
            kinematic._base_position_deviation.data.clamp_(-_b_basep, _b_basep)

    def _all_params():
        p = [
            kinematic.translation_deviation_parameters,
            kinematic.rotation_deviation_parameters,
            kinematic.actuators.optimizable_parameters,
            kinematic.actuators.non_optimizable_parameters,
        ]
        if hasattr(kinematic, "_base_position_deviation"):
            p.append(kinematic._base_position_deviation)
        return p

    def _current_base_pos() -> torch.Tensor:
        if hasattr(kinematic, "_base_position_deviation"):
            return kinematic._base_position_deviation.detach()
        return torch.zeros(1, 3, device=device)

    # Geometric initialization (before the Stage-1 refine): closed-form Kabsch seed
    # of the orientation params. Only for the forward-aim objective; skipped when
    # Stage 1 is skipped or disabled in config.
    if (getattr(cfg, "GEOMETRIC_INIT", False)
            and getattr(cfg, "STAGE1_LOSS", "forward_aim") == "forward_aim"
            and not skip_stage1
            and stage1_checkpoint is None):
        _geometric_init(
            kinematic, hg, train_motor_pos, train_rays, train_centroids,
            train_active_mask, _current_base_pos(), cfg, device,
        )
        _apply_bounds()
        if getattr(cfg, "SAVE_GEOMETRIC_INIT_CHECKPOINT", False):
            # The kinematics training actually starts from (same layout as stage1_checkpoint.pt),
            # for visualising the starting point; off by default.
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "heliostat_id": heliostat_id,
                    "translation": kinematic.translation_deviation_parameters.detach().cpu(),
                    "rotation":    kinematic.rotation_deviation_parameters.detach().cpu(),
                    "act_angle":   kinematic.actuators.optimizable_parameters.detach().cpu(),
                    "act_offset":  kinematic.actuators.non_optimizable_parameters.detach().cpu(),
                    "base_pos":    kinematic._base_position_deviation.detach().cpu(),
                },
                output_dir / "geometric_init_checkpoint.pt",
            )
            log.info(f"Geometric-init checkpoint saved: {output_dir / 'geometric_init_checkpoint.pt'}")

    optimizer_s1, scheduler_s1 = _build_s1_optimizer(kinematic, cfg)

    # ------------------------------------------------------------------ #
    # 7. Stage 1 — AlignmentLoss                                          #
    # ------------------------------------------------------------------ #
    _s1_loss_type = getattr(cfg, "STAGE1_LOSS", "motor_steps")
    # Forward-consistent objective (default): compares the forward normal at the
    # recorded motors m_c against the geometric desired normal (sun<->c_gt bisector).
    # Uses no inverse kinematics, so its minimum is at theta*. See
    # STAGE1_ALIGNMENT_LOSS_FINDINGS.md. All other branches use the inverse map and
    # are kept only for reproducing the (broken) motor-position formulation.
    _s1_forward = (_s1_loss_type == "forward_aim")

    # Robust reduction of the per-sample Stage-1 residuals (forward_aim only).
    # "l2" = the historical plain mean of the squared chord — least squares, so a
    # few bad calibration samples dominate. The robust modes cap or discard that
    # influence; they improve the MEDIAN pointing error at some cost to the mean
    # and the (tail-sensitive) centroid metric. See robust_reduce().
    _s1_reduction = getattr(cfg, "STAGE1_REDUCTION", "l2")
    _s1_huber_delta = getattr(cfg, "STAGE1_HUBER_DELTA", 3.0)
    _s1_trim_fraction = getattr(cfg, "STAGE1_TRIM_FRACTION", 0.25)

    def _s1_reduce(per_sample: torch.Tensor) -> torch.Tensor:
        return robust_reduce(
            per_sample, mode=_s1_reduction,
            delta_mrad=_s1_huber_delta, trim_fraction=_s1_trim_fraction,
        )

    if _s1_forward:
        _s1_fwd_fn = ForwardAimLoss()
        if _s1_reduction != "l2":
            _detail = (f"δ={_s1_huber_delta} mrad" if _s1_reduction in ("huber", "soft_l1")
                       else f"trim={_s1_trim_fraction:.0%}")
            log.info(f"Stage 1 reduction: {_s1_reduction} ({_detail}) "
                     f"— best-epoch selection follows the objective")
        _s1_loss_label, _s1_loss_units = "ForwardAimLoss", "chord²"
        log.info("Stage 1 loss: ForwardAimLoss [forward normal vs geometric desired normal]")
    elif _s1_loss_type == "normal_mrad":
        _s1_fn = NormalAlignmentLoss()
        def _s1_loss(pred_motor, meas_motor):
            return _s1_fn(pred_motor, meas_motor, kinematic, device)
        _s1_loss_label, _s1_loss_units = "NormalAlignmentLoss", "mrad"
        log.info("Stage 1 loss: NormalAlignmentLoss [mrad]")
    elif _s1_loss_type == "motor_mse":
        _s1_fn = AlignmentLoss()
        def _s1_loss(pred_motor, meas_motor):
            return _s1_fn(pred_motor, meas_motor, kinematic.actuators, device)
        _s1_loss_label, _s1_loss_units = "AlignmentLoss", "mrad"
        log.info("Stage 1 loss: AlignmentLoss [mrad]")
    else:
        # Increment-normalized motor-step loss: no actuator-angle conversion, so
        # no optimized parameter touches the comparison; m_c is a fixed target.
        _s1_fn = MotorStepLoss(normalize_by_increment=True)
        def _s1_loss(pred_motor, meas_motor):
            return _s1_fn(pred_motor, meas_motor, kinematic.actuators, device)
        _s1_loss_label, _s1_loss_units = "MotorStepLoss", "norm. stroke length"
        log.info("Stage 1 loss: MotorStepLoss [increment-normalized motor steps]")

    # Display-only mrad view of the Stage 1 objective: the geodesic angle between
    # the concentrator normals for m_pred vs m_c (beam-pointing error). Computed
    # under no_grad and never backpropagated, so it does not affect training nor
    # reintroduce the actuator model into the gradient path.
    _s1_mrad_fn = NormalAlignmentLoss()

    # Aim point fed to the inverse map align(theta, sun, aim) -> motors is always
    # the observed centroid c_gt (the point the recorded motors m_c truly produced).
    # See CALIBRATION_FORMULATION.md.
    log.info("Stage 1 aim point: centroid (c_gt)")

    stage1_history:          list[float] = []
    stage1_val_history:      list[float] = []
    stage1_mrad_history:     list[float] = []   # display-only normal error [mrad]
    stage1_mrad_val_history: list[float] = []
    stage1_lr_history:       list[float] = []   # representative LR per epoch
    stage1_lr_drop_epochs:   list[int]   = []   # epochs where ReduceLROnPlateau lowered the LR
    stage1_stopped_epoch = None   # set when early stopping ends a stage
    best_s1_epoch = None
    best_s2_epoch = None
    stage1_epoch_seconds: list[float] = []
    stage2_epoch_seconds: list[float] = []
    stage2_stopped_epoch = None
    best_s1_mrad   = float("inf")
    best_s1_params = None

    if stage1_checkpoint is not None:
        # Restart from a previous run's post-Stage-1 state: load the optimized
        # kinematic parameters and go straight to Stage 2.
        ckpt_path = pathlib.Path(stage1_checkpoint)
        ckpt = torch.load(ckpt_path, map_location=device)
        if ckpt.get("heliostat_id") not in (None, heliostat_id):
            raise ValueError(
                f"Stage-1 checkpoint {ckpt_path} belongs to heliostat "
                f"{ckpt.get('heliostat_id')!r}, not {heliostat_id!r}"
            )
        kinematic.translation_deviation_parameters.data.copy_(ckpt["translation"].to(device))
        kinematic.rotation_deviation_parameters.data.copy_(ckpt["rotation"].to(device))
        kinematic.actuators.optimizable_parameters.data.copy_(ckpt["act_angle"].to(device))
        kinematic.actuators.non_optimizable_parameters.data.copy_(ckpt["act_offset"].to(device))
        kinematic._base_position_deviation = (
            ckpt["base_pos"].clone().to(device).requires_grad_(True)
        )
        log.info(f"Loaded Stage-1 checkpoint {ckpt_path} — skipping Stage 1.")

        s1_eval = _eval_test(
            scenario, hg,
            test_rays, test_active_mask, test_target_mask, test_centroids, test_motor_pos,
            hel_dist_m, cfg, device, "After Stage 1", hel_idx=hel_idx, blocking=blocking,
            fixed_tilt_rows=_fixed_tilt_rows, fixed_tilt=_fixed_tilt,
            nominal_snapshot=nominal_snapshot, pert_tensors=pert_tensors,
        )
    elif skip_stage1:
        log.info("--skip-stage1 set — skipping Stage 1 (AlignmentLoss).")
        s1_eval = pre_eval
    else:
        log.info(f"Stage 1: {_s1_loss_label}  |  {cfg.STAGE1_EPOCHS} epochs  |  {N_TRAIN} samples/epoch")
        t_s1 = time.time()

        _es1_ref, _es1_epoch, stage1_stopped_epoch = float("inf"), 0, None
        for epoch in tqdm(range(1, cfg.STAGE1_EPOCHS + 1), desc="Stage 1"):
            _t_ep = time.time()
            # Record the LR in effect this epoch (group 0 is representative — the
            # ReduceLROnPlateau scales all groups by the same factor). A value below
            # the previous epoch's marks a scheduler-triggered LR reduction.
            # Track the ACTIVE learning rate (max across groups). Group 0 is the
            # translation group, which is frozen (lr=0) under orientation-only
            # geometric init, so reading it would never see the scheduler's drop.
            _cur_lr = max(g["lr"] for g in optimizer_s1.param_groups)
            if stage1_lr_history and _cur_lr < stage1_lr_history[-1] - 1e-12:
                stage1_lr_drop_epochs.append(epoch)
            stage1_lr_history.append(_cur_lr)

            optimizer_s1.zero_grad()

            hg.activate_heliostats(active_heliostats_mask=train_active_mask, device=device)
            _bpd = kinematic._base_position_deviation
            _rep = _bpd.repeat_interleave(train_active_mask, dim=0)
            _pad = torch.zeros(_rep.shape[0], 1, device=device)
            kinematic.active_heliostat_positions = (
                kinematic.active_heliostat_positions + torch.cat([_rep, _pad], dim=1)
            )

            if _s1_forward:
                # Forward map only: orient from the recorded motors m_c and compare
                # the resulting normal to the geometric desired normal. No inverse.
                _origins = kinematic.active_heliostat_positions[:, :3]
                lps  = _s1_fwd_fn(
                    train_motor_pos, train_rays, train_centroids, _origins, kinematic, device
                )
                loss = _s1_reduce(lps)
                with torch.no_grad():
                    s1_train_mrad = _s1_fwd_fn(
                        train_motor_pos, train_rays, train_centroids, _origins,
                        kinematic, device, return_mrad=True,
                    ).mean().item()
            else:
                hg.align_surfaces_with_incident_ray_directions(
                    aim_points=train_centroids,
                    incident_ray_directions=train_rays,
                    active_heliostats_mask=train_active_mask,
                    device=device,
                )
                lps  = _s1_loss(kinematic.active_motor_positions, train_motor_pos)
                loss = lps.mean()
                with torch.no_grad():
                    s1_train_mrad = _s1_mrad_fn(
                        kinematic.active_motor_positions, train_motor_pos, kinematic, device
                    ).mean().item()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(_all_params(), max_norm=1.0)
            optimizer_s1.step()
            _apply_bounds()
            stage1_history.append(loss.item())
            stage1_mrad_history.append(s1_train_mrad)

            s1_val_loss = None
            if val_flux is not None:
                with torch.no_grad():
                    hg.activate_heliostats(active_heliostats_mask=val_active_mask, device=device)
                    _bpd_v = kinematic._base_position_deviation
                    _rep_v = _bpd_v.repeat_interleave(val_active_mask, dim=0)
                    _pad_v = torch.zeros(_rep_v.shape[0], 1, device=device)
                    kinematic.active_heliostat_positions = (
                        kinematic.active_heliostat_positions + torch.cat([_rep_v, _pad_v], dim=1)
                    )
                    if _s1_forward:
                        _origins_v = kinematic.active_heliostat_positions[:, :3]
                        _val_lps = _s1_fwd_fn(
                            val_motor_pos, val_rays, val_centroids, _origins_v, kinematic, device
                        )
                        s1_val_mrad = _s1_fwd_fn(
                            val_motor_pos, val_rays, val_centroids, _origins_v,
                            kinematic, device, return_mrad=True,
                        ).mean().item()
                    else:
                        hg.align_surfaces_with_incident_ray_directions(
                            aim_points=val_centroids,
                            incident_ray_directions=val_rays,
                            active_heliostats_mask=val_active_mask,
                            device=device,
                        )
                        _val_lps = _s1_loss(kinematic.active_motor_positions, val_motor_pos)
                        s1_val_mrad = _s1_mrad_fn(
                            kinematic.active_motor_positions, val_motor_pos, kinematic, device
                        ).mean().item()
                s1_val_loss = (
                    _s1_reduce(_val_lps).item() if _s1_forward else _val_lps.mean().item()
                )
                stage1_val_history.append(s1_val_loss)
                stage1_mrad_val_history.append(s1_val_mrad)

            scheduler_s1.step(s1_val_loss if s1_val_loss is not None else loss.item())

            # Best-params selection — every epoch, no ray tracing involved.
            # Select on the STAGE-1 OBJECTIVE (the forward-aim alignment mrad),
            # NOT the ray-traced focal-spot mrad. When the uncalibrated beam
            # misses the target bitmap entirely (real data, high initial error)
            # the predicted flux is empty and the focal-spot centroid — hence
            # mrad_*_mean — is a frozen, degenerate constant. Keying on it makes
            # "best" lock to epoch 1 and the restore below discards all of
            # Stage 1's progress. The alignment mrad is always well-defined.
            # Selection metric (cfg.STAGE1_SELECT_ON):
            #   "mrad"      — mean alignment mrad (DEFAULT, and the safe choice).
            #   "objective" — the training objective itself.
            # "objective" looks more principled but is UNSAFE for trimmed: least-
            # trimmed-squares does not penalize the discarded samples at all, so
            # the optimizer can minimize it by abandoning that fraction entirely,
            # and selecting on the same quantity then locks the degenerate result
            # in. Measured on AA23: trimmed-40% diverges to 21.5 mrad under
            # "objective" but reaches 3.4/1.7 under "mrad". The mean-mrad rule
            # rejects those epochs, and applying one identical rule to every
            # config also keeps the sweep a controlled comparison.
            if getattr(cfg, "STAGE1_SELECT_ON", "mrad") == "objective":
                metric = (s1_val_loss if s1_val_loss is not None else loss.item())
            else:
                metric = (stage1_mrad_val_history[-1]
                          if val_flux is not None and stage1_mrad_val_history
                          else stage1_mrad_history[-1])
            if metric < best_s1_mrad:
                best_s1_mrad = metric
                best_s1_epoch = epoch
                best_s1_params = {
                    "translation": kinematic.translation_deviation_parameters.clone().detach(),
                    "rotation":    kinematic.rotation_deviation_parameters.clone().detach(),
                    "act_angle":   kinematic.actuators.optimizable_parameters.clone().detach(),
                    "act_offset":  kinematic.actuators.non_optimizable_parameters.clone().detach(),
                    "base_pos":    kinematic._base_position_deviation.clone().detach(),
                }

            stage1_epoch_seconds.append(time.time() - _t_ep)
            _append_epoch_log(pathlib.Path(output_dir) / "epoch_log.csv", {
                "stage": 1, "epoch": epoch,
                "epoch_seconds": round(time.time() - _t_ep, 3),
                "elapsed_min": round((time.time() - t_start) / 60.0, 3),
                "train_loss": stage1_history[-1] if stage1_history else None,
                "val_loss": stage1_val_history[-1] if stage1_val_history else None,
                "train_mrad": stage1_mrad_history[-1] if stage1_mrad_history else None,
                "val_mrad": stage1_mrad_val_history[-1] if stage1_mrad_val_history else None,
                "lr": _cur_lr,
            })

            # Early stop: quit when the monitored mrad has not beaten the last
            # "significant" value by EARLY_STOP_MIN_DELTA_MRAD within EARLY_STOP_PATIENCE
            # epochs. The best epoch is still restored below.
            _es_pat = int(getattr(cfg, "EARLY_STOP_PATIENCE", 0))
            if _es_pat > 0:
                if metric < _es1_ref - float(getattr(cfg, "EARLY_STOP_MIN_DELTA_MRAD", 0.1)):
                    _es1_ref, _es1_epoch = metric, epoch
                if epoch - _es1_epoch >= _es_pat:
                    log.info(f"Stage 1 early stop at epoch {epoch}: no {getattr(cfg, 'EARLY_STOP_MIN_DELTA_MRAD', 0.1)} mrad "
                             f"gain in {_es_pat} epochs (best {best_s1_mrad:.3f} mrad)")
                    stage1_stopped_epoch = epoch
                    break

        if best_s1_params is not None:
            kinematic.translation_deviation_parameters.data.copy_(best_s1_params["translation"])
            kinematic.rotation_deviation_parameters.data.copy_(best_s1_params["rotation"])
            kinematic.actuators.optimizable_parameters.data.copy_(best_s1_params["act_angle"])
            kinematic.actuators.non_optimizable_parameters.data.copy_(best_s1_params["act_offset"])
            kinematic._base_position_deviation = best_s1_params["base_pos"].clone().requires_grad_(True)
            log.info(f"Restored best Stage 1 params (align mrad={best_s1_mrad:.4f})")

        # Persist the post-Stage-1 state so later runs can iterate on Stage 2
        # alone (--stage1-checkpoint / run_all --stage1-checkpoint-dir).
        torch.save(
            {
                "heliostat_id": heliostat_id,
                "translation": kinematic.translation_deviation_parameters.detach().cpu(),
                "rotation":    kinematic.rotation_deviation_parameters.detach().cpu(),
                "act_angle":   kinematic.actuators.optimizable_parameters.detach().cpu(),
                "act_offset":  kinematic.actuators.non_optimizable_parameters.detach().cpu(),
                "base_pos":    kinematic._base_position_deviation.detach().cpu(),
            },
            output_dir / "stage1_checkpoint.pt",
        )
        log.info(f"Stage-1 checkpoint saved: {output_dir / 'stage1_checkpoint.pt'}")
        t_s1_min = (time.time() - t_s1) / 60.0
        log.info(f"Stage 1 done in {t_s1_min:.1f} min. Final loss={stage1_history[-1]:.6f}")

        # Full-resolution per-epoch Stage-1 loss/mrad — always written (unlike the
        # ray-traced trail captures gated behind STAGE1_TRAIL_PLOTS/make_plots),
        # since these arrays are already computed every epoch at zero extra cost
        # (no ray tracing: mrad here is the analytic forward-aim angle). This is
        # what a convergence/LR diagnosis should read, not the sparse trail CSV.
        with open(output_dir / "stage1_epoch_history.csv", "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["epoch", "train_loss", "val_loss", "train_mrad", "val_mrad", "lr"])
            for i in range(len(stage1_history)):
                writer.writerow([
                    i + 1,
                    stage1_history[i],
                    stage1_val_history[i] if i < len(stage1_val_history) else "",
                    stage1_mrad_history[i],
                    stage1_mrad_val_history[i] if i < len(stage1_mrad_val_history) else "",
                    stage1_lr_history[i] if i < len(stage1_lr_history) else "",
                ])

        s1_eval = _eval_test(
            scenario, hg,
            test_rays, test_active_mask, test_target_mask, test_centroids, test_motor_pos,
            hel_dist_m, cfg, device, "After Stage 1", hel_idx=hel_idx, blocking=blocking,
            fixed_tilt_rows=_fixed_tilt_rows, fixed_tilt=_fixed_tilt,
            nominal_snapshot=nominal_snapshot, pert_tensors=pert_tensors,
        )

    # ------------------------------------------------------------------ #
    # 8. Stage 2 — FocalSpotLoss                                          #
    # ------------------------------------------------------------------ #
    stage2_history:     list[float] = []
    stage2_val_history: list[float] = []
    stage2_lr_history:  list[float] = []
    stage2_lr_drop_epochs: list[int] = []
    stage2_comp_history: list[dict] = []   # contour mode: per-epoch term components

    _s2_loss_type = getattr(cfg, "STAGE2_LOSS", "focal_spot")
    _s2_hybrid    = (_s2_loss_type == "hybrid")
    # "hybrid" reuses ALL of the contour-mode scaffolding below (extractor,
    # GT contour precompute, guardrail, empty-flux rescue) -- only the loss
    # object constructed inside that scaffolding differs.
    _s2_contour   = _s2_loss_type in ("contour", "hybrid")
    # "pixel": sum-normalized whole-image MSE against the real GT flux bitmap
    # (not just its centroid). Reuses the empty-flux rescue but not the
    # contour extractor/guardrail -- see pixel_loss_fn below.
    _s2_pixel     = _s2_loss_type == "pixel"
    # "pixel_hybrid": 50/50 (by MAGNITUDE, not raw units) blend of focal_spot
    # (squared metres) and pixel (squared normalized-pixel-intensity) -- see
    # pixel_hybrid_loss_fn below for the scale-normalization.
    _s2_pixel_hybrid = _s2_loss_type == "pixel_hybrid"
    # "ot": entropic Sinkhorn optimal-transport distance between the (coarse-
    # grid-downsampled) predicted and measured flux distributions -- see
    # artist_extensions/ot_loss.py. Reuses the empty-flux rescue, no guardrail.
    _s2_ot        = _s2_loss_type == "ot"
    # "projection": linear-time multi-scale cumulative projections plus a
    # robust image pyramid. No transport matrix or iterative solver.
    _s2_projection = _s2_loss_type == "projection"
    # "com_vector": Wortberg's "Conventional 2" objective -- cosine similarity
    # between the predicted and measured COM-VECTORS, squared against 1. Same
    # ray-traced centroid as focal_spot, compared in angle instead of metres.
    # Kept separate from focal_spot so a run can reproduce his baseline exactly.
    _s2_com_vector = _s2_loss_type == "com_vector"

    if skip_stage2:
        log.info("--skip-stage2 set — skipping Stage 2 (FocalSpotLoss).")
        s2_eval = s1_eval
    else:
        optimizer_s2, scheduler_s2 = _build_s2_optimizer(kinematic, cfg)
        # Focal-spot loss against the parsed ground-truth centroids c_gt (UTIS).
        # ARTIST #214 changed FocalSpotLoss to take ground-truth FLUX BITMAPS and
        # centroid them via centre-of-mass, which is not the same reference as the
        # UTIS centroid on real data. This local equivalent keeps the original
        # semantics: squared distance between predicted-flux centroid and c_gt.
        # Robust aggregation of the Stage-2 focal-spot residuals. The residual is
        # a miss distance in METRES on the target plane, so the angular tolerance
        # is converted with this heliostat's own distance to the target — that
        # keeps delta comparable across a field whose heliostats sit 60-250 m out.
        # "l2" reproduces the historical mean-of-squared-metres exactly.
        _s2_reduction = getattr(cfg, "STAGE2_REDUCTION", "l2")
        _s2_delta_m = getattr(cfg, "STAGE2_HUBER_DELTA_MRAD", 3.0) * hel_dist_m / 1000.0
        _s2_trim = getattr(cfg, "STAGE2_TRIM_FRACTION", 0.25)

        def _s2_reduce(per_sample_squared: torch.Tensor) -> torch.Tensor:
            return robust_reduce_squared(
                per_sample_squared, mode=_s2_reduction,
                delta=_s2_delta_m, trim_fraction=_s2_trim,
            )

        if _s2_reduction != "l2":
            log.info(
                f"Stage 2 reduction: {_s2_reduction} "
                f"(delta={getattr(cfg, 'STAGE2_HUBER_DELTA_MRAD', 3.0)} mrad "
                f"= {_s2_delta_m * 100:.1f} cm at {hel_dist_m:.0f} m)"
            )
        log.info(f"Stage 2 parameter set: {getattr(cfg, 'STAGE2_PARAM_SET', 'all')}")

        # Robust aggregation for contour / OT uses detached robust sample
        # weights over the original per-sample losses. Plain "l2" is a mean.
        _contour_reduction = getattr(cfg, "CONTOUR_REDUCTION", "l2")
        _contour_delta_std = getattr(cfg, "CONTOUR_REDUCTION_DELTA_STD", 1.5)
        _ot_reduction = getattr(cfg, "OT_REDUCTION", "l2")
        _ot_delta_std = getattr(cfg, "OT_REDUCTION_DELTA_STD", 1.5)
        _projection_reduction = getattr(cfg, "PROJECTION_REDUCTION", "l2")
        _projection_delta_std = getattr(
            cfg, "PROJECTION_REDUCTION_DELTA_STD", 1.5
        )

        def _contour_reduce(per_sample: torch.Tensor) -> torch.Tensor:
            return robust_reduce_centered(per_sample, mode=_contour_reduction, delta_std=_contour_delta_std)

        def _ot_reduce(per_sample: torch.Tensor) -> torch.Tensor:
            return robust_reduce_centered(per_sample, mode=_ot_reduction, delta_std=_ot_delta_std)

        def _projection_reduce(per_sample: torch.Tensor) -> torch.Tensor:
            return robust_reduce_centered(
                per_sample,
                mode=_projection_reduction,
                delta_std=_projection_delta_std,
            )

        # Wortberg "Conventional 2" knobs. His objective is a plain MSE over
        # samples, so the reduction defaults to "l2" here rather than inheriting
        # STAGE2_REDUCTION -- a run with com_vector reproduces his baseline as
        # published unless it is overridden deliberately.
        _com_vector_power = int(getattr(cfg, "COM_VECTOR_POWER", 2))
        _com_vector_scale_cfg = getattr(cfg, "COM_VECTOR_SCALE", "auto")
        _com_vector_scale = 1.0
        _com_vector_reduction = getattr(cfg, "COM_VECTOR_REDUCTION", "l2")
        _com_vector_delta_std = getattr(cfg, "COM_VECTOR_REDUCTION_DELTA_STD", 1.5)
        _com_vector_loss = ComVectorAlignmentLoss(power=_com_vector_power)

        def _com_vector_reduce(per_sample: torch.Tensor) -> torch.Tensor:
            # The residual is unitless with a physical zero, so "l2" is his mean.
            if _com_vector_reduction == "l2":
                return per_sample.mean()
            return robust_reduce_centered(
                per_sample, mode=_com_vector_reduction, delta_std=_com_vector_delta_std
            )

        if _contour_reduction != "l2":
            log.info(f"Contour reduction: {_contour_reduction}  (delta={_contour_delta_std} std devs)")
        if _ot_reduction != "l2":
            log.info(f"OT reduction: {_ot_reduction}  (delta={_ot_delta_std} std devs)")
        if _projection_reduction != "l2":
            log.info(
                f"Projection reduction: {_projection_reduction}  "
                f"(delta={_projection_delta_std} std devs)"
            )

        def predicted_centroid_coords(prediction, target_area_indices, bitmap_resolution):
            """Ray-traced flux centroid as world ENU coordinates on the target.

            Shared by every centroid-based Stage-2 loss so they all read the SAME
            predicted centroid. The get_center_of_mass -> bitmap_coordinates_to_
            target_coordinates pair is the sanctioned path: it is what resolves the
            bitmap-row / ENU sign convention, so never read raw bitmap_u in between.
            """
            bitmap_coords = get_center_of_mass(bitmaps=prediction, device=device)
            return bitmap_coordinates_to_target_coordinates(
                bitmap_coordinates=bitmap_coords,
                bitmap_resolution=bitmap_resolution,
                solar_tower=scenario.solar_tower,
                target_area_indices=target_area_indices,
                device=device,
            )

        def focal_spot_loss_fn(prediction, ground_truth, target_area_indices, bitmap_resolution):
            # `prediction` is already peak-normalized/blurred by the caller --
            # see the centralized preprocess_predicted_flux() call applied to
            # every Stage-2 loss right after ray tracing, below.
            pred_coords = predicted_centroid_coords(
                prediction, target_area_indices, bitmap_resolution
            )
            return ((pred_coords[:, :3] - ground_truth[:, :3]) ** 2).sum(dim=-1)

        def com_vector_loss_fn(prediction, ground_truth, origins, target_area_indices,
                               bitmap_resolution):
            """Wortberg "Conventional 2": angular loss on the same traced centroid."""
            pred_coords = predicted_centroid_coords(
                prediction, target_area_indices, bitmap_resolution
            )
            return _com_vector_scale * _com_vector_loss(
                pred_coords, ground_truth, origins, device
            )

        def pixel_loss_fn(prediction: torch.Tensor, ground_truth_flux: torch.Tensor) -> torch.Tensor:
            """Sum-normalized (shape-only) per-pixel squared-error, STAGE2_LOSS == "pixel".

            Predicted flux is in raw ray-traced radiometric units; the real
            camera GT is normalized to [0,1] by the loader (calibration_parser
            divides by the fixed 255 constant, not by its own max). Comparing
            the two raw would just measure that unit mismatch, not a real
            shape/position error -- the same issue worst_case_flux_diagnostics.py
            hit and fixed by rescaling both to sum=1 before differencing.
            Returns one scalar per sample (sum of squared per-pixel residual).
            """
            pred_sum = prediction.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
            gt_sum = ground_truth_flux.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
            pred_shape = prediction / pred_sum
            gt_shape = ground_truth_flux / gt_sum
            return ((pred_shape - gt_shape) ** 2).sum(dim=(-2, -1))

        _ph_weight = getattr(cfg, "PIXEL_HYBRID_WEIGHT", 0.5)

        def pixel_hybrid_loss_fn(prediction, gt_centroid, gt_flux, target_area_indices,
                                  bitmap_resolution, focal_scale, pixel_scale):
            """50/50-by-MAGNITUDE blend of focal_spot (squared metres) and pixel
            (squared normalized-pixel-intensity) residuals, STAGE2_LOSS ==
            "pixel_hybrid". The two terms are in incomparable units, so each is
            divided by its own reference magnitude before weighting -- same
            normalization convention as HybridFocalContourLoss's focal_scale
            (contour_loss.py), just blending pixel instead of contour. The
            scales themselves are computed once, per-run, from the post-Stage-1
            train-set residuals (see the pixel_hybrid setup block below) so
            they reflect THIS run's own data/blocking config rather than a
            borrowed constant from an unrelated run.
            """
            focal_raw = focal_spot_loss_fn(prediction, gt_centroid, target_area_indices, bitmap_resolution)
            pixel_raw = pixel_loss_fn(prediction, gt_flux)
            return _ph_weight * (focal_raw / focal_scale) + (1.0 - _ph_weight) * (pixel_raw / pixel_scale)

        scenario.set_number_of_rays(cfg.TRAIN_RAYS)

        # -------------------------------------------------------------- #
        # Contour mode (STAGE2_LOSS == "contour"): Wortberg upper-contour  #
        # loss on the measured flux IMAGES instead of the centroid c_gt.   #
        # Stage 1 (forward-aim) is the alignment warm-up that put the beam #
        # on target, so the contour loss runs from epoch 1. Safety nets:   #
        # per-sample ForwardAimLoss rescue for empty predicted flux, and a #
        # guardrail (eq. 4.45) that falls back to ForwardAimLoss while the #
        # val centroid error exceeds θ_guard.                              #
        # -------------------------------------------------------------- #
        _s2_fallback_fn = None      # set by whichever loss branch runs; see below
        if _s2_contour:
            _bitmap_res = torch.tensor(
                [indices.bitmap_resolution, indices.bitmap_resolution], device=device
            )
            _extractor = ContourExtractor(
                tau=cfg.CONTOUR_TAU,
                eta=cfg.CONTOUR_ETA,
                smoothing_rounds=cfg.CONTOUR_SMOOTHING_ROUNDS,
                gaussian_sigma=cfg.CONTOUR_GAUSS_SIGMA,
                gaussian_kernel_size=cfg.CONTOUR_GAUSS_KSIZE,
                band_sigma=getattr(cfg, "CONTOUR_BAND_SIGMA", 0.0),
                edge_threshold=getattr(cfg, "CONTOUR_EDGE_THRESHOLD", None),
            ).to(device)
            _wortberg_loss = WortbergContourLoss(
                _extractor,
                weight_coarse=cfg.CONTOUR_BETA,
                weight_gravity=cfg.CONTOUR_GAMMA,
                coarse_scale=getattr(cfg, "CONTOUR_COARSE_SCALE", 1.0),
                gravity_scale=getattr(cfg, "CONTOUR_GRAVITY_SCALE", 1.0),
                dice_mode=getattr(cfg, "CONTOUR_DICE_MODE", "legacy"),
            )
            if _s2_hybrid:
                _hybrid_focal_weight = getattr(cfg, "HYBRID_FOCAL_WEIGHT", 0.5)
                _hybrid_focal_scale = getattr(cfg, "HYBRID_FOCAL_SCALE", 1.0)
                contour_loss_fn = HybridFocalContourLoss(
                    _wortberg_loss,
                    focal_weight=_hybrid_focal_weight,
                    focal_scale=_hybrid_focal_scale,
                )
                log.info(f"Stage 2 loss: HybridFocalContourLoss  focal_weight={_hybrid_focal_weight}  "
                         f"focal_scale={_hybrid_focal_scale}")
            else:
                contour_loss_fn = _wortberg_loss
            # Constant GT side (contours, distance maps, ENU COMs) — built once.
            gt_train_contour = build_contour_ground_truth(
                train_flux, _extractor, _bitmap_res, scenario.solar_tower,
                train_target_mask, device,
            )
            gt_val_contour = (
                build_contour_ground_truth(
                    val_flux, _extractor, _bitmap_res, scenario.solar_tower,
                    val_target_mask, device,
                )
                if val_flux is not None else None
            )
            _s2_fallback_fn = ForwardAimLoss()
            _guardrail_on = False
            _theta_guard = None
            if val_flux is not None:
                # θ_guard anchored on the post-Stage-1 val centroid accuracy.
                with torch.no_grad():
                    _cents_v, _ = _forward_pass(
                        scenario, hg,
                        val_rays, val_active_mask, val_target_mask,
                        _current_base_pos(), device,
                        motor_positions=val_motor_pos,
                    )
                _post_s1_val_mrad = float(
                    (torch.norm(_cents_v[:, :3] - val_centroids[:, :3], dim=1)
                     / hel_dist_m * 1000).mean().item()
                )
                _theta_guard = max(
                    cfg.CONTOUR_GUARDRAIL_MIN_MRAD,
                    cfg.CONTOUR_GUARDRAIL_FACTOR * _post_s1_val_mrad,
                )
                log.info(
                    f"Contour guardrail: θ_guard={_theta_guard:.2f} mrad "
                    f"(post-S1 val {_post_s1_val_mrad:.2f} mrad, "
                    f"factor {cfg.CONTOUR_GUARDRAIL_FACTOR}, release at 0.8·θ)"
                )
            else:
                log.info("Contour guardrail disabled (no validation split).")
            log.info(
                f"Stage 2 loss: WortbergContourLoss  τ={cfg.CONTOUR_TAU}  "
                f"η={cfg.CONTOUR_ETA}  q={cfg.CONTOUR_SMOOTHING_ROUNDS}  "
                f"β={cfg.CONTOUR_BETA}  γ={cfg.CONTOUR_GAMMA}"
            )
        elif _s2_pixel:
            # Lightweight setup: only the empty-flux rescue (a totally missed
            # beam gives a directionless pixel-loss gradient, same problem
            # contour mode has). No contour extractor, no guardrail state
            # machine -- those are contour-specific machinery this loss
            # doesn't need.
            _s2_fallback_fn = ForwardAimLoss()
            log.info(
                "Stage 2 loss: PixelLoss (sum-normalized flux MSE against the "
                "real GT bitmap; empty-flux rescue only, no guardrail)"
            )
        elif _s2_pixel_hybrid:
            _s2_fallback_fn = ForwardAimLoss()
            # One-time, post-Stage-1 reference-scale calibration on this run's
            # own train set (under its own blocking config) -- the focal_spot
            # term is in squared metres, the pixel term in squared
            # normalized-pixel-intensity, so a bare 50/50 weight would be
            # swamped by whichever happens to be numerically larger. Reuses
            # _eval_test (the same forward pass Stage-1/Stage-2 evaluation
            # already uses) rather than hand-rolling a duplicate loop.
            _s1_calib_eval = _eval_test(
                scenario, hg, train_rays, train_active_mask, train_target_mask,
                train_centroids, train_motor_pos, hel_dist_m, cfg, device,
                label="pixel_hybrid scale calibration (post-Stage-1)", hel_idx=hel_idx,
                blocking=blocking, fixed_tilt_rows=_fixed_tilt_rows, fixed_tilt=_fixed_tilt,
            )
            _ph_focal_scale = max(float((_s1_calib_eval["errs_m"] ** 2).mean()), 1e-12)
            with torch.no_grad():
                _ph_pixel_scale = max(
                    float(pixel_loss_fn(_s1_calib_eval["flux"].to(device), train_flux).mean()),
                    1e-12,
                )
            log.info(
                f"Stage 2 loss: PixelHybridLoss  weight={_ph_weight} (focal:pixel)  "
                f"focal_scale={_ph_focal_scale:.3e} m^2  pixel_scale={_ph_pixel_scale:.3e}  "
                f"(both = post-Stage-1 mean squared residual on this run's train set)"
            )
        elif _s2_ot:
            _ot_grid_sizes = getattr(
                cfg, "OT_GRID_SIZES", (getattr(cfg, "OT_GRID_SIZE", 32),)
            )
            _ot_scale_weights = getattr(cfg, "OT_SCALE_WEIGHTS", None)
            _ot_epsilon   = getattr(cfg, "OT_EPSILON", 0.05)
            _ot_mass_reg  = getattr(cfg, "OT_MASS_REGULARIZATION", 0.1)
            _ot_n_iters   = getattr(cfg, "OT_SINKHORN_ITERS", 50)
            _ot_aim_weight = getattr(cfg, "OT_FORWARD_AIM_WEIGHT", 0.1)
            _ot_loss_fn = SinkhornOTLoss(
                grid_sizes=_ot_grid_sizes,
                scale_weights=_ot_scale_weights,
                epsilon=_ot_epsilon,
                mass_regularization=_ot_mass_reg,
                n_iters=_ot_n_iters,
            ).to(device)
            _s2_fallback_fn = ForwardAimLoss()

            def _ot_target_dimensions(target_indices: torch.Tensor) -> torch.Tensor:
                n_planar = scenario.solar_tower.number_of_target_areas_per_type[
                    indices.planar_target_areas
                ]
                if bool((target_indices >= n_planar).any()):
                    raise NotImplementedError(
                        "OT physical costs currently support planar targets only"
                    )
                planar = scenario.solar_tower.target_areas[
                    indices.planar_target_areas
                ]
                return planar.dimensions[target_indices]

            log.info(
                f"Stage 2 loss: multi-scale unbalanced Sinkhorn divergence  "
                f"grids={tuple(_ot_grid_sizes)}  epsilon={_ot_epsilon}  "
                f"mass_reg={_ot_mass_reg}  iters={_ot_n_iters}  "
                f"forward_aim_weight={_ot_aim_weight}"
            )
        elif _s2_projection:
            _projection_scales = getattr(
                cfg, "PROJECTION_SCALES", (16, 32, 64)
            )
            _projection_scale_weights = getattr(
                cfg, "PROJECTION_SCALE_WEIGHTS", (0.5, 0.3, 0.2)
            )
            _projection_image_weight = getattr(
                cfg, "PROJECTION_CDF_WEIGHT", 0.7
            )
            _projection_cdf_delta = getattr(
                cfg, "PROJECTION_CDF_DELTA", 0.02
            )
            _projection_pixel_delta = getattr(
                cfg, "PROJECTION_PIXEL_DELTA", 0.02
            )
            _projection_aim_weight = getattr(
                cfg, "PROJECTION_FORWARD_AIM_WEIGHT", 0.1
            )
            _projection_loss_fn = MultiScaleProjectionLoss(
                scales=_projection_scales,
                scale_weights=_projection_scale_weights,
                projection_weight=_projection_image_weight,
                projection_delta=_projection_cdf_delta,
                pixel_delta=_projection_pixel_delta,
            ).to(device)
            _s2_fallback_fn = ForwardAimLoss()

            def _projection_target_dimensions(
                target_indices: torch.Tensor,
            ) -> torch.Tensor:
                n_planar = scenario.solar_tower.number_of_target_areas_per_type[
                    indices.planar_target_areas
                ]
                if bool((target_indices >= n_planar).any()):
                    raise NotImplementedError(
                        "Projection-loss aim scaling currently supports planar "
                        "targets only"
                    )
                planar = scenario.solar_tower.target_areas[
                    indices.planar_target_areas
                ]
                return planar.dimensions[target_indices]

            log.info(
                "Stage 2 loss: MultiScaleProjectionLoss  "
                f"scales={tuple(_projection_scales)}  "
                f"scale_weights={tuple(_projection_scale_weights)}  "
                f"cdf_weight={_projection_image_weight}  "
                f"forward_aim_weight={_projection_aim_weight}"
            )

        elif _s2_com_vector:
            _s2_fallback_fn = ForwardAimLoss()
            if _com_vector_scale_cfg == "auto":
                # His loss is unitless and TINY: at 1 mrad it is 2.5e-13, where the
                # focal-spot residual at 100 m is 1e-2 m^2 -- about eleven orders of
                # magnitude apart. Reusing Stage-2's learning rate unchanged would
                # make this arm a silent no-op and the comparison meaningless. A
                # constant multiplier does not move the minimizer, so calibrate it
                # on THIS run's train set (never the test set) so both arms start
                # Stage 2 at the same loss magnitude, i.e. the same effective step.
                # Set COM_VECTOR_SCALE = 1.0 for his objective at its native scale.
                _cv_calib = _eval_test(
                    scenario, hg, train_rays, train_active_mask, train_target_mask,
                    train_centroids, train_motor_pos, hel_dist_m, cfg, device,
                    label="com_vector scale calibration (post-Stage-1)", hel_idx=hel_idx,
                    blocking=blocking, fixed_tilt_rows=_fixed_tilt_rows, fixed_tilt=_fixed_tilt,
                )
                _cv_focal = max(float((_cv_calib["errs_m"] ** 2).mean()), 1e-30)
                _cv_theta = _cv_calib["errs_m"] / hel_dist_m
                # `errs_m` may be a numpy array or a tensor depending on the
                # eval path, so stick to operators both support.
                _cv_native = max(
                    float((((_cv_theta ** 2) / 2.0) ** _com_vector_power).mean()), 1e-30
                )
                _com_vector_scale = _cv_focal / _cv_native
            else:
                _com_vector_scale = float(_com_vector_scale_cfg)
            _cv_scale_note = (
                "auto, matched to the post-Stage-1 focal-spot magnitude on the train set"
                if _com_vector_scale_cfg == "auto" else "fixed"
            )
            log.info(
                f"Stage 2 com_vector scale: {_com_vector_scale:.3e} ({_cv_scale_note}) "
                f"-- a constant, so the optimum is unchanged"
            )
            log.info(
                f"Stage 2 loss: ComVectorAlignmentLoss (Wortberg Conventional 2)  "
                f"power={_com_vector_power}  reduction={_com_vector_reduction}  "
                f"(angular, range-free; empty-flux rescue only, no guardrail)"
            )

        # The focal-spot branch has no setup block of its own, so give it the empty-flux
        # fallback the other losses build in theirs. Without it a beam that misses the target
        # entirely yields a 0/0 centre of mass and the NaN never leaves the parameters.
        if _s2_fallback_fn is None:
            _s2_fallback_fn = ForwardAimLoss()

        # Forward map for Stage 2: orient the heliostat from the recorded motor
        # positions m_c and let the optics decide where the beam lands (compared
        # against c_gt). See CALIBRATION_FORMULATION.md.
        def _s2_align(mb_active, mb_motor_pos):
            hg.align_surfaces_with_motor_positions(
                motor_positions=mb_motor_pos,
                active_heliostats_mask=mb_active,
                device=device,
            )
        log.info("Stage 2 alignment: motor_positions (m_c)")

        n_mb = (N_TRAIN + cfg.MINI_BATCH_SIZE - 1) // cfg.MINI_BATCH_SIZE
        best_s2_loss   = float("inf")
        best_s2_params = None

        log.info(
            f"Stage 2: {'WortbergContourLoss' if _s2_contour else ('PixelLoss' if _s2_pixel else ('PixelHybridLoss' if _s2_pixel_hybrid else ('SinkhornOTLoss' if _s2_ot else ('MultiScaleProjectionLoss' if _s2_projection else ('ComVectorAlignmentLoss' if _s2_com_vector else 'FocalSpotLoss')))))}  |  "
            f"{cfg.STAGE2_EPOCHS} epochs  |  "
            f"{n_mb} mini-batches of ≤{cfg.MINI_BATCH_SIZE} samples"
        )
        t_s2 = time.time()

        _es2_ref, _es2_epoch, stage2_stopped_epoch = float("inf"), 0, None
        STAGE2_LOSS_IS_FOCAL = getattr(cfg, "STAGE2_LOSS", "focal_spot") == "focal_spot"
        for epoch in tqdm(range(1, cfg.STAGE2_EPOCHS + 1), desc="Stage 2"):
            _t_ep = time.time()
            _cur_lr2 = max(g["lr"] for g in optimizer_s2.param_groups)
            if stage2_lr_history and _cur_lr2 < stage2_lr_history[-1] - 1e-12:
                stage2_lr_drop_epochs.append(epoch)
            stage2_lr_history.append(_cur_lr2)

            optimizer_s2.zero_grad()
            loss_accum = None
            # Contour bookkeeping: guardrail state used for THIS epoch's training,
            # batch-weighted per-term component means, and empty-flux rescue count.
            _guard_this_epoch = _s2_contour and _guardrail_on
            comp_accum = {"coarse": 0.0, "fine": 0.0, "gravity": 0.0}
            if _s2_hybrid:
                comp_accum["focal"] = 0.0
            n_empty_rescued = 0

            for mb in range(n_mb):
                s  = mb * cfg.MINI_BATCH_SIZE
                e  = min(s + cfg.MINI_BATCH_SIZE, N_TRAIN)
                mb_size = e - s

                mb_rays    = train_rays[s:e]
                mb_target  = train_target_mask[s:e]
                mb_gt      = train_centroids[s:e]
                mb_gt_flux = train_flux[s:e]
                mb_motor   = train_motor_pos[s:e]
                mb_active  = _one_hot_active(hel_idx, mb_size, n_hel, device)

                # Blocking: compute aimed neighbour surfaces FIRST — the helper
                # activates the whole group, so the one-hot activate + motor
                # alignment below must run afterwards, leaving the studied
                # heliostat aligned for trace_rays' mask assertion.
                _nb_surfaces = (
                    aimed_neighbour_surfaces(
                        hg, scenario, mb_rays[0], int(mb_target[0].item()), device,
                        target_index_override=_bt_override,
                        fixed_tilt_rows=_fixed_tilt_rows, fixed_tilt=_fixed_tilt,
                        random_mix_rows=_random_mix_rows, random_mix_seed=_random_mix_seed,
                    )
                    if blocking else None
                )
                hg.activate_heliostats(active_heliostats_mask=mb_active, device=device)
                _bpd = kinematic._base_position_deviation
                _rep = _bpd.repeat_interleave(mb_active, dim=0)
                _pad = torch.zeros(_rep.shape[0], 1, device=device)
                kinematic.active_heliostat_positions = (
                    kinematic.active_heliostat_positions + torch.cat([_rep, _pad], dim=1)
                )

                _s2_align(mb_active, mb_motor)

                _set_sun_rows(mb_rays)
                ray_tracer = HeliostatRayTracer(
                    scenario=scenario,
                    heliostat_group=hg,
                    blocking_active=False,
                    world_size=1, rank=0,
                    batch_size=max(8, mb_size),
                    random_seed=epoch * 1000 + mb + 1_000_000 * getattr(cfg, "STAGE2_RAY_SEED_OFFSET", 0),
                )
                if blocking and _nb_surfaces is not None:
                    # Neighbours aimed at THIS sample's own target; surfaces are
                    # constants computed above (no grad). mb_size == 1 is
                    # enforced when blocking. None = PER_SAMPLE_BLOCKERS says
                    # this sample is not blocked.
                    ray_tracer.blocking_active = True
                    ray_tracer.blocking_heliostat_surfaces_active = _nb_surfaces
                    with exact_blocking():
                        flux, _, _, _ = ray_tracer.trace_rays(
                            incident_ray_directions=mb_rays,
                            active_heliostats_mask=mb_active,
                            target_area_indices=mb_target,
                            device=device,
                        )
                else:
                    flux, _, _, _ = ray_tracer.trace_rays(
                        incident_ray_directions=mb_rays,
                        active_heliostats_mask=mb_active,
                        target_area_indices=mb_target,
                        device=device,
                    )
                sample_idx = ray_tracer.get_sampler_indices()
                weight = mb_size / N_TRAIN
                # Peak-normalize/blur the RAW predicted flux for every image-based
                # Stage-2 loss (focal_spot, contour, pixel(_hybrid), ot) -- the same
                # preprocessing, applied once, so all of them see an identically
                # conditioned prediction. The empty-flux rescue below still checks
                # the RAW `flux` sum: normalizing rescales an all-zero image to
                # all-zero too, but a near-empty one would be rescaled up by
                # peak-normalize and no longer read as "empty" against
                # CONTOUR_EMPTY_FLUX_EPS, which is calibrated on raw radiometric units.
                flux_proc = preprocess_predicted_flux(
                    flux, float(getattr(cfg, "PREDICTED_FLUX_BLUR_SIGMA", 0.0)),
                    int(getattr(cfg, "PREDICTED_FLUX_DENOISE_ROUNDS", 0)),
                )

                if _guard_this_epoch:
                    # Guardrail tripped (eq. 4.45): whole epoch on the alignment
                    # fallback until the val centroid error recovers.
                    _origins_mb = kinematic.active_heliostat_positions[:, :3][sample_idx]
                    lps = _s2_fallback_fn(
                        mb_motor[sample_idx], mb_rays[sample_idx],
                        mb_gt[sample_idx], _origins_mb, kinematic, device,
                    )
                elif _s2_contour:
                    lps, comps = contour_loss_fn(
                        prediction=flux_proc,
                        gt_contours=gt_train_contour.contours[s:e][sample_idx],
                        gt_distance_maps=gt_train_contour.distance_maps[s:e][sample_idx],
                        gt_com_enu=gt_train_contour.com_enu[s:e][sample_idx],
                        target_area_indices=mb_target[sample_idx],
                        bitmap_resolution=ray_tracer.bitmap_resolution,
                        solar_tower=scenario.solar_tower,
                        device=device,
                        gt_centroid_full=mb_gt[sample_idx],
                    )
                    for k in comp_accum:
                        comp_accum[k] += comps[k] * weight
                    # Per-sample rescue: an empty predicted flux (beam off the
                    # target) yields an empty contour and no useful gradient —
                    # substitute the vector alignment loss for those samples.
                    empty = flux.detach().sum(dim=(-2, -1)) < cfg.CONTOUR_EMPTY_FLUX_EPS
                    if empty.any():
                        n_empty_rescued += int(empty.sum())
                        _origins_mb = kinematic.active_heliostat_positions[:, :3][sample_idx]
                        lps_align = _s2_fallback_fn(
                            mb_motor[sample_idx], mb_rays[sample_idx],
                            mb_gt[sample_idx], _origins_mb, kinematic, device,
                        )
                        lps = torch.where(empty, lps_align, lps)
                elif _s2_pixel:
                    lps = pixel_loss_fn(
                        prediction=flux_proc,
                        ground_truth_flux=mb_gt_flux[sample_idx],
                    )
                    # Same empty-flux rescue as contour mode: a totally missed
                    # beam gives sum-normalization nothing to normalize by
                    # (clamped to a tiny denominator) and a directionless
                    # gradient either way.
                    empty = flux.detach().sum(dim=(-2, -1)) < cfg.CONTOUR_EMPTY_FLUX_EPS
                    if empty.any():
                        n_empty_rescued += int(empty.sum())
                        _origins_mb = kinematic.active_heliostat_positions[:, :3][sample_idx]
                        lps_align = _s2_fallback_fn(
                            mb_motor[sample_idx], mb_rays[sample_idx],
                            mb_gt[sample_idx], _origins_mb, kinematic, device,
                        )
                        lps = torch.where(empty, lps_align, lps)
                elif _s2_pixel_hybrid:
                    lps = pixel_hybrid_loss_fn(
                        prediction=flux_proc,
                        gt_centroid=mb_gt[sample_idx],
                        gt_flux=mb_gt_flux[sample_idx],
                        target_area_indices=mb_target[sample_idx],
                        bitmap_resolution=ray_tracer.bitmap_resolution,
                        focal_scale=_ph_focal_scale,
                        pixel_scale=_ph_pixel_scale,
                    )
                    empty = flux.detach().sum(dim=(-2, -1)) < cfg.CONTOUR_EMPTY_FLUX_EPS
                    if empty.any():
                        n_empty_rescued += int(empty.sum())
                        _origins_mb = kinematic.active_heliostat_positions[:, :3][sample_idx]
                        lps_align = _s2_fallback_fn(
                            mb_motor[sample_idx], mb_rays[sample_idx],
                            mb_gt[sample_idx], _origins_mb, kinematic, device,
                        )
                        lps = torch.where(empty, lps_align, lps)
                elif _s2_ot:
                    _ot_dims = _ot_target_dimensions(mb_target[sample_idx])
                    lps_image = _ot_loss_fn(
                        prediction=flux_proc,
                        ground_truth_flux=mb_gt_flux[sample_idx],
                        target_dimensions=_ot_dims,
                    )
                    _origins_mb = kinematic.active_heliostat_positions[:, :3][sample_idx]
                    lps_aim = _s2_fallback_fn(
                        mb_motor[sample_idx], mb_rays[sample_idx],
                        mb_gt[sample_idx], _origins_mb, kinematic, device,
                    )
                    # A mirror-normal error produces approximately twice that
                    # reflected-ray angular error. Convert its squared chord to
                    # receiver-diagonal-normalized landing displacement, matching
                    # the OT ground-cost scale.
                    _diag2 = _ot_dims.square().sum(dim=-1).clamp_min(1e-12)
                    lps_aim = lps_aim * (4.0 * hel_dist_m**2 / _diag2)
                    lps = (
                        (1.0 - _ot_aim_weight) * lps_image
                        + _ot_aim_weight * lps_aim
                    )
                    empty = flux.detach().sum(dim=(-2, -1)) < cfg.CONTOUR_EMPTY_FLUX_EPS
                    if empty.any():
                        n_empty_rescued += int(empty.sum())
                        lps = torch.where(empty, lps_aim, lps)
                elif _s2_projection:
                    lps_image = _projection_loss_fn(
                        prediction=flux_proc,
                        ground_truth_flux=mb_gt_flux[sample_idx],
                    )
                    _projection_dims = _projection_target_dimensions(
                        mb_target[sample_idx]
                    )
                    _origins_mb = kinematic.active_heliostat_positions[:, :3][
                        sample_idx
                    ]
                    lps_aim = _s2_fallback_fn(
                        mb_motor[sample_idx],
                        mb_rays[sample_idx],
                        mb_gt[sample_idx],
                        _origins_mb,
                        kinematic,
                        device,
                    )
                    _projection_diag2 = (
                        _projection_dims.square().sum(dim=-1).clamp_min(1e-12)
                    )
                    lps_aim = lps_aim * (
                        4.0 * hel_dist_m**2 / _projection_diag2
                    )
                    lps = (
                        (1.0 - _projection_aim_weight) * lps_image
                        + _projection_aim_weight * lps_aim
                    )
                    empty = (
                        flux.detach().sum(dim=(-2, -1))
                        < cfg.CONTOUR_EMPTY_FLUX_EPS
                    )
                    if empty.any():
                        n_empty_rescued += int(empty.sum())
                        lps = torch.where(empty, lps_aim, lps)
                elif _s2_com_vector:
                    _origins_mb = kinematic.active_heliostat_positions[:, :3][sample_idx]
                    lps = com_vector_loss_fn(
                        prediction=flux_proc,
                        ground_truth=mb_gt[sample_idx],
                        origins=_origins_mb,
                        target_area_indices=mb_target[sample_idx],
                        bitmap_resolution=ray_tracer.bitmap_resolution,
                    )
                    # Same empty-flux rescue as focal_spot: a missed beam gives a
                    # 0/0 centre of mass, and the NaN never leaves the parameters.
                    empty = flux.detach().sum(dim=(-2, -1)) < cfg.CONTOUR_EMPTY_FLUX_EPS
                    if empty.any():
                        n_empty_rescued += int(empty.sum())
                        lps_align = _s2_fallback_fn(
                            mb_motor[sample_idx], mb_rays[sample_idx],
                            mb_gt[sample_idx], _origins_mb, kinematic, device,
                        )
                        lps = torch.where(empty, lps_align, lps)
                else:
                    lps = focal_spot_loss_fn(
                        prediction=flux_proc,
                        ground_truth=mb_gt[sample_idx],
                        target_area_indices=mb_target[sample_idx],
                        bitmap_resolution=ray_tracer.bitmap_resolution,
                    )
                    # Same empty-flux rescue the other losses above already have. A beam that
                    # misses the target entirely gives a centre of mass of 0/0, and the resulting
                    # NaN propagates into the parameters and never leaves (seen on BA72 under
                    # blocking: val loss NaN at epoch 1, training dead from epoch 2). Runs that
                    # never hit an empty sample are unaffected, since without this a single empty
                    # sample makes the whole run NaN.
                    empty = flux.detach().sum(dim=(-2, -1)) < cfg.CONTOUR_EMPTY_FLUX_EPS
                    if empty.any():
                        n_empty_rescued += int(empty.sum())
                        _origins_mb = kinematic.active_heliostat_positions[:, :3][sample_idx]
                        lps_align = _s2_fallback_fn(
                            mb_motor[sample_idx], mb_rays[sample_idx],
                            mb_gt[sample_idx], _origins_mb, kinematic, device,
                        )
                        lps = torch.where(empty, lps_align, lps)
                # robust_reduce_squared (focal_spot) needs a squared-metres
                # residual with a physical zero; contour/ot get their own
                # centered reduction (robust_reduce_centered, see above);
                # pixel/pixel_hybrid and the guardrail's ForwardAimLoss
                # fallback keep a plain mean (unchanged historical behavior).
                if _guard_this_epoch:
                    _reduced = lps.mean()
                elif _s2_contour:
                    _reduced = _contour_reduce(lps)
                elif _s2_ot:
                    _reduced = _ot_reduce(lps)
                elif _s2_projection:
                    _reduced = _projection_reduce(lps)
                elif _s2_pixel or _s2_pixel_hybrid:
                    _reduced = lps.mean()
                elif _s2_com_vector:
                    _reduced = _com_vector_reduce(lps)
                else:
                    _reduced = _s2_reduce(lps)
                (_reduced * weight).backward()
                mb_loss   = lps.detach().mean() * weight
                loss_accum = mb_loss if loss_accum is None else loss_accum + mb_loss

            torch.nn.utils.clip_grad_norm_(_all_params(), max_norm=1.0)
            optimizer_s2.step()
            _apply_bounds()
            stage2_history.append(loss_accum.item())

            s2_val_loss = None
            s2_val_mrad = None   # contour mode: ray-traced val centroid error [mrad]
            if val_flux is not None:
                n_mb_v   = (N_VAL + cfg.MINI_BATCH_SIZE - 1) // cfg.MINI_BATCH_SIZE
                val_accum = 0.0
                val_mrad_accum = 0.0
                with torch.no_grad():
                    for mbv in range(n_mb_v):
                        sv  = mbv * cfg.MINI_BATCH_SIZE
                        ev  = min(sv + cfg.MINI_BATCH_SIZE, N_VAL)
                        msv = ev - sv
                        mbr_v = val_rays[sv:ev];    mbt_v = val_target_mask[sv:ev]
                        mbg_v = val_centroids[sv:ev]; mba_v = _one_hot_active(hel_idx, msv, n_hel, device)
                        mbg_flux_v = val_flux[sv:ev]
                        mbm_v = val_motor_pos[sv:ev]

                        # Blocking: neighbour surfaces first (helper activates
                        # the whole group), then one-hot activate + align.
                        _nb_surfaces_v = (
                            aimed_neighbour_surfaces(
                                hg, scenario, mbr_v[0], int(mbt_v[0].item()), device,
                                target_index_override=_bt_override,
                                fixed_tilt_rows=_fixed_tilt_rows, fixed_tilt=_fixed_tilt,
                                random_mix_rows=_random_mix_rows, random_mix_seed=_random_mix_seed,
                            )
                            if blocking else None
                        )
                        hg.activate_heliostats(active_heliostats_mask=mba_v, device=device)
                        _bpd_v = kinematic._base_position_deviation
                        _rep_v = _bpd_v.repeat_interleave(mba_v, dim=0)
                        _pad_v = torch.zeros(_rep_v.shape[0], 1, device=device)
                        kinematic.active_heliostat_positions = (
                            kinematic.active_heliostat_positions + torch.cat([_rep_v, _pad_v], dim=1)
                        )
                        _s2_align(mba_v, mbm_v)
                        _set_sun_rows(mbr_v)
                        rt_v = HeliostatRayTracer(
                            scenario=scenario, heliostat_group=hg,
                            blocking_active=False, world_size=1, rank=0,
                            batch_size=max(8, msv), random_seed=42,
                        )
                        if blocking and _nb_surfaces_v is not None:
                            rt_v.blocking_active = True
                            rt_v.blocking_heliostat_surfaces_active = _nb_surfaces_v
                            with exact_blocking():
                                fl_v, _, _, _ = rt_v.trace_rays(
                                    incident_ray_directions=mbr_v,
                                    active_heliostats_mask=mba_v,
                                    target_area_indices=mbt_v,
                                    device=device,
                                )
                        else:
                            fl_v, _, _, _ = rt_v.trace_rays(
                                incident_ray_directions=mbr_v,
                                active_heliostats_mask=mba_v,
                                target_area_indices=mbt_v,
                                device=device,
                            )
                        sidx_v = rt_v.get_sampler_indices()
                        fl_v_proc = preprocess_predicted_flux(
                            fl_v, float(getattr(cfg, "PREDICTED_FLUX_BLUR_SIGMA", 0.0)),
                            int(getattr(cfg, "PREDICTED_FLUX_DENOISE_ROUNDS", 0)),
                        )
                        if _s2_contour:
                            lps_v, _ = contour_loss_fn(
                                prediction=fl_v_proc,
                                gt_contours=gt_val_contour.contours[sv:ev][sidx_v],
                                gt_distance_maps=gt_val_contour.distance_maps[sv:ev][sidx_v],
                                gt_com_enu=gt_val_contour.com_enu[sv:ev][sidx_v],
                                target_area_indices=mbt_v[sidx_v],
                                bitmap_resolution=rt_v.bitmap_resolution,
                                solar_tower=scenario.solar_tower,
                                device=device,
                                gt_centroid_full=mbg_v[sidx_v],
                            )
                            # COM-accuracy for monitoring / scheduler / guardrail
                            # (thesis §5): centroid error of the same traced flux.
                            lps_foc_v = focal_spot_loss_fn(
                                prediction=fl_v_proc,
                                ground_truth=mbg_v[sidx_v],
                                target_area_indices=mbt_v[sidx_v],
                                bitmap_resolution=rt_v.bitmap_resolution,
                            )
                            val_mrad_accum += (
                                (lps_foc_v.clamp(min=0).sqrt() / hel_dist_m * 1000.0)
                                .mean().item() * (msv / N_VAL)
                            )
                        elif _s2_pixel:
                            lps_v = pixel_loss_fn(
                                prediction=fl_v_proc,
                                ground_truth_flux=mbg_flux_v[sidx_v],
                            )
                        elif _s2_pixel_hybrid:
                            lps_v = pixel_hybrid_loss_fn(
                                prediction=fl_v_proc,
                                gt_centroid=mbg_v[sidx_v],
                                gt_flux=mbg_flux_v[sidx_v],
                                target_area_indices=mbt_v[sidx_v],
                                bitmap_resolution=rt_v.bitmap_resolution,
                                focal_scale=_ph_focal_scale,
                                pixel_scale=_ph_pixel_scale,
                            )
                        elif _s2_ot:
                            _ot_dims_v = _ot_target_dimensions(mbt_v[sidx_v])
                            lps_image_v = _ot_loss_fn(
                                prediction=fl_v_proc,
                                ground_truth_flux=mbg_flux_v[sidx_v],
                                target_dimensions=_ot_dims_v,
                            )
                            _origins_v = kinematic.active_heliostat_positions[:, :3][sidx_v]
                            lps_aim_v = _s2_fallback_fn(
                                mbm_v[sidx_v], mbr_v[sidx_v], mbg_v[sidx_v],
                                _origins_v, kinematic, device,
                            )
                            _diag2_v = _ot_dims_v.square().sum(dim=-1).clamp_min(1e-12)
                            lps_aim_v = lps_aim_v * (
                                4.0 * hel_dist_m**2 / _diag2_v
                            )
                            lps_v = (
                                (1.0 - _ot_aim_weight) * lps_image_v
                                + _ot_aim_weight * lps_aim_v
                            )
                        elif _s2_projection:
                            lps_image_v = _projection_loss_fn(
                                prediction=fl_v_proc,
                                ground_truth_flux=mbg_flux_v[sidx_v],
                            )
                            _projection_dims_v = _projection_target_dimensions(
                                mbt_v[sidx_v]
                            )
                            _origins_v = kinematic.active_heliostat_positions[
                                :, :3
                            ][sidx_v]
                            lps_aim_v = _s2_fallback_fn(
                                mbm_v[sidx_v],
                                mbr_v[sidx_v],
                                mbg_v[sidx_v],
                                _origins_v,
                                kinematic,
                                device,
                            )
                            _projection_diag2_v = (
                                _projection_dims_v.square()
                                .sum(dim=-1)
                                .clamp_min(1e-12)
                            )
                            lps_aim_v = lps_aim_v * (
                                4.0 * hel_dist_m**2 / _projection_diag2_v
                            )
                            lps_v = (
                                (1.0 - _projection_aim_weight) * lps_image_v
                                + _projection_aim_weight * lps_aim_v
                            )
                        elif _s2_com_vector:
                            lps_v = com_vector_loss_fn(
                                prediction=fl_v_proc,
                                ground_truth=mbg_v[sidx_v],
                                origins=kinematic.active_heliostat_positions[:, :3][sidx_v],
                                target_area_indices=mbt_v[sidx_v],
                                bitmap_resolution=rt_v.bitmap_resolution,
                            )
                        else:
                            lps_v = focal_spot_loss_fn(
                                prediction=fl_v_proc,
                                ground_truth=mbg_v[sidx_v],
                                target_area_indices=mbt_v[sidx_v],
                                bitmap_resolution=rt_v.bitmap_resolution,
                            )
                            # lps_v is the squared focal-spot miss [m^2]: report it as mrad.
                            val_mrad_accum += (
                                lps_v.detach().clamp_min(0).sqrt().mean().item()
                                * 1000.0 / hel_dist_m * (msv / N_VAL)
                            )
                        if _s2_contour:
                            _reduced_v = _contour_reduce(lps_v)
                        elif _s2_ot:
                            _reduced_v = _ot_reduce(lps_v)
                        elif _s2_projection:
                            _reduced_v = _projection_reduce(lps_v)
                        elif _s2_pixel or _s2_pixel_hybrid:
                            _reduced_v = lps_v.mean()
                        elif _s2_com_vector:
                            _reduced_v = _com_vector_reduce(lps_v)
                        else:
                            _reduced_v = _s2_reduce(lps_v)
                        val_accum += _reduced_v.item() * (msv / N_VAL)
                s2_val_loss = val_accum
                if _s2_contour or STAGE2_LOSS_IS_FOCAL:
                    s2_val_mrad = val_mrad_accum
                stage2_val_history.append(s2_val_loss)

            # Contour mode monitors the val COM-accuracy in mrad (thesis §5) —
            # the raw contour loss is not comparable across guardrail switches.
            if _s2_contour and s2_val_mrad is not None:
                monitor = s2_val_mrad
            elif s2_val_loss is not None:
                monitor = s2_val_loss
            else:
                monitor = loss_accum.item()
            if isinstance(scheduler_s2, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler_s2.step(monitor)
            else:  # fixed schedule (STAGE2_SCHEDULE="cosine"): one step per epoch
                scheduler_s2.step()

            # Guardrail state update (with hysteresis to avoid flapping). On every
            # transition the Adam state is reset: moments accumulated under the
            # OTHER loss otherwise keep pushing its direction for ~1/(1-β₁)
            # epochs and the fallback cannot actually rescue the heliostat.
            if _s2_contour and _theta_guard is not None and s2_val_mrad is not None:
                if not _guardrail_on and s2_val_mrad > _theta_guard:
                    _guardrail_on = True
                    optimizer_s2.state.clear()
                    log.info(
                        f"S2 epoch {epoch}: GUARDRAIL TRIPPED — val centroid "
                        f"{s2_val_mrad:.2f} mrad > θ_guard {_theta_guard:.2f}; "
                        f"falling back to ForwardAimLoss (optimizer state reset)"
                    )
                elif _guardrail_on and s2_val_mrad <= 0.8 * _theta_guard:
                    _guardrail_on = False
                    optimizer_s2.state.clear()
                    log.info(
                        f"S2 epoch {epoch}: guardrail released — val centroid "
                        f"{s2_val_mrad:.2f} mrad ≤ 0.8·θ_guard; back to contour "
                        f"loss (optimizer state reset)"
                    )

            if (
                _s2_pixel
                or _s2_pixel_hybrid
                or _s2_ot
                or _s2_projection
            ) and n_empty_rescued:
                log.info(f"S2 epoch {epoch}: {n_empty_rescued} empty-flux "
                         f"sample(s) rescued with ForwardAimLoss")

            if _s2_contour:
                if n_empty_rescued:
                    log.info(f"S2 epoch {epoch}: {n_empty_rescued} empty-flux "
                             f"sample(s) rescued with ForwardAimLoss")
                stage2_comp_history.append({
                    "coarse":  comp_accum["coarse"] if not _guard_this_epoch else None,
                    "fine":    comp_accum["fine"] if not _guard_this_epoch else None,
                    "gravity": comp_accum["gravity"] if not _guard_this_epoch else None,
                    "guardrail": int(_guard_this_epoch),
                    "n_empty_rescued": n_empty_rescued,
                    "val_centroid_mrad": s2_val_mrad,
                })

            # STAGE2_BEST_MIN_EPOCH: ignore earlier epochs when picking the best one, so
            # a lucky dip on a small val set early in training cannot be kept.
            if monitor < best_s2_loss and epoch >= getattr(cfg, "STAGE2_BEST_MIN_EPOCH", 1):
                best_s2_loss = monitor
                best_s2_epoch = epoch
                best_s2_params = {
                    "translation": kinematic.translation_deviation_parameters.clone().detach(),
                    "rotation":    kinematic.rotation_deviation_parameters.clone().detach(),
                    "act_angle":   kinematic.actuators.optimizable_parameters.clone().detach(),
                    "act_offset":  kinematic.actuators.non_optimizable_parameters.clone().detach(),
                    "base_pos":    kinematic._base_position_deviation.clone().detach(),
                }

            stage2_epoch_seconds.append(time.time() - _t_ep)
            _append_epoch_log(pathlib.Path(output_dir) / "epoch_log.csv", {
                "stage": 2, "epoch": epoch,
                "epoch_seconds": round(time.time() - _t_ep, 3),
                "elapsed_min": round((time.time() - t_start) / 60.0, 3),
                "train_loss": stage2_history[-1] if stage2_history else None,
                "val_loss": s2_val_loss,
                "train_mrad": None,
                "val_mrad": s2_val_mrad,
                "lr": max(g["lr"] for g in optimizer_s2.param_groups),
            })

            _es_pat = int(getattr(cfg, "EARLY_STOP_PATIENCE", 0))
            if _es_pat > 0 and s2_val_mrad is not None:
                if s2_val_mrad < _es2_ref - float(getattr(cfg, "EARLY_STOP_MIN_DELTA_MRAD", 0.1)):
                    _es2_ref, _es2_epoch = s2_val_mrad, epoch
                if epoch - _es2_epoch >= _es_pat:
                    log.info(f"Stage 2 early stop at epoch {epoch}: no {getattr(cfg, 'EARLY_STOP_MIN_DELTA_MRAD', 0.1)} mrad "
                             f"gain in {_es_pat} epochs (val centroid {s2_val_mrad:.3f} mrad)")
                    stage2_stopped_epoch = epoch
                    break

        if best_s2_params is not None:
            kinematic.translation_deviation_parameters.data.copy_(best_s2_params["translation"])
            kinematic.rotation_deviation_parameters.data.copy_(best_s2_params["rotation"])
            kinematic.actuators.optimizable_parameters.data.copy_(best_s2_params["act_angle"])
            kinematic.actuators.non_optimizable_parameters.data.copy_(best_s2_params["act_offset"])
            kinematic._base_position_deviation = best_s2_params["base_pos"].clone().requires_grad_(True)
            _mon_name = "val centroid mrad" if _s2_contour else "loss"
            log.info(f"Restored best Stage 2 params ({_mon_name}={best_s2_loss:.6f})")

        # Persist the post-Stage-2 state with the same schema as the Stage-1
        # checkpoint, so a later run can load it via `stage1_checkpoint=` and
        # continue straight into another Stage-2-shaped stage (e.g. a contour-loss
        # "Stage 3" refinement seeded from a converged focal-spot optimum).
        torch.save(
            {
                "heliostat_id": heliostat_id,
                "translation": kinematic.translation_deviation_parameters.detach().cpu(),
                "rotation":    kinematic.rotation_deviation_parameters.detach().cpu(),
                "act_angle":   kinematic.actuators.optimizable_parameters.detach().cpu(),
                "act_offset":  kinematic.actuators.non_optimizable_parameters.detach().cpu(),
                "base_pos":    kinematic._base_position_deviation.detach().cpu(),
            },
            output_dir / "stage2_checkpoint.pt",
        )
        log.info(f"Stage-2 checkpoint saved: {output_dir / 'stage2_checkpoint.pt'}")
        t_s2_min = (time.time() - t_s2) / 60.0
        log.info(f"Stage 2 done in {t_s2_min:.1f} min. Final loss={stage2_history[-1]:.6f}")
        if _per_sample_sun:
            log.info(f"Per-sample sun: {len(_sun_matched)} of {len(_sun_seen)} traced samples used their own width")

        # Full-resolution per-epoch Stage-2 loss/LR — always written (unlike the
        # ray-traced TRAIN-set trail captures in convergence_history.csv, which are
        # gated by PLOT_EVERY). val_accum above already ray-traces the val set every
        # epoch for the scheduler, so this costs nothing extra to persist.
        with open(output_dir / "stage2_epoch_history.csv", "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["epoch", "train_loss", "val_loss", "lr"])
            for i in range(len(stage2_history)):
                writer.writerow([
                    i + 1,
                    stage2_history[i],
                    stage2_val_history[i] if i < len(stage2_val_history) else "",
                    stage2_lr_history[i] if i < len(stage2_lr_history) else "",
                ])

        s2_eval = _eval_test(
            scenario, hg,
            test_rays, test_active_mask, test_target_mask, test_centroids, test_motor_pos,
            hel_dist_m, cfg, device, "After Stage 2", hel_idx=hel_idx, blocking=blocking,
            fixed_tilt_rows=_fixed_tilt_rows, fixed_tilt=_fixed_tilt,
            nominal_snapshot=nominal_snapshot, pert_tensors=pert_tensors,
        )

    total_min = (time.time() - t_start) / 60.0

    # Cross-mode evaluation (multi-heliostat neighbourhood scenarios only): the
    # SAME trained parameters scored with the OPPOSITE blocking setting. This
    # separates "error the model could not fit" from "bias it never saw (A0) /
    # never had to absorb (A1)" — the core Experiment-S comparison, at the cost
    # of one extra test-set forward pass.
    s2_eval_cross = None
    if n_hel > 1:
        s2_eval_cross = _eval_test(
            scenario, hg,
            test_rays, test_active_mask, test_target_mask, test_centroids, test_motor_pos,
            hel_dist_m, cfg, device,
            f"After Stage 2 (cross: blocking {'on' if not blocking else 'off'})",
            hel_idx=hel_idx, blocking=not blocking,
            fixed_tilt_rows=_fixed_tilt_rows, fixed_tilt=_fixed_tilt,
        )

    # ------------------------------------------------------------------ #
    # 9. Save outputs                                                      #
    # ------------------------------------------------------------------ #


    results = {
        "heliostat_id":    heliostat_id,
        "hel_dist_m":      hel_dist_m,
        "n_train":         N_TRAIN,
        "n_val":           N_VAL,
        "n_test":          N_TEST,
        "total_time_min":  total_min,
        # Whether Stage 2 actually executed. When it does not, ``after_stage2`` is a
        # copy of ``after_stage1`` — which reads as "Stage 2 ran and achieved nothing"
        # unless consumers can tell the difference. Downstream plots/tables label
        # themselves from this flag.
        "stage2_ran":      bool(s2_eval is not s1_eval),
        "stage1_stopped_epoch": stage1_stopped_epoch,
        "stage2_stopped_epoch": stage2_stopped_epoch,
        "convergence": {
            "stage1_epochs_run": len(stage1_history),
            "stage2_epochs_run": len(stage2_history),
            "stage1_early_stopped": stage1_stopped_epoch is not None,
            "stage2_early_stopped": stage2_stopped_epoch is not None,
            "stage1_best_epoch": best_s1_epoch,
            "stage1_best_val_mrad": (None if best_s1_epoch is None else best_s1_mrad),
            "stage2_best_epoch": best_s2_epoch,
            "stage2_best_val_monitor": (None if best_s2_epoch is None else best_s2_loss),
            "stage1_final_train_loss": stage1_history[-1] if stage1_history else None,
            "stage1_final_val_loss": stage1_val_history[-1] if stage1_val_history else None,
            "stage2_final_train_loss": stage2_history[-1] if stage2_history else None,
            "stage2_final_val_loss": stage2_val_history[-1] if stage2_val_history else None,
        },
        "timing": {
            "setup_and_data_load_min": round((_t_data_loaded - t_start) / 60.0, 3),
            "stage1_min": round(locals().get("t_s1_min") or 0.0, 3),
            "stage2_min": round(locals().get("t_s2_min") or 0.0, 3),
            "evaluation_and_other_min": round(
                total_min - (_t_data_loaded - t_start) / 60.0
                - (locals().get("t_s1_min") or 0.0) - (locals().get("t_s2_min") or 0.0), 3),
            "total_min": round(total_min, 3),
            "stage1_median_epoch_seconds": (
                float(np.median(stage1_epoch_seconds)) if stage1_epoch_seconds else None),
            "stage2_median_epoch_seconds": (
                float(np.median(stage2_epoch_seconds)) if stage2_epoch_seconds else None),
            "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
        },
        "stage1_loss":     _s1_loss_label,
        # Experiment-S context: whether THIS run traced with blocking, and the
        # same final parameters scored under the opposite setting (multi-hel only).
        "blocking":        bool(blocking),
        "pre_training":    _mrad_stats(pre_eval),
        "after_stage1":    _mrad_stats(s1_eval),
        "after_stage2":    _mrad_stats(s2_eval),
        "after_stage2_cross_blocking": (
            {"eval_blocking": not blocking, **_mrad_stats(s2_eval_cross)}
            if s2_eval_cross is not None else None
        ),
        # Per-sample test errors — kept in JSON so plots (ECDFs, paired A0-vs-A1
        # scatters, per-sample error-vs-blocked-fraction) never need a rerun.
        "per_sample_test": {
            "pre_centroid_mrad":    pre_eval["errs_centroid_mrad"].tolist(),
            "pre_direction_mrad":   pre_eval["errs_direction_mrad"].tolist(),
            "s1_centroid_mrad":     s1_eval["errs_centroid_mrad"].tolist(),
            "s1_direction_mrad":    s1_eval["errs_direction_mrad"].tolist(),
            "s2_centroid_mrad":     s2_eval["errs_centroid_mrad"].tolist(),
            "s2_direction_mrad":    s2_eval["errs_direction_mrad"].tolist(),
            "s2_cross_centroid_mrad": (
                s2_eval_cross["errs_centroid_mrad"].tolist()
                if s2_eval_cross is not None else None
            ),
            "s2_cross_direction_mrad": (
                s2_eval_cross["errs_direction_mrad"].tolist()
                if s2_eval_cross is not None else None
            ),
        },
    }
    with open(output_dir / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)

    # Kinematic parameters (final) — the studied heliostat's row only.
    kin_params = {
        "rotation_dev_rad":       kinematic.rotation_deviation_parameters.detach().cpu()[hel_idx].tolist(),
        "actuator_angle_dev_rad": (
            kinematic.actuators.optimizable_parameters[:, indices.actuator_initial_angle, :]
            - init_angle
        ).detach().cpu()[hel_idx].tolist(),
        "actuator_offset_dev_m":  (
            kinematic.actuators.non_optimizable_parameters[:, indices.actuator_offset, :]
            - init_offset
        ).detach().cpu()[hel_idx].tolist(),
        "actuator_stroke_dev_m":  (
            kinematic.actuators.optimizable_parameters[:, indices.actuator_initial_stroke_length, :]
            - init_stroke
        ).detach().cpu()[hel_idx].tolist(),
        "pivot_radius_dev_m":     (
            kinematic.actuators.non_optimizable_parameters[:, indices.actuator_pivot_radius, :]
            - init_pivot
        ).detach().cpu()[hel_idx].tolist(),
        "translation_dev_m":      kinematic.translation_deviation_parameters.detach().cpu()[hel_idx].tolist(),
        "base_position_dev_m":    kinematic._base_position_deviation.detach().cpu()[hel_idx].tolist()
                                  if hasattr(kinematic, "_base_position_deviation") else [0.0, 0.0, 0.0],
    }
    with open(output_dir / "kinematic_parameters.json", "w") as fh:
        json.dump(kin_params, fh, indent=2)

    log.info(f"Outputs saved to {output_dir}")
    log.info(f"Total time: {total_min:.1f} min")
    return results
