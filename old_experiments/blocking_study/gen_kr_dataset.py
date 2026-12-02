"""Synthetic datasets for the loss-comparison KR training study (M0-M4).

Three variants per heliostat, all from the same true parameters theta* and the same real PAINT
sun positions / aim targets, so the only difference is the optics of the truth world:

    defl_block   deflectometry surface, blocking ON   -> conditions M0, M1, M2
    defl_free    deflectometry surface, blocking OFF  -> condition M3
    ideal_free   ideal surface,         blocking OFF  -> condition M4

Passive neighbours are aimed at the RECEIVER for that sample's sun position (normal plant
operation: the field tracks the receiver while the studied heliostat is pointed at a calibration
target). `train.py` reproduces this with cfg.BLOCKER_TARGET_NAME = "receiver".

theta* is a random perturbation of the nominal kinematics, sampled once per heliostat with a
fixed seed and stored next to the datasets, so every variant and every condition shares it.

Output format matches generate_dataset.py / generate_blocking_dataset.py, so train.py reads it
unchanged: <root>/<variant>/dataset/{train,val,test}/<HID>/<idx:04d>/{calibration_properties.json,
flux_image.png} plus dataset/perturbations.json.

Usage
-----
    python gen_kr_dataset.py BA72 --variant defl_block
    python gen_kr_dataset.py BA72 BE25 --all-variants --rays 100
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time

import h5py
import numpy as np
import torch
from PIL import Image

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.io.paint_calibration_parser import PaintCalibrationDataParser  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.scenario.scenario import Scenario  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

from blocking_utils import aimed_neighbour_surfaces, one_hot_mask  # noqa: E402
from brute_blocking import exact_blocking  # noqa: E402
from be25_centroid_scatter_no_blocking import (  # noqa: E402
    apply_sunshape, calibrated_sunshape_std_mrad,
)

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]
PAINT_DIR = _ROOT / "datasets" / "paint"
BENCHMARK = "benchmark_split-balanced_train-50_validation-10"
SCENARIO_ROOT = _ROOT / "scenarios" / "neighbourhoods"
DATASET_ROOT = _ROOT / "datasets" / "synthetic" / "kr_loss_study"
SURFACE_POINTS_PER_FACET = 25
GENERATE_SEED = 7
PERTURB_SEED = 20260918
MIN_ACTIVE_PIXEL_PERCENT = 2.0
BLOCKER_TARGET = "receiver"
VARIANTS = {  # name -> (surface, blocking)
    "defl_block": ("real", True),
    "defl_free": ("real", False),
    "ideal_free": ("ideal", False),
}
_PAINT_SPLITS = {"train": "train", "validation": "val", "test": "test"}

# Perturbation magnitudes, matching datasets/synthetic/balanced_dataset (uniform +-bound).
PERTURB_BOUNDS = {
    "rotation": 5.0e-3,          # rad, joint tilts [4]
    "translation": 0.05,         # m, joint/concentrator translations [9]
    "actuator_angle": 5.0e-3,    # rad [2]
    "actuator_stroke": 0.0,      # m [2] (frozen, as in the balanced dataset)
    "actuator_offset": 5.0e-3,   # m [2]
    "base_position": 0.1,        # m [3]
}
_PERT_SHAPES = {"rotation": 4, "translation": 9, "actuator_angle": 2,
                "actuator_stroke": 2, "actuator_offset": 2, "base_position": 3}
_PERT_JSON_KEYS = {"rotation": "rotation_rad", "translation": "translation_m",
                   "actuator_angle": "actuator_angle_rad", "actuator_stroke": "actuator_stroke_m",
                   "actuator_offset": "actuator_offset_m", "base_position": "base_position_m"}


def sample_perturbation(heliostat_id: str) -> dict[str, list[float]]:
    """theta* offset for one heliostat, reproducible from its name and the fixed seed."""
    seed = PERTURB_SEED + (abs(hash(heliostat_id)) % 100_000)
    rng = np.random.default_rng(seed)
    return {k: (rng.uniform(-PERTURB_BOUNDS[k], PERTURB_BOUNDS[k], _PERT_SHAPES[k])).tolist()
            for k in _PERT_SHAPES}


def load_perturbations(root: pathlib.Path, heliostat_id: str) -> dict:
    """Shared across variants: sample once, then reuse from disk."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "perturbations.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    if heliostat_id not in data:
        pert = sample_perturbation(heliostat_id)
        data[heliostat_id] = {_PERT_JSON_KEYS[k]: v for k, v in pert.items()}
        path.write_text(json.dumps(data, indent=2))
    return {k: data[heliostat_id][_PERT_JSON_KEYS[k]] for k in _PERT_SHAPES}


def apply_perturbation(kinematic, pert: dict, hel_idx: int, device) -> torch.Tensor:
    from artist.util import indices
    k = kinematic
    t = lambda key: torch.tensor(pert[key], dtype=torch.float32, device=device)  # noqa: E731
    k.rotation_deviation_parameters.data[hel_idx] += t("rotation")
    k.translation_deviation_parameters.data[hel_idx] += t("translation")
    k.actuators.optimizable_parameters.data[hel_idx, indices.actuator_initial_angle, :] += t("actuator_angle")
    k.actuators.optimizable_parameters.data[hel_idx, indices.actuator_initial_stroke_length, :] += t("actuator_stroke")
    k.actuators.non_optimizable_parameters.data[hel_idx, indices.actuator_offset, :] += t("actuator_offset")
    base = torch.zeros(k.rotation_deviation_parameters.shape[0], 3, device=device)
    base[hel_idx] = t("base_position")
    return base


def load_pool(heliostat_id: str, hg, scenario, device):
    """Real sun directions, targets and measured focal spots for one heliostat, splits pooled."""
    from utils.evaluation import build_heliostat_data_mapping
    parser = PaintCalibrationDataParser()
    rays, targets, spots, boundaries, offset = [], [], [], {}, 0
    for paint_split, our_split in _PAINT_SPLITS.items():
        mapping = build_heliostat_data_mapping(
            benchmark_csv=PAINT_DIR / "splits" / f"{BENCHMARK}.csv",
            calibration_properties_dir=PAINT_DIR / BENCHMARK / "calibration_properties",
            flux_image_dir=PAINT_DIR / BENCHMARK / "flux_image",
            split=paint_split,
        )
        mapping = [m for m in mapping if m[0] == heliostat_id]
        if not mapping:
            raise RuntimeError(f"{heliostat_id} not in {BENCHMARK} {paint_split}")
        n = len(mapping[0][1])
        _, fs, r, _, _, tm = parser.parse_data_for_reconstruction(
            heliostat_data_mapping=mapping, heliostat_group=hg, scenario=scenario, device=device)
        rays.append(r)
        targets.append(tm)
        spots.append(fs)
        boundaries[our_split] = (offset, offset + n)
        offset += n
    return torch.cat(rays), torch.cat(targets), boundaries, torch.cat(spots)


def generate(heliostat_id: str, variant: str, device, n_rays: int, force: bool = False,
             aim_mode: str = "centre") -> dict:
    """aim_mode: where theta*'s true axis is aimed for each sample.

    "centre"  target centre (the loss study; a 'perfect controller', every axis dead centre)
    "real"    the measured centroid of the real PAINT sample this synthetic one is built from,
              so the spots spread over the target exactly as the heliostat's real ones do
    """
    if aim_mode not in ("centre", "real"):
        raise ValueError(aim_mode)
    surface, blocking = VARIANTS[variant]
    out_root = DATASET_ROOT / variant / "dataset"
    if (out_root / "train" / heliostat_id).exists() and not force:
        log.info(f"[SKIP] {heliostat_id}/{variant} exists")
        return {"heliostat_id": heliostat_id, "variant": variant, "skipped": True}

    path = SCENARIO_ROOT / heliostat_id / ("scenario.h5" if surface == "real" else "scenario_ideal_matched.h5")
    if not path.exists():
        raise FileNotFoundError(path)
    with h5py.File(path) as fh:
        scenario = Scenario.load_scenario_from_hdf5(
            scenario_file=fh, device=device,
            number_of_surface_points_per_facet=torch.tensor(
                [SURFACE_POINTS_PER_FACET, SURFACE_POINTS_PER_FACET]))
    scenario.set_number_of_rays(n_rays)
    sunshape = calibrated_sunshape_std_mrad(heliostat_id)
    if sunshape is None:
        raise RuntimeError(f"{heliostat_id}: no calibrated sunshape")
    apply_sunshape(scenario, n_rays, sunshape, device)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    hel_idx = hg.names.index(heliostat_id)
    n_hel = hg.number_of_heliostats

    pool_rays, pool_targets, boundaries, pool_spots = load_pool(heliostat_id, hg, scenario, device)
    pert = load_perturbations(DATASET_ROOT, heliostat_id)
    base_pos = apply_perturbation(kin, pert, hel_idx, device)
    receiver_index = scenario.solar_tower.target_name_to_index[BLOCKER_TARGET]
    index_to_name = {v: k for k, v in scenario.solar_tower.target_name_to_index.items()}

    records, t0 = [], time.time()
    for i in range(pool_rays.shape[0]):
        sun, tgt = pool_rays[i:i + 1], pool_targets[i:i + 1]
        tgt_index = int(tgt.item())
        aim = (pool_spots[i:i + 1].clone() if aim_mode == "real"
               else scenario.solar_tower.get_centers_of_target_areas(tgt, device=device))
        surfaces = aimed_neighbour_surfaces(
            hg, scenario, pool_rays[i], tgt_index, device,
            target_index_override=receiver_index) if blocking else None

        mask = one_hot_mask(hel_idx, 1, n_hel, device)
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        pad = torch.zeros(1, 1, device=device)
        kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
            [base_pos[hel_idx:hel_idx + 1, :3], pad], dim=1)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim, incident_ray_directions=sun,
            active_heliostats_mask=mask, device=device)
        m_c = kin.active_motor_positions.detach().clone()[0]

        tracer = HeliostatRayTracer(scenario=scenario, heliostat_group=hg, blocking_active=False,
                                    world_size=1, rank=0, batch_size=1, random_seed=GENERATE_SEED)
        if blocking:
            tracer.blocking_active = True
            tracer.blocking_heliostat_surfaces_active = surfaces
        with exact_blocking():
            flux, _, _, bf = tracer.trace_rays(
                incident_ray_directions=sun, active_heliostats_mask=mask,
                target_area_indices=tgt, device=device)
        centroid = bitmap_coordinates_to_target_coordinates(
            bitmap_coordinates=get_center_of_mass(bitmaps=flux, device=device),
            bitmap_resolution=tracer.bitmap_resolution, solar_tower=scenario.solar_tower,
            target_area_indices=tgt, device=device)[0]

        active = float((flux[0] > 0).sum()) / flux[0].numel() * 100.0
        rec = {"pool_index": i, "split": next(sp for sp, (s, e) in boundaries.items() if s <= i < e),
               "target_name": index_to_name.get(tgt_index, str(tgt_index)),
               "blocked_fraction": float(1.0 - bf.item()) if blocking else 0.0,
               "active_pixel_percent": active, "saved": active >= MIN_ACTIVE_PIXEL_PERCENT}
        if rec["saved"]:
            rec["calibration"] = {"target_area_index": tgt_index,
                                  "incident_ray_direction": pool_rays[i].cpu().tolist(),
                                  "focal_spot_enu": centroid.cpu().tolist(),
                                  "motor_position": m_c.cpu().tolist(),
                                  "aim_point_enu": aim[0].cpu().tolist()}
            rec["_flux"] = flux[0].cpu().float().numpy()
        records.append(rec)
        if (i + 1) % 25 == 0:
            log.info(f"  {heliostat_id}/{variant} {i + 1}/{pool_rays.shape[0]} "
                     f"blocked={rec['blocked_fraction'] * 100:.0f}% ({time.time() - t0:.0f}s)")

    n_saved, per_split = 0, {}
    for our_split, (s, e) in boundaries.items():
        out_split = out_root / our_split / heliostat_id
        out_split.mkdir(parents=True, exist_ok=True)
        idx = 0
        for rec in records[s:e]:
            if not rec["saved"]:
                continue
            d = out_split / f"{idx:04d}"
            d.mkdir(exist_ok=True)
            (d / "calibration_properties.json").write_text(json.dumps(rec["calibration"], indent=2))
            fl = rec.pop("_flux")
            m = fl.max()
            img = (fl / m * 255).clip(0, 255).astype(np.uint8) if m > 1e-12 else np.zeros_like(fl, np.uint8)
            Image.fromarray(img, mode="L").save(d / "flux_image.png")
            idx += 1
        per_split[our_split] = idx
        n_saved += idx
    # train.py reads perturbations.json from the dataset dir
    shared = json.loads((DATASET_ROOT / "perturbations.json").read_text())
    (out_root / "perturbations.json").write_text(json.dumps(shared, indent=2))

    blocked = np.array([r["blocked_fraction"] for r in records])
    summary = {"heliostat_id": heliostat_id, "variant": variant, "surface": surface,
               "blocking": blocking, "blocker_target": BLOCKER_TARGET if blocking else None,
               "n_rays": n_rays, "sunshape_mrad": sunshape, "n_saved": n_saved,
               "aim_mode": aim_mode,
               "per_split_saved": per_split, "minutes": (time.time() - t0) / 60.0,
               "blocked_fraction": {"mean": float(blocked.mean()), "max": float(blocked.max())}}
    (out_root / f"generation_{heliostat_id}.json").write_text(json.dumps(summary, indent=2))
    log.info(f"{heliostat_id}/{variant}: saved {n_saved} samples {per_split}, "
             f"blocked mean {blocked.mean() * 100:.1f}% max {blocked.max() * 100:.1f}%, "
             f"{summary['minutes']:.1f} min")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("heliostat_ids", nargs="+")
    ap.add_argument("--variant", choices=sorted(VARIANTS))
    ap.add_argument("--all-variants", action="store_true")
    ap.add_argument("--rays", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    variants = sorted(VARIANTS) if args.all_variants else [args.variant]
    if variants == [None]:
        ap.error("--variant or --all-variants required")
    device = get_device()
    for hid in args.heliostat_ids:
        for v in variants:
            generate(hid, v, device, args.rays, args.force)


if __name__ == "__main__":
    main()
