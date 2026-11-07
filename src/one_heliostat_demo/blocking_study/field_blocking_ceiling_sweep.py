"""How bad can blocking get, for one heliostat's own real geometric neighbours?

Field-ready generalization of `be25_blocking_ceiling_sweep.py`: same "realistic
vs. theoretical vs. stowed" measurement, but loads the heliostat's OWN
`scenarios/neighbourhoods/<ID>/scenario.h5` (real deflectometry for the
studied heliostat, built by `build_neighbourhood_scenario.py`; idealized
blockers -- only their silhouette matters for blocking) instead of
`validate_blocking_flux.load_context()`'s full-field scenario, which only
carries real deflectometry for AY36 and would silently idealize every other
heliostat studied through it.

Sample count and tilt-steps are reduced by default (vs. the original
99-sample / 21-tilt-step BE25 run) to keep a 64-heliostat field sweep
tractable; bump both back up for a single-heliostat deep dive.

Usage
-----
    python field_blocking_ceiling_sweep.py BE25
    python field_blocking_ceiling_sweep.py AA24 --n-samples 15 --tilt-steps 11
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_sh = _src / "one_heliostat_demo" / "single_heliostat"
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import set_logger_config  # noqa: E402

from blocking_utils import (  # noqa: E402
    aimed_neighbour_surfaces,
    blocker_rotation_facing_direction,
    blocker_rotation_for_sun,
    manually_rotated_surfaces,
    one_hot_mask,
)
from brute_blocking import exact_blocking  # noqa: E402
from validate_blocking_flux import identify_blockers, load_train_sun_positions  # noqa: E402
from train import _load_scenario  # noqa: E402
from field_centroid_scatter_no_blocking import _ensure_calibration  # noqa: E402
from be25_centroid_scatter_no_blocking import ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, apply_sunshape  # noqa: E402

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]
NEIGHBOURHOODS_DIR = _ROOT / "scenarios" / "neighbourhoods"
TARGET_NAME = "solar_tower_juelich_lower"


def _trace(scenario, hg, hel_idx, sun, target_index, aim_point, surfaces, device, seed=7):
    n_hel = hg.number_of_heliostats
    mask = one_hot_mask(hel_idx, 1, n_hel, device)
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim_point.view(1, 4), incident_ray_directions=sun.view(1, 4),
            active_heliostats_mask=mask, device=device,
        )
        ray_tracer = HeliostatRayTracer(
            scenario=scenario, heliostat_group=hg, blocking_active=False,
            world_size=1, rank=0, batch_size=1, random_seed=seed,
        )
        ray_tracer.blocking_active = True
        ray_tracer.blocking_heliostat_surfaces_active = surfaces.to(device)
        with exact_blocking():
            flux, _, _, bf = ray_tracer.trace_rays(
                incident_ray_directions=sun.view(1, 4), active_heliostats_mask=mask,
                target_area_indices=torch.tensor([target_index], device=device), device=device,
            )
    if float(flux.sum().item()) <= 0.0:
        return None, None
    bitmap_res = ray_tracer.bitmap_resolution
    bc = get_center_of_mass(bitmaps=flux, device=device)
    cent = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=bc, bitmap_resolution=bitmap_res,
        solar_tower=scenario.solar_tower, target_area_indices=torch.tensor([target_index], device=device),
        device=device,
    )[0]
    return float(1.0 - bf.item()), cent[:3].cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heliostat_id")
    parser.add_argument("--surface-points", type=int, default=25)
    parser.add_argument("--rays", type=int, default=8)
    parser.add_argument("--tilt-steps", type=int, default=11)
    parser.add_argument("--n-samples", type=int, default=15,
                         help="Evenly azimuth-spaced subset of the 99 TRAIN sun positions "
                              "(use a larger value, up to 99, for a single-heliostat deep dive).")
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()
    hid = args.heliostat_id

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    device = torch.device("cpu")
    scenario_path = NEIGHBOURHOODS_DIR / hid / "scenario.h5"
    if not scenario_path.exists():
        raise FileNotFoundError(
            f"No neighbourhood scenario for {hid} at {scenario_path}. "
            f"Build it first: python build_neighbourhood_scenario.py {hid}"
        )
    from types import SimpleNamespace
    cfg = SimpleNamespace(SURFACE_POINTS_PER_FACET=args.surface_points)
    scenario, hg, hel_dist_m, hel_idx = _load_scenario(hid, cfg, device, scenario_path=scenario_path)
    scenario.set_number_of_rays(args.rays)
    n_hel = hg.number_of_heliostats

    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    aim_point = scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=torch.tensor([target_index], device=device), device=device
    )[0]

    sunshape_std_mrad = _ensure_calibration(hid) or ARTIST_DEFAULT_SUNSHAPE_STD_MRAD
    apply_sunshape(scenario, args.rays, sunshape_std_mrad, device)
    log.info(f"{hid}: sunshape std {sunshape_std_mrad:.3f} mrad, hel_dist_m={hel_dist_m:.1f}, "
             f"{n_hel - 1} candidate neighbours in scenario")

    all_samples = load_train_sun_positions()
    if args.n_samples >= len(all_samples):
        samples = all_samples
    else:
        idx = np.linspace(0, len(all_samples) - 1, args.n_samples).round().astype(int)
        samples = [all_samples[i] for i in sorted(set(idx.tolist()))]
    log.info(f"{hid}: using {len(samples)}/{len(all_samples)} sun samples")

    noon = max(samples, key=lambda s: s["sun_elevation_deg"])
    noon_sun = torch.tensor(noon["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
    blocker_rows = identify_blockers(scenario, hg, hel_idx, noon_sun, target_index, aim_point, device)
    blocker_names = [str(hg.names[r]) for r in blocker_rows]
    log.info(f"{hid}: {len(blocker_names)} real blockers: {blocker_names}")

    if not blocker_rows:
        log.warning(f"{hid}: no real blockers identified among {n_hel - 1} candidates -- skipping")
        out_dir = args.output_dir or (
            _src.parents[0] / "outputs" / "new_mapping_function" / "blocking_ceiling" / hid
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "blocking_ceiling.json").write_text(json.dumps({
            "heliostat_id": hid, "blockers": [], "hel_dist_m": hel_dist_m, "records": [],
            "summary": None, "skipped_reason": "no real blockers identified",
        }, indent=2))
        print(f"{hid}: SKIPPED (no blockers)")
        return

    beam_direction = (aim_point[:3] - hg.positions[hel_idx, :3]).detach().cpu()
    tilts = np.linspace(0.0, 1.0, args.tilt_steps)

    records = []
    for i, s in enumerate(samples):
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)

        stow_rotation = blocker_rotation_for_sun(sun, 1.0)
        stow_surfaces = torch.stack(
            [manually_rotated_surfaces(hg, row, stow_rotation).to(device) for row in blocker_rows], dim=0
        )
        stow_blocked, ref_centroid = _trace(scenario, hg, hel_idx, sun, target_index, aim_point, stow_surfaces, device)

        full_surfaces = aimed_neighbour_surfaces(hg, scenario, sun, target_index, device)
        real_surfaces = full_surfaces[blocker_rows]
        real_blocked, real_centroid = _trace(scenario, hg, hel_idx, sun, target_index, aim_point, real_surfaces, device)

        if stow_blocked is None or real_blocked is None or ref_centroid is None:
            print(f"[{i + 1}/{len(samples)}] {s['sample_id']}  UNREACHABLE -- excluded")
            continue
        real_shift_mrad = float(np.linalg.norm(real_centroid - ref_centroid) / hel_dist_m * 1000.0)
        real_east_mrad = float((real_centroid[0] - ref_centroid[0]) / hel_dist_m * 1000.0)
        real_up_mrad = float((real_centroid[2] - ref_centroid[2]) / hel_dist_m * 1000.0)

        best_blocked, best_tilt, best_shift = 0.0, 0.0, 0.0
        best_east, best_up = 0.0, 0.0
        for tilt in tilts:
            rotation = blocker_rotation_facing_direction(beam_direction, 1.0 - tilt)
            surfaces = torch.stack(
                [manually_rotated_surfaces(hg, row, rotation).to(device) for row in blocker_rows], dim=0
            )
            blocked, centroid = _trace(scenario, hg, hel_idx, sun, target_index, aim_point, surfaces, device)
            if blocked is None:
                continue
            shift = float(np.linalg.norm(centroid - ref_centroid) / hel_dist_m * 1000.0)
            if blocked > best_blocked:
                best_blocked, best_tilt, best_shift = blocked, float(tilt), shift
                best_east = float((centroid[0] - ref_centroid[0]) / hel_dist_m * 1000.0)
                best_up = float((centroid[2] - ref_centroid[2]) / hel_dist_m * 1000.0)

        records.append({
            "sample_id": s["sample_id"], "sun_azimuth_deg": s["sun_azimuth_deg"],
            "sun_elevation_deg": s["sun_elevation_deg"],
            "stowed_blocked_frac": stow_blocked, "realistic_blocked_frac": real_blocked,
            "realistic_shift_mrad": real_shift_mrad, "realistic_east_mrad": real_east_mrad,
            "realistic_up_mrad": real_up_mrad, "theoretical_max_blocked_frac": best_blocked,
            "theoretical_best_tilt": best_tilt, "theoretical_shift_mrad": best_shift,
            "theoretical_east_mrad": best_east, "theoretical_up_mrad": best_up,
        })
        print(f"[{i + 1}/{len(samples)}] {s['sample_id']}  az={s['sun_azimuth_deg']:6.1f} "
              f"el={s['sun_elevation_deg']:5.1f}  stowed={stow_blocked*100:5.2f}%  "
              f"realistic={real_blocked*100:5.2f}% ({real_shift_mrad:.4f} mrad)  "
              f"theoretical={best_blocked*100:5.2f}% ({best_shift:.4f} mrad)")

    out_dir = args.output_dir or (
        _src.parents[0] / "outputs" / "new_mapping_function" / "blocking_ceiling" / hid
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if not records:
        (out_dir / "blocking_ceiling.json").write_text(json.dumps({
            "heliostat_id": hid, "blockers": blocker_names, "hel_dist_m": hel_dist_m,
            "records": [], "summary": None, "skipped_reason": "all samples unreachable",
        }, indent=2))
        print(f"{hid}: SKIPPED (all samples unreachable)")
        return

    stow_frac = np.array([r["stowed_blocked_frac"] for r in records])
    real_frac = np.array([r["realistic_blocked_frac"] for r in records])
    real_shift = np.array([r["realistic_shift_mrad"] for r in records])
    real_up = np.array([r["realistic_up_mrad"] for r in records])
    theo_frac = np.array([r["theoretical_max_blocked_frac"] for r in records])
    theo_shift = np.array([r["theoretical_shift_mrad"] for r in records])

    (out_dir / "blocking_ceiling.json").write_text(json.dumps({
        "heliostat_id": hid, "blockers": blocker_names, "hel_dist_m": hel_dist_m,
        "sunshape_std_mrad": sunshape_std_mrad, "n_samples": len(records),
        "records": records,
        "summary": {
            "stowed_max_blocked_frac": float(stow_frac.max()),
            "realistic_max_blocked_frac": float(real_frac.max()),
            "realistic_max_shift_mrad": float(real_shift.max()),
            "realistic_mean_shift_mrad": float(real_shift.mean()),
            "realistic_mean_up_mrad": float(real_up.mean()),
            "theoretical_max_blocked_frac": float(theo_frac.max()),
            "theoretical_max_shift_mrad": float(theo_shift.max()),
        },
    }, indent=2))
    print(f"{hid}: realistic max {real_frac.max()*100:.2f}% / {real_shift.max():.4f} mrad, "
          f"theoretical max {theo_frac.max()*100:.2f}% / {theo_shift.max():.4f} mrad -- "
          f"wrote {out_dir / 'blocking_ceiling.json'}")


if __name__ == "__main__":
    main()
